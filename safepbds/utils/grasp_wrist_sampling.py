"""
Wrist pose sampling strategies for grasp planning.

This module provides various strategies for generating candidate wrist poses
around objects for grasp attempts, including kinematic-aware sampling that
accounts for Allegro hand finger reach.
"""

import numpy as np
import mujoco as mj

try:
    import trimesh
    from scipy.spatial.transform import Rotation as R

    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False


def check_fingertip_table_collision_with_fk(
    sim, q_arm, open_palm_qpos, table_z=0.0, margin=0.02, debug=False
):
    """
    Check if any finger would collide with table using MujocoManip's FK.

    This function temporarily sets the arm/hand configuration in the simulation,
    runs FK, and checks fingertip positions against the table.

    Args:
        sim: MujocoManip simulation instance
        q_arm: 7-element array of arm joint positions (from IK)
        open_palm_qpos: 16-element array of open palm finger joint positions
        table_z: Z-coordinate of table surface
        margin: Safety margin above table (default 20mm)
        debug: If True, print detailed finger positions

    Returns:
        collision: True if any finger would collide with table
        fingertip_positions: dict of finger_name -> [x, y, z] position
    """
    from safepbds.systems.mujoco_manip import FINGERS

    # Save current state
    saved_qpos = sim.data.qpos.copy()
    saved_qvel = sim.data.qvel.copy()

    try:
        # Set arm joints
        if sim.arm_type is not None and q_arm is not None:
            sim.data.qpos[sim.arm_joint_q_indices] = q_arm

        # Set finger joints to open palm configuration
        sim.data.qpos[sim.finger_joint_q_indices] = open_palm_qpos

        # Zero velocities
        sim.data.qvel[:] = 0

        # Run forward kinematics
        mj.mj_forward(sim.model, sim.data)

        # Get fingertip positions using the simulation's FK function
        fingertip_data = sim.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip"]
        )

        # fingertip_data shape: (4, 1, 7) - 4 fingers, 1 link, 7D pose
        fingertip_positions_W = fingertip_data[:, 0, :3]  # (4, 3) - just positions

        min_allowed_z = table_z + margin
        collision = False
        finger_names = ["INDEX", "MIDDLE", "RING", "THUMB"]
        positions_dict = {}
        min_fingertip_z = float("inf")

        if debug:
            print(
                f"    FK collision check (table_z={table_z:.4f}, margin={margin:.4f}, min_allowed={min_allowed_z:.4f}):"
            )

        for name, pos in zip(finger_names, fingertip_positions_W):
            z = pos[2]
            positions_dict[name] = pos.copy()
            min_fingertip_z = min(min_fingertip_z, z)
            is_colliding = z < min_allowed_z
            if is_colliding:
                collision = True
            if debug:
                status = "COLLISION" if is_colliding else "OK"
                print(f"      {name}: z={z:.4f}m {status}")

        # Compute z_deficit: how much to raise wrist to clear table
        z_deficit = max(0.0, min_allowed_z - min_fingertip_z) if collision else 0.0

        return collision, positions_dict, z_deficit

    finally:
        # Restore original state
        sim.data.qpos[:] = saved_qpos
        sim.data.qvel[:] = saved_qvel
        mj.mj_forward(sim.model, sim.data)


def check_palm_aabb_intersection(
    sim,
    q_arm,
    open_palm_qpos,
    object_aabb_min,
    object_aabb_max,
    palm_half_extents=None,
    margin=0.0,
    debug=False,
):
    """
    Check if the palm bounding box intersects with the object's axis-aligned bounding box.

    This is a fast geometric check that can be used as an early filter before
    more expensive MuJoCo contact detection.

    Args:
        sim: MujocoManip simulation instance
        q_arm: 7-element array of arm joint positions (from IK)
        open_palm_qpos: 16-element array of open palm finger joint positions
        object_aabb_min: [x, y, z] minimum corner of object AABB in world frame
        object_aabb_max: [x, y, z] maximum corner of object AABB in world frame
        palm_half_extents: [hx, hy, hz] half-extents of palm box in palm frame.
            Default uses Allegro palm geometry: [0.0204, 0.045, 0.0475]
            (X: 40.8mm depth, Y: 90mm width, Z: 95mm height)
        margin: Additional margin to add to the palm box (default: 0.0)
        debug: If True, print detailed debug information

    Returns:
        intersects: True if palm AABB intersects object AABB
        palm_aabb_min: Palm AABB minimum corner in world frame
        palm_aabb_max: Palm AABB maximum corner in world frame
    """
    # Default palm half-extents based on Allegro palm geometry
    # Palm box in hand frame (from collision geometry):
    #   X (palm normal): [-29.7mm, +11.1mm] -> half-extent ~20.4mm, center offset -9.3mm
    #   Y (thumb dir): [-45mm, +45mm] -> half-extent 45mm
    #   Z (finger dir): [-95mm, 0mm] -> half-extent 47.5mm, center offset -47.5mm
    if palm_half_extents is None:
        palm_half_extents = np.array([0.0204, 0.045, 0.0475])
    else:
        palm_half_extents = np.array(palm_half_extents)

    # Palm center offset in hand frame (accounts for asymmetric palm box)
    palm_center_offset_H = np.array([-0.0093, 0.0, -0.0475])

    # Save current state
    saved_qpos = sim.data.qpos.copy()
    saved_qvel = sim.data.qvel.copy()

    try:
        # Set arm and finger configuration
        if sim.arm_type is not None and q_arm is not None:
            sim.data.qpos[sim.arm_joint_q_indices] = q_arm
        sim.data.qpos[sim.finger_joint_q_indices] = open_palm_qpos
        sim.data.qvel[:] = 0

        # Run forward kinematics
        mj.mj_forward(sim.model, sim.data)

        # Get wrist (hand base) pose in world frame
        # Try common hand root body names
        wrist_pos_W = None
        wrist_rot_W = None
        for root_name in ["hand-palm", "hand-base", "hand-root", "hand-wrist"]:
            try:
                wrist_body_id = sim.model.body(root_name).id
                wrist_pos_W = sim.data.xpos[wrist_body_id].copy()
                wrist_rot_W = sim.data.xmat[wrist_body_id].reshape(3, 3).copy()
                break
            except Exception:
                continue

        if wrist_pos_W is None:
            # Fallback: use palm geom if available
            if hasattr(sim, "palm_geom_id") and sim.palm_geom_id is not None:
                wrist_pos_W = sim.data.geom_xpos[sim.palm_geom_id].copy()
                wrist_rot_W = sim.data.geom_xmat[sim.palm_geom_id].reshape(3, 3).copy()
            else:
                # Cannot determine palm position - return no intersection (be permissive)
                return False, np.zeros(3), np.zeros(3)

        # Compute palm center in world frame
        palm_center_W = wrist_pos_W + wrist_rot_W @ palm_center_offset_H

        # Compute palm AABB in world frame
        # For an oriented box, the AABB is computed by projecting the half-extents
        # along each world axis
        palm_aabb_half = np.zeros(3)
        for i in range(3):
            for j in range(3):
                palm_aabb_half[i] += abs(wrist_rot_W[i, j]) * palm_half_extents[j]

        # Add margin
        palm_aabb_half += margin

        palm_aabb_min = palm_center_W - palm_aabb_half
        palm_aabb_max = palm_center_W + palm_aabb_half

        # Check AABB intersection
        # Two AABBs intersect if they overlap on all three axes
        intersects = (
            palm_aabb_min[0] <= object_aabb_max[0]
            and palm_aabb_max[0] >= object_aabb_min[0]
            and palm_aabb_min[1] <= object_aabb_max[1]
            and palm_aabb_max[1] >= object_aabb_min[1]
            and palm_aabb_min[2] <= object_aabb_max[2]
            and palm_aabb_max[2] >= object_aabb_min[2]
        )

        if debug:
            print("    Palm AABB intersection check:")
            print(
                f"      Palm center (W): [{palm_center_W[0]:.4f}, {palm_center_W[1]:.4f}, {palm_center_W[2]:.4f}]"
            )
            print(
                f"      Palm AABB: [{palm_aabb_min[0]:.4f}, {palm_aabb_min[1]:.4f}, {palm_aabb_min[2]:.4f}] to "
                f"[{palm_aabb_max[0]:.4f}, {palm_aabb_max[1]:.4f}, {palm_aabb_max[2]:.4f}]"
            )
            print(
                f"      Object AABB: [{object_aabb_min[0]:.4f}, {object_aabb_min[1]:.4f}, {object_aabb_min[2]:.4f}] to "
                f"[{object_aabb_max[0]:.4f}, {object_aabb_max[1]:.4f}, {object_aabb_max[2]:.4f}]"
            )
            print(f"      Intersects: {intersects}")

        return intersects, palm_aabb_min, palm_aabb_max

    finally:
        # Restore original state
        sim.data.qpos[:] = saved_qpos
        sim.data.qvel[:] = saved_qvel
        mj.mj_forward(sim.model, sim.data)


def check_hand_object_collision_with_fk(
    sim,
    q_arm,
    open_palm_qpos,
    min_clearance=0.0,
    min_palm_clearance=None,
    debug=False,
):
    """
    Check if any finger or palm would collide with (penetrate) the object using MuJoCo's
    contact detection system (same as used during execution).

    This function temporarily sets the arm/hand configuration in the simulation,
    runs FK, and uses MuJoCo's contact system to check fingertip-object and
    palm-object distances.

    Args:
        sim: MujocoManip simulation instance
        q_arm: 7-element array of arm joint positions (from IK)
        open_palm_qpos: 16-element array of open palm finger joint positions
        mesh_world: Trimesh object in world frame (unused, kept for API compatibility)
        min_clearance: Minimum required clearance for fingertips (default 0 = only check penetration)
        min_palm_clearance: Minimum required clearance for palm (default: same as min_clearance)
        debug: If True, print detailed finger distances

    Returns:
        collision: True if any finger or palm penetrates the object
        min_distance: Minimum signed distance (negative = inside mesh)
        problem_finger: Name of finger/part with collision (or None)
        escape_direction: 3D unit vector pointing away from object surface at penetration point
                         (direction to move wrist to clear penetration), or None
    """
    if min_palm_clearance is None:
        min_palm_clearance = min_clearance
    from safepbds.systems.mujoco_manip import FINGERS

    # Build robot_joints_q array for MuJoCo contact query
    # This matches the format expected by get_hand_object_mjcontacts
    if sim.arm_type is not None and q_arm is not None:
        robot_joints_q = np.concatenate([q_arm, open_palm_qpos])
    else:
        robot_joints_q = open_palm_qpos

    try:
        # Use MuJoCo's contact detection - same system used during execution
        # This returns a 41-element array: 28 fingertip (4x7) + 12 link dist (4x3) + 1 palm
        # Each 7 values: [3D contact_point, 3D contact_normal, 1D contact_dist]
        contact_array = sim.get_hand_object_mjcontacts(
            finger_names=list(FINGERS),
            robot_joints_q=robot_joints_q,
            return_array=True,
            use_fingertip_center=False,  # Use fingertip mesh for accurate collision
        )

        # New 41-value array structure:
        # - Indices 0-27: 4 fingertips × 7 (pos[3] + normal[3] + dist[1])
        # - Indices 28-39: 4 fingers × 3 link distances (distal, medial, proximal)
        # - Index 40: palm distance
        fingertip_data = contact_array.flatten()[:28].reshape(4, 7)

        # Extract fingertip distances and normals
        # Each fingertip: [3D contact_point, 3D contact_normal, 1D contact_dist]
        fingertip_distances = fingertip_data[:, 6]
        fingertip_normals = fingertip_data[:, 3:6]  # Contact normals (4, 3)

        finger_names = ["INDEX", "MIDDLE", "RING", "THUMB"]
        collision = False
        min_distance = float("inf")
        problem_finger = None
        escape_direction = None

        if debug:
            print("    FK object collision check (MuJoCo contacts):")

        for i, name in enumerate(finger_names):
            dist = fingertip_distances[i]

            if dist < min_distance:
                min_distance = dist
                # The contact normal points away from the object surface
                # This is the direction to move to escape penetration
                normal = fingertip_normals[i]
                if np.linalg.norm(normal) > 0.001:
                    escape_direction = normal / np.linalg.norm(normal)

            # Check for penetration or insufficient clearance
            # MuJoCo returns negative distance for penetration
            is_penetrating = dist < min_clearance
            if is_penetrating and problem_finger is None:
                collision = True
                problem_finger = name

            if debug:
                if dist < 0:
                    print(
                        f"      {name}: PENETRATING by {abs(dist) * 1000:.1f}mm, normal={fingertip_normals[i]}"
                    )
                else:
                    status = "TOO CLOSE" if dist < min_clearance else "OK"
                    print(f"      {name}: {dist * 1000:.1f}mm clearance {status}")

        # Check proximal/medial/distal link distances (indices 28-39)
        # Structure: 4 fingers × 3 links (distal, medial, proximal)
        link_distances = contact_array.flatten()[28:40].reshape(4, 3)
        link_names = ["distal", "medial", "proximal"]

        for i, finger_name in enumerate(finger_names):
            for j, link_name in enumerate(link_names):
                link_dist = link_distances[i, j]

                if link_dist < min_distance:
                    min_distance = link_dist

                # Check for penetration
                if link_dist < min_clearance and problem_finger is None:
                    collision = True
                    problem_finger = f"{finger_name}_{link_name}"

                if debug:
                    if link_dist < 0:
                        print(
                            f"      {finger_name} {link_name}: PENETRATING by {abs(link_dist) * 1000:.1f}mm"
                        )
                    else:
                        status = "TOO CLOSE" if link_dist < min_clearance else "OK"
                        print(
                            f"      {finger_name} {link_name}: {link_dist * 1000:.1f}mm clearance {status}"
                        )

        # Check palm-object collision using sim.palm_geom_id
        palm_geom_id = getattr(sim, "palm_geom_id", None)
        if palm_geom_id is not None:
            # Set the configuration in contact_query_data and run forward kinematics
            sim.contact_query_data.qpos[:] = sim.data.qpos[:]
            if sim.arm_type is not None and q_arm is not None:
                sim.contact_query_data.qpos[sim.arm_joint_q_indices] = q_arm
                sim.contact_query_data.qpos[sim.finger_joint_q_indices] = open_palm_qpos
            else:
                sim.contact_query_data.qpos[sim.finger_joint_q_indices] = open_palm_qpos

            mj.mj_forward(sim.model, sim.contact_query_data)

            # Check contacts for palm-object collision
            palm_dist = float("inf")
            palm_normal = None
            for contact_idx in range(sim.contact_query_data.ncon):
                contact = sim.contact_query_data.contact[contact_idx]
                geom0, geom1 = contact.geom[0], contact.geom[1]

                # Check if this contact involves both palm and object
                is_palm_object_contact = (
                    geom0 == palm_geom_id and geom1 == sim.object_geom_id
                ) or (geom0 == sim.object_geom_id and geom1 == palm_geom_id)

                if is_palm_object_contact:
                    if contact.dist < palm_dist:
                        palm_dist = contact.dist
                        if geom0 == palm_geom_id:
                            palm_normal = contact.frame[:3].copy()
                        else:
                            palm_normal = -contact.frame[:3].copy()

            if debug:
                if palm_dist < float("inf"):
                    if palm_dist < 0:
                        print(
                            f"      PALM: PENETRATING by {abs(palm_dist) * 1000:.1f}mm"
                        )
                    else:
                        status = "TOO CLOSE" if palm_dist < min_palm_clearance else "OK"
                        print(
                            f"      PALM: {palm_dist * 1000:.1f}mm clearance {status} (need {min_palm_clearance * 1000:.0f}mm)"
                        )
                else:
                    print("      PALM: no contact detected (far from object)")

            # Update min_distance and collision status if palm contact was found
            if palm_dist < float("inf"):
                if palm_dist < min_distance:
                    min_distance = palm_dist
                    if palm_normal is not None and np.linalg.norm(palm_normal) > 0.001:
                        escape_direction = palm_normal / np.linalg.norm(palm_normal)

                if palm_dist < min_palm_clearance and problem_finger is None:
                    collision = True
                    problem_finger = "PALM"
        elif debug:
            print("      PALM: (geom not found, skipping palm check)")

        return collision, min_distance, problem_finger, escape_direction

    except Exception as e:
        if debug:
            print(f"    FK object collision check failed: {e}")
        # If contact query fails, allow the pose (be permissive during generation)
        return False, float("inf"), None, None


def compute_fingertip_positions_from_config(
    hand_config, hand_type="allegro", hand_side="right"
):
    """
    Get fingertip positions in the wrist frame from hand configuration.

    Uses pre-computed values from MuJoCo simulation for the open palm pose.
    These values are stored in the configuration files.

    Args:
        hand_config: Dictionary containing hand configuration. Can either contain:
            - Direct keys: 'open_palm_fingertip_positions_H', 'open_palm_avg_fingertip_H'
            - Nested under 'right'/'left': hand_config['right']['open_palm_fingertip_positions_H']
        hand_type: Type of hand (default: "allegro")
        hand_side: Which hand side to use if nested config (default: "right")

    Returns:
        fingertip_positions_H: 4x3 array of fingertip positions in hand frame
            Order: [INDEX, MIDDLE, RING, THUMB]
        palm_position_W: 3D position of palm origin (0,0,0 for hand frame)
        average_fingertip_position_H: 3D average fingertip position in hand frame
        middle_base_position_H: 3D position of middle finger base joint in hand frame
    """
    # Check if values are nested under right/left
    if "right" in hand_config or "left" in hand_config:
        # Use the specified hand side
        if hand_side not in hand_config:
            raise ValueError(f"hand_side '{hand_side}' not found in hand_config")
        config = hand_config[hand_side]
    else:
        config = hand_config

    # Get precomputed values from config
    fingertip_positions_H = config.get("open_palm_fingertip_positions_H")
    average_fingertip_H = config.get("open_palm_avg_fingertip_H")

    if fingertip_positions_H is None or average_fingertip_H is None:
        raise ValueError(
            "hand_config must contain 'open_palm_fingertip_positions_H' and "
            "'open_palm_avg_fingertip_H'. These should be precomputed using "
            "compute_open_palm_fingertip_positions.py"
        )

    # Convert fingertip positions from dict to ordered array
    # Order: INDEX, MIDDLE, RING, THUMB (matching Allegro finger order)
    if isinstance(fingertip_positions_H, dict):
        fingertip_array = np.zeros((4, 3))
        fingertip_array[0] = fingertip_positions_H.get("INDEX", [0, 0, 0])
        fingertip_array[1] = fingertip_positions_H.get("MIDDLE", [0, 0, 0])
        fingertip_array[2] = fingertip_positions_H.get("RING", [0, 0, 0])
        fingertip_array[3] = fingertip_positions_H.get("THUMB", [0, 0, 0])
        fingertip_positions_H = fingertip_array
    else:
        fingertip_positions_H = np.array(fingertip_positions_H)

    average_fingertip_H = np.array(average_fingertip_H)
    palm_position_W = np.zeros(3)

    # Middle finger base joint position in hand frame (from MuJoCo simulation)
    # This is the reference point for measuring palm-to-object distance
    middle_base_position_H = np.array([-0.016000, -0.041250, -0.001589])

    return (
        fingertip_positions_H,
        palm_position_W,
        average_fingertip_H,
        middle_base_position_H,
    )


def load_mujoco_mesh(mesh_path):
    """
    Load a MuJoCo .msh file and convert it to trimesh format.

    Args:
        mesh_path: Path to .msh file

    Returns:
        trimesh.Trimesh object
    """
    import trimesh
    import os

    # Create a minimal MuJoCo model to load the mesh
    xml_template = f"""
    <mujoco>
        <asset>
            <mesh name="temp_mesh" file="{os.path.abspath(mesh_path)}"/>
        </asset>
        <worldbody>
            <body>
                <geom type="mesh" mesh="temp_mesh"/>
            </body>
        </worldbody>
    </mujoco>
    """

    # Load model from XML string
    model = mj.MjModel.from_xml_string(xml_template)

    # Extract mesh data
    mesh_id = 0  # First mesh
    vert_start = model.mesh_vertadr[mesh_id]
    vert_num = model.mesh_vertnum[mesh_id]
    face_start = model.mesh_faceadr[mesh_id]
    face_num = model.mesh_facenum[mesh_id]

    vertices = model.mesh_vert[vert_start : vert_start + vert_num * 3].reshape(-1, 3)
    faces = model.mesh_face[face_start : face_start + face_num * 3].reshape(-1, 3)

    # Create trimesh object
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _load_and_transform_mesh(mesh_path, object_pose):
    """
    Load mesh and transform to world frame based on object pose.

    The object_pose from perception (e.g., FoundationPose) represents the pose of
    the mesh origin as defined in the mesh file. We do NOT center the mesh because
    that would create a mismatch with the perception pose.

    Args:
        mesh_path: Path to mesh file (.obj, .stl, or .msh)
        object_pose: [x, y, z, qw, qx, qy, qz] - pose of mesh origin in world frame

    Returns:
        mesh_world: trimesh object with vertices in world frame
        bbox_center_W: Center of bounding box in world frame
        bbox_extents_W: Extents of bounding box in world frame
    """
    # Load mesh
    if mesh_path.endswith(".msh"):
        mesh = load_mujoco_mesh(mesh_path)
    else:
        mesh = trimesh.load(mesh_path, force="mesh")

    # NOTE: Do NOT center the mesh. The perception system (e.g., FoundationPose)
    # returns the pose of the mesh origin as defined in the mesh file.
    # Centering the mesh would create a position offset equal to the mesh center.

    # Extract object pose in world frame
    p_WO = np.array(object_pose[:3])
    q_WO = np.array(object_pose[3:7])  # [qw, qx, qy, qz]

    # Transform mesh to world frame
    T_WO = np.eye(4)
    T_WO[:3, 3] = p_WO
    T_WO[:3, :3] = R.from_quat([q_WO[1], q_WO[2], q_WO[3], q_WO[0]]).as_matrix()

    # Transform mesh vertices to world frame
    mesh_world = mesh.copy()
    vertices_homogeneous = np.hstack([mesh.vertices, np.ones((len(mesh.vertices), 1))])
    mesh_world.vertices = (T_WO @ vertices_homogeneous.T).T[:, :3]

    # Compute bounding box in world frame
    bbox_min_W = mesh_world.vertices.min(axis=0)
    bbox_max_W = mesh_world.vertices.max(axis=0)
    bbox_center_W = (bbox_min_W + bbox_max_W) / 2
    bbox_extents_W = bbox_max_W - bbox_min_W

    print("World frame object bounding box")
    print(f"  Center: {bbox_center_W}")
    print(f"  Extents: {bbox_extents_W}")
    print(f"  Min: {bbox_min_W}, Max: {bbox_max_W}")

    if bbox_min_W[2] > 0.01:
        print(
            f"\nNote: Object bottom is at Z={bbox_min_W[2]:.4f}m (on a table/surface)"
        )
        print("  This is expected if the object is on a table in the real world")
    elif bbox_min_W[2] < -0.01:
        print(f"\nWARNING: Object bottom is at Z={bbox_min_W[2]:.4f}m (BELOW table!)")
        print("  This may indicate a perception calibration issue")

    return mesh_world, bbox_center_W, bbox_extents_W


# =============================================================================
# Grasp Modality-Based Wrist Sampling
# =============================================================================


class GraspModality:
    """
    Grasp modality types based on hand orientation relative to gravity.

    Hand frame convention:
    - X-axis: Palm normal (pointing toward object)
    - Z-axis: Middle finger direction (wrist to fingertips)
    - Y-axis: Thumb direction (for right hand, thumb is +Y)

    Modalities:
    - TOP_DOWN: Palm faces down, fingers horizontal
    """

    TOP_DOWN = "top_down"


def _grasp_modality_build_rotation(modality, yaw_rad, hand_side, zenith_deg=45.0):
    """
    Build rotation matrix R_WH for a given grasp modality and yaw angle.

    Args:
        modality: GraspModality value (TOP_DOWN only)
        yaw_rad: Yaw angle around world Z-axis in radians
        hand_side: "right" or "left"
        zenith_deg: Unused, kept for API compatibility

    Returns:
        R_WH: 3x3 rotation matrix with columns [x_W, y_W, z_W]
    """
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)

    # Palm faces down: X = [0, 0, -1]
    # Fingers point in yaw direction: Z = [cos(yaw), sin(yaw), 0]
    # Y = Z x X
    x_W = np.array([0.0, 0.0, -1.0])
    z_W = np.array([cy, sy, 0.0])
    y_W = np.cross(z_W, x_W)
    y_W = y_W / np.linalg.norm(y_W)

    return np.column_stack([x_W, y_W, z_W])


def _grasp_modality_check_object_width(
    R_WH, mesh_world, graspable_width, aperture_axis_H
):
    """
    Check if object might be graspable at this orientation.

    This is a pre-filter that skips ungraspable orientations.
    The aperture axis defines the thumb-to-finger direction; the object
    extent along this axis must be small enough to fit in the hand's aperture.

    Args:
        R_WH: 3x3 rotation matrix
        mesh_world: Trimesh object in world frame
        graspable_width: Maximum graspable width (aperture opening)
        aperture_axis_H: Unit vector from thumb to index fingertip in hand frame

    Returns:
        is_valid: True if object might be graspable at this orientation
        object_width: Minimum cross-sectional width along aperture direction
    """
    # Transform aperture axis to world frame (DO NOT project to horizontal)
    # We need the full 3D aperture direction to properly measure the graspable dimension
    aperture_axis_W = R_WH @ aperture_axis_H
    aperture_axis_W = aperture_axis_W / np.linalg.norm(aperture_axis_W)

    # Measure object extent along the aperture axis
    projections = mesh_world.vertices @ aperture_axis_W
    full_extent = projections.max() - projections.min()

    # For a grasp to succeed, the object extent along aperture axis
    # should ideally fit within the hand's aperture
    # Use 1.5x multiplier to allow grasps where fingers can partially wrap around
    # or where the minimum cross-section is smaller than the full extent
    is_valid = full_extent <= graspable_width * 1.5

    return is_valid, full_extent


def _compute_min_wrist_z(R_WH, fingertip_positions_H, table_z, margin=0.02):
    """
    Compute the minimum wrist Z-height to avoid table collision.

    This is object-independent and depends only on hand geometry and orientation.
    For a given hand orientation, this is the lowest the wrist can be placed
    while keeping all fingertips above the table.

    Args:
        R_WH: 3x3 rotation matrix (hand orientation in world frame)
        fingertip_positions_H: (4, 3) array of fingertip positions in hand frame
        table_z: Z-coordinate of table surface
        margin: Safety margin above table (default: 2cm)

    Returns:
        min_wrist_z: Minimum wrist Z-coordinate to avoid table collision
    """
    # Compute fingertip Z-positions relative to wrist in world frame
    # fingertips_W[:, 2] = (R_WH @ fingertip_H.T).T[:, 2] + p_WH[2]
    # We need: fingertips_W[i, 2] >= table_z + margin for all i
    # So: p_WH[2] >= table_z + margin - min_i((R_WH @ fingertip_H[i])[2])

    fingertips_W_relative = (R_WH @ fingertip_positions_H.T).T  # (4, 3)
    min_fingertip_z_relative = fingertips_W_relative[:, 2].min()

    # Minimum wrist height to keep all fingertips above table
    min_wrist_z = table_z + margin - min_fingertip_z_relative

    return min_wrist_z


def _compute_wrist_position_for_caging(
    R_WH,
    object_center_W,
    fingertip_positions_H,
    min_wrist_z,
    object_half_extent_approach=0.05,
    standoff_distance=0.02,
    object_aabb_min=None,
):
    """
    Compute wrist position for a pre-grasp approach pose.

    Uses the 4-finger centroid for positioning to ensure all fingers start
    with similar clearance from the object.

    Args:
        R_WH: 3x3 rotation matrix (hand orientation in world frame)
        object_center_W: Object center position in world frame
        fingertip_positions_H: (4, 3) array of fingertip positions in hand frame
            Order: [INDEX, MIDDLE, RING, THUMB]
        min_wrist_z: Minimum wrist Z-coordinate to avoid table collision
        object_half_extent_approach: Half-extent of object along approach direction (meters)
            Determines how far back to position wrist.
        standoff_distance: Desired clearance from object surface (meters)
        object_aabb_min: Optional [x,y,z] minimum corner of object AABB (for Z clearance check)

    Returns:
        p_WH: Wrist position in world frame
    """
    # Use thumb-opposing-fingers midpoint for positioning
    # This balances the opposition grip geometry
    thumb_pos_H = fingertip_positions_H[3]
    opposing_centroid_H = fingertip_positions_H[:3].mean(axis=0)  # INDEX, MIDDLE, RING
    grasp_center_H = (thumb_pos_H + opposing_centroid_H) / 2.0

    # Transform fingertip positions to world frame (relative to wrist at origin)
    fingertips_W_rel = (R_WH @ fingertip_positions_H.T).T  # (4, 3)

    # Find the fingertip farthest along the approach direction (palm normal)
    # This finger will reach the object first, so it determines the standoff
    palm_normal_W = R_WH[:, 0]
    approach_distances = fingertips_W_rel @ palm_normal_W
    max_approach_idx = np.argmax(approach_distances)
    max_approach_dist = approach_distances[max_approach_idx]
    grasp_center_approach = np.dot(R_WH @ grasp_center_H, palm_normal_W)

    # Extra offset needed to ensure the most forward fingertip has clearance
    forward_correction = max_approach_dist - grasp_center_approach

    # Base position: grasp center would be at object center
    grasp_center_W_offset = R_WH @ grasp_center_H
    p_WH = object_center_W - grasp_center_W_offset

    # Back off along approach direction to create clearance
    # Add forward_correction to ensure the most forward fingertip has standoff
    approach_offset = (
        object_half_extent_approach + standoff_distance + forward_correction
    )
    p_WH = p_WH - palm_normal_W * approach_offset

    # Enforce minimum wrist height to avoid table collision
    if p_WH[2] < min_wrist_z:
        p_WH[2] = min_wrist_z

    # Additional check: ensure fingertips are above object bottom AND above table
    # For tilted grasps, low-Z fingertips can penetrate object from below
    if object_aabb_min is not None:
        object_bottom_z = object_aabb_min[2]
        margin_above_object_bottom = 0.015  # 15mm clearance above object bottom
        # CRITICAL: Never allow fingertips below the table, even if object extends below
        # The table is at min_wrist_z's reference (typically z=0)
        # Use the higher of: object_bottom + margin, or table surface + margin
        table_surface_z = 0.0  # Table is at z=0
        min_required_z = max(
            object_bottom_z + margin_above_object_bottom,
            table_surface_z + 0.02,  # 2cm above table
        )

        # Compute fingertip Z positions at current wrist position
        fingertips_W = fingertips_W_rel + p_WH
        min_fingertip_z = fingertips_W[:, 2].min()

        if min_fingertip_z < min_required_z:
            # Raise wrist to keep fingertips above object bottom AND table
            z_deficit = min_required_z - min_fingertip_z
            p_WH[2] += z_deficit

    return p_WH


def generate_X_WH_candidates_grasp_modality(
    object_pose,
    mesh_path,
    hand_config,
    hand_side="right",
    start_index=0,
    table_z=None,
    n_yaw_samples=18,  # Increased from 12 for denser sampling
    zenith_angle_deg=60.0,
    sim=None,
    ik_func=None,
    modalities=None,
    table_margin=0.0,  # No margin - object prevents table collision
    min_clearance=0.0,
):
    """
    Generate wrist poses organized by grasp modality.

    For each grasp, two decisions are made:
    1. Yaw around world Z-axis
    2. Grid search for collision-free wrist position

    Filtering pipeline:
    1. Object width check - can fingers cage object at this yaw?
    2. Initial wrist position computation
    3. Grid search for collision-free position (IK, table, object collisions)

    Args:
        object_pose: [x, y, z, qw, qx, qy, qz] object pose in world frame
        mesh_path: Path to object mesh file
        hand_config: Hand configuration dictionary
        hand_side: "right" or "left"
        start_index: Starting index for returned poses
        table_z: Table Z coordinate (default: 0.0)
        n_yaw_samples: Number of yaw angles to sample per modality
        zenith_angle_deg: Tilt angle from vertical for side approaches
        sim: MujocoManip simulation (required)
        ik_func: IK function: ik_func(X_WH, sim) -> q_arm or None (required)
        modalities: List of modalities to try (default: all three)
        table_margin: Safety margin above table in meters
        min_clearance: Minimum clearance from object in meters (default: 0.01 = 10mm)

    Returns:
        Tuple of (X_WH_list, names_list, q_arm_list):
            - X_WH_list: List of 4x4 X_WH matrices, sorted by quality (best first)
            - names_list: List of descriptive names (e.g., "top_down_yaw0")
            - q_arm_list: List of 7-DOF arm configurations (pre-computed IK solutions)
    """
    if not TRIMESH_AVAILABLE:
        raise ImportError("trimesh and scipy are required")

    if sim is None or ik_func is None:
        raise ValueError("sim and ik_func are required")

    if table_z is None:
        table_z = 0.0

    # Load mesh and transform to world frame
    mesh_world, bbox_center_W, _ = _load_and_transform_mesh(mesh_path, object_pose)

    # Compute object AABB for palm intersection check
    object_aabb_min = mesh_world.vertices.min(axis=0)
    object_aabb_max = mesh_world.vertices.max(axis=0)

    # Get object extents to determine best grasp modality order

    if modalities is None:
        modalities = [GraspModality.TOP_DOWN]

    # Get fingertip positions in hand frame
    fingertip_H, _, _, _ = compute_fingertip_positions_from_config(
        hand_config, hand_type="allegro", hand_side=hand_side
    )

    # Compute graspable width and aperture axis from fingertip positions
    thumb_pos = fingertip_H[3]  # THUMB
    index_pos = fingertip_H[0]  # INDEX (closest to thumb)

    # Precompute aperture axis in hand frame (thumb to index direction)
    # This is constant for a given open palm configuration
    aperture_axis_H = index_pos - thumb_pos
    aperture_axis_H = aperture_axis_H / np.linalg.norm(aperture_axis_H)

    # Compute graspable width along the aperture axis
    # Use 90% of the span to ensure object fits with some margin
    graspable_width = np.linalg.norm(index_pos - thumb_pos) * 0.9

    # Get open palm joint configuration
    if hand_side in hand_config:
        open_palm_qpos = np.array(hand_config[hand_side]["open_hand_qpos"])
    else:
        open_palm_qpos = np.array(hand_config["open_hand_qpos"])

    # Sample multiple standoff distances to find optimal hand positioning
    standoff_distances = [0.0, 0.0075, 0.015]

    print("Grasp sampling:")
    print(f"  Graspable width: {graspable_width * 100:.1f} cm")
    print(f"  Yaw samples: {n_yaw_samples}")
    print(f"  Standoff distances: {[d * 100 for d in standoff_distances]} cm")

    candidates = []

    for modality in modalities:
        print(f"\n{'=' * 60}")
        print(f"Modality: {modality}")
        print(
            f"Sampling {n_yaw_samples} yaw angles x {len(standoff_distances)} standoffs..."
        )
        print(f"{'=' * 60}")
        valid_count = 0
        skip_width = 0
        skip_ik = 0
        skip_collision = 0
        skip_aperture = 0

        for i in range(n_yaw_samples):
            yaw_rad = 2.0 * np.pi * i / n_yaw_samples

            # Step 1: Build rotation matrix
            R_WH = _grasp_modality_build_rotation(
                modality, yaw_rad, hand_side, zenith_angle_deg
            )

            # Step 2: Object width check
            yaw_deg = np.degrees(yaw_rad)
            width_ok, obj_width = _grasp_modality_check_object_width(
                R_WH, mesh_world, graspable_width, aperture_axis_H
            )
            if not width_ok:
                print(
                    f"  [{modality} yaw={yaw_deg:.0f}] Width check FAILED: "
                    f"obj={obj_width * 100:.1f}cm > max={graspable_width * 100:.1f}cm"
                )
                skip_width += 1
                continue

            # Compute minimum wrist height to avoid table collision (depends on orientation)
            # Add extra margin for finger curling:
            # - Open palm fingertips are horizontal
            # - Curled fingertips point down (5-8cm lower than open palm)
            top_down_curl_margin = 0.06  # 6cm extra for finger curling
            effective_margin = table_margin + top_down_curl_margin
            min_wrist_z = _compute_min_wrist_z(
                R_WH, fingertip_H, table_z, margin=effective_margin
            )

            # Compute object half-extent along approach direction (palm normal)
            palm_normal_W = R_WH[:, 0]
            object_projections = mesh_world.vertices @ palm_normal_W
            object_half_extent_approach = (
                object_projections.max() - object_projections.min()
            ) / 2

            # Step 3: Try multiple standoff distances
            for standoff in standoff_distances:
                p_WH = _compute_wrist_position_for_caging(
                    R_WH,
                    bbox_center_W,
                    fingertip_H,
                    min_wrist_z,
                    object_half_extent_approach=object_half_extent_approach,
                    standoff_distance=standoff,
                    object_aabb_min=object_aabb_min,
                )
                # Step 4: Check IK for this position
                X_WH = np.eye(4)
                X_WH[:3, :3] = R_WH
                X_WH[:3, 3] = p_WH
                q_arm = ik_func(X_WH, sim)
                if q_arm is None:
                    print(
                        f"    [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] IK failed"
                    )
                    skip_ik += 1
                    continue

                # Step 5: Check PALM-object AABB intersection (not full hand)
                # Fingers need to be around the object for grasping, so we only check palm
                palm_aabb_intersects, _, _ = check_palm_aabb_intersection(
                    sim,
                    q_arm,
                    open_palm_qpos,
                    object_aabb_min,
                    object_aabb_max,
                    margin=0.01,
                    debug=False,  # Small margin for palm clearance
                )
                if palm_aabb_intersects:
                    print(
                        f"    [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] Palm-object collision"
                    )
                    skip_collision += 1
                    continue

                # Step 5b: Check full hand-object collision using MuJoCo contacts
                # Only reject poses with actual penetration (no conservatism)
                hand_collision, _, problem_part, _ = (
                    check_hand_object_collision_with_fk(
                        sim,
                        q_arm,
                        open_palm_qpos,
                        min_clearance=0.0,  # No margin - only reject actual penetration
                        min_palm_clearance=0.0,  # No margin for palm either
                        debug=False,
                    )
                )
                if hand_collision:
                    print(
                        f"    [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] Hand-object collision ({problem_part})"
                    )
                    skip_collision += 1
                    continue

                # Step 6: Check that object is INSIDE the hand aperture (between fingers)
                # Transform object center to hand frame
                R_HW = R_WH.T  # Inverse rotation
                object_center_W = bbox_center_W
                wrist_pos_W = X_WH[:3, 3]
                object_center_H = R_HW @ (object_center_W - wrist_pos_W)

                # Check along aperture axis (thumb to index direction)
                # Object should be between thumb and index in this direction
                thumb_aperture_proj = np.dot(thumb_pos, aperture_axis_H)
                index_aperture_proj = np.dot(index_pos, aperture_axis_H)
                object_aperture_proj = np.dot(object_center_H, aperture_axis_H)

                # Object center should be between thumb and index projections
                min_proj = min(thumb_aperture_proj, index_aperture_proj)
                max_proj = max(thumb_aperture_proj, index_aperture_proj)
                margin_aperture = 0.02  # 2cm margin
                if not (
                    min_proj - margin_aperture
                    <= object_aperture_proj
                    <= max_proj + margin_aperture
                ):
                    print(
                        f"    [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] Object not in aperture"
                    )
                    skip_aperture += 1
                    continue

                # Check along palm normal (X axis in hand frame)
                # Object should be in front of the palm (positive X in hand frame)
                palm_normal_H = np.array([1.0, 0.0, 0.0])  # Palm faces +X in hand frame
                object_palm_proj = np.dot(object_center_H, palm_normal_H)
                if object_palm_proj < 0.0:  # Object is behind the palm
                    print(
                        f"    [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] Object behind palm"
                    )
                    skip_aperture += 1
                    continue

                # Build final pose matrix (already computed above for IK check)
                # Quality metric: prefer smaller standoff (closer to object)
                width_quality = (
                    1.0 - (obj_width / graspable_width) if graspable_width > 0 else 0.5
                )
                standoff_quality = 1.0 - (
                    standoff / 0.02
                )  # 0cm standoff = 1.0, 2cm = 0
                quality = 0.5 * width_quality + 0.5 * standoff_quality

                # Valid candidate - store q_arm to avoid recomputing IK later
                candidates.append(
                    {
                        "X_WH": X_WH,
                        "q_arm": q_arm,
                        "modality": modality,
                        "yaw_deg": yaw_deg,
                        "standoff": standoff,
                        "quality": quality,
                    }
                )
                valid_count += 1
                print(
                    f"  [{modality} yaw={yaw_deg:.0f} standoff={standoff * 100:.1f}cm] Added as candidate #{len(candidates)}"
                )

        print(f"\n--- {modality} Summary ---")
        print(f"  Valid candidates: {valid_count}")
        print(f"  Skipped (width):     {skip_width}")
        print(f"  Skipped (IK):        {skip_ik}")
        print(f"  Skipped (collision): {skip_collision}")
        print(f"  Skipped (aperture):  {skip_aperture}")

    # Sort by quality (higher is better)
    candidates.sort(key=lambda c: -c["quality"])

    print(f"\nTotal valid candidates: {len(candidates)}")
    for i, c in enumerate(candidates[:5]):
        print(
            f"  {i + 1}. {c['modality']} yaw={c['yaw_deg']:.0f} deg, "
            f"quality={c['quality']:.3f}"
        )

    # Extract X_WH matrices, modality names, and q_arm solutions with start_index offset
    result_X_WH = []
    result_names = []
    result_q_arms = []
    for i in range(len(candidates)):
        idx = (start_index + i) % len(candidates)
        c = candidates[idx]
        result_X_WH.append(c["X_WH"])
        result_q_arms.append(c["q_arm"])
        # Create descriptive name: modality + yaw
        result_names.append(f"{c['modality']}_yaw{c['yaw_deg']:.0f}")

    print(f"Returning {len(result_X_WH)} poses (start_index={start_index})")
    return result_X_WH, result_names, result_q_arms
