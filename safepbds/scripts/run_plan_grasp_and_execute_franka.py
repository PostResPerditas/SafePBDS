"""
Franka-Allegro version of the grasp planning and execution script.
This version uses the 23 DOF (7 arm + 16 hand) PBDS control.
"""

import multiprocessing as mp
from safepbds.utils.perception_utils import get_object_pose_from_perception
from safepbds.utils.streaming_perception import StreamingPerceptionManager
from safepbds.utils.grasp_wrist_sampling import (
    generate_X_WH_candidates_grasp_modality,
    check_fingertip_table_collision_with_fk,
)
from safepbds.systems.mujoco_manip_grasping import FINGERS
import numpy as np
import safepbds.policies.grasp_policy as grasp_policy
import time
import os
import copy

# Set protobuf implementation to avoid version conflicts with deoxys_control
# This must be set before importing any protobuf-dependent modules
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"


NUM_EE_MOVE_STEPS = 60  # Reduced from 100 to 60 for faster motion

# Cached IK model/data to avoid repeated allocation during grid search
# This prevents segfaults from memory churn when IK is called thousands of times
_ik_model_cache = None
_ik_data_cache = None
_ik_config_cache = None


def compute_ik_for_wrist_pose(X_WH, sim):
    """
    Compute IK solution for target wrist pose using MuJoCo and the existing IK pipeline.

    Args:
        X_WH: 4x4 transformation matrix representing target wrist pose in world frame
        sim: MujocoManip simulation object

    Returns:
        q_arm: 7-DOF arm configuration, or None if IK fails
    """
    global _ik_model_cache, _ik_data_cache, _ik_config_cache
    try:
        import mujoco
        from safepbds.utils.franka_config_loader import load_default_config
        from scipy.spatial.transform import Rotation as R

        # Load and cache configuration and MuJoCo model/data
        if _ik_config_cache is None:
            _ik_config_cache = load_default_config()
        config = _ik_config_cache

        if _ik_model_cache is None:
            from deoxys import ROOT_PATH

            _ik_model_cache = mujoco.MjModel.from_xml_path(
                os.path.join(ROOT_PATH, "./assets/franka_emika_panda/scene.xml")
            )
            _ik_data_cache = mujoco.MjData(_ik_model_cache)

        model = _ik_model_cache
        data = _ik_data_cache

        X_EH = config.get_X_EH()  # End-effector to hand transform
        X_EG = config.get_X_EG()  # End-effector to gripper site transform

        # Compute target end-effector pose: X_WE = X_WH @ inv(X_EH)
        X_WE_target = X_WH @ np.linalg.inv(X_EH)

        # Compute target gripper site pose: X_WG = X_WE @ X_EG
        X_WG_target = X_WE_target @ X_EG

        # Extract target position and rotation for gripper site
        p_WG_target = X_WG_target[:3, 3]
        R_WG_target = X_WG_target[:3, :3]

        # Get current arm configuration from simulation
        q_current = sim.data.qpos[sim.arm_joint_q_indices].copy()

        # Initialize with current joint positions
        data.qpos[:7] = q_current
        if model.nq > 7:
            data.qpos[7:] = [0.04] * (model.nq - 7)  # Gripper joints

        # Get grip_site ID
        grip_site_id = model.site("grip_site").id

        # Convert target rotation to quaternion
        q_WG_target = np.zeros(4)
        mujoco.mju_mat2Quat(q_WG_target, R_WG_target.reshape(9, 1))

        # IK parameters
        max_steps = 100
        rot_weight = 10.0
        regularization_threshold = 0.1
        regularization_strength = 3e-2
        max_update_norm = 2.0
        progress_thresh = 20.0

        # Jacobian and error arrays
        jac = np.empty((6, model.nv), dtype=data.qpos.dtype)
        err = np.empty(6, dtype=data.qpos.dtype)
        jac_pos, jac_rot = jac[:3], jac[3:]
        err_pos, err_rot = err[:3], err[3:]

        site_xquat = np.empty(4, dtype=data.qpos.dtype)
        neg_site_xquat = np.empty(4, dtype=data.qpos.dtype)
        error_rot_quat = np.empty(4, dtype=data.qpos.dtype)

        mujoco.mj_fwdPosition(model, data)

        # Run IK iterations
        for steps in range(max_steps):
            site_xpos = data.site(grip_site_id).xpos
            site_xmat = data.site(grip_site_id).xmat

            # Compute errors
            err_pos[:] = p_WG_target - site_xpos
            err_norm = np.linalg.norm(err_pos)

            mujoco.mju_mat2Quat(site_xquat, site_xmat)
            mujoco.mju_negQuat(neg_site_xquat, site_xquat)
            mujoco.mju_mulQuat(error_rot_quat, q_WG_target, neg_site_xquat)
            mujoco.mju_quat2Vel(err_rot, error_rot_quat, 1)
            err_norm += np.linalg.norm(err_rot) * rot_weight

            if err_norm < 1e-10:
                break

            # Compute Jacobian
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, grip_site_id)

            # Solve for joint update
            reg_strength = (
                regularization_strength if err_norm > regularization_threshold else 0.0
            )
            hess_approx = jac.T.dot(jac)
            joint_delta = jac.T.dot(err)

            if reg_strength > 0:
                hess_approx += np.eye(hess_approx.shape[0]) * reg_strength
                update_joints = np.linalg.solve(hess_approx, joint_delta)
            else:
                update_joints = np.linalg.lstsq(hess_approx, joint_delta, rcond=-1)[0]

            update_norm = np.linalg.norm(update_joints)
            progress_criterion = err_norm / update_norm
            if progress_criterion > progress_thresh:
                break
            if update_norm > max_update_norm:
                update_joints *= max_update_norm / update_norm

            mujoco.mj_integratePos(model, data.qpos, update_joints, 1)
            mujoco.mj_fwdPosition(model, data)

        # Check final IK solution quality
        p_WG_achieved = data.site(grip_site_id).xpos
        R_WG_achieved = data.site(grip_site_id).xmat.reshape(3, 3)

        X_WG_achieved = np.eye(4)
        X_WG_achieved[:3, 3] = p_WG_achieved
        X_WG_achieved[:3, :3] = R_WG_achieved

        X_WE_achieved = X_WG_achieved @ np.linalg.inv(X_EG)

        p_error_final = np.linalg.norm(X_WE_achieved[:3, 3] - X_WE_target[:3, 3])
        R_WE_achieved = R.from_matrix(X_WE_achieved[:3, :3])
        R_WE_target = R.from_matrix(X_WE_target[:3, :3])
        R_error_final = (R_WE_achieved.inv() * R_WE_target).magnitude()

        if p_error_final > 0.02 or np.degrees(R_error_final) > 5.0:
            print("Warning: IK solution has significant error")
            print(f"  Position error: {p_error_final * 1000:.2f}mm")
            print(f"  Rotation error: {np.degrees(R_error_final):.2f} degrees")
            return None

        # Check joint limit margins - reject solutions too close to limits
        # This prevents poses that will immediately violate limits during execution
        q_arm = data.qpos[:7].copy()
        q_min = model.jnt_range[:7, 0]
        q_max = model.jnt_range[:7, 1]
        range_size = q_max - q_min
        margin_ratio = 0.05  # 5% margin from limits

        for i in range(7):
            margin = range_size[i] * margin_ratio
            if q_arm[i] < q_min[i] + margin:
                # print(f"IK rejected: joint {i} too close to lower limit")
                return None
            if q_arm[i] > q_max[i] - margin:
                # print(f"IK rejected: joint {i} too close to upper limit")
                return None

        return q_arm

    except Exception as e:
        print(f"Error computing IK: {e}")
        import traceback

        traceback.print_exc()
        return None


def move_arm_to_wrist_pose_via_ik(
    sim, X_WH_target, precomputed_q_arm=None, ik_solver=compute_ik_for_wrist_pose
):
    """
    Move the arm to achieve target wrist pose by directly setting the IK solution.

    Args:
        sim: MujocoManip simulation object
        X_WH_target: Target wrist pose as 4x4 transformation matrix
        precomputed_q_arm: Optional pre-computed IK solution. If provided, skips IK computation.
                          This should be used when the IK was already validated during pose generation.

    Returns:
        success: True if IK solution was found and applied
    """
    try:
        # Use pre-computed IK solution if provided, otherwise compute IK
        if precomputed_q_arm is not None:
            q_arm_target = np.array(precomputed_q_arm)
        else:
            q_arm_target = ik_solver(X_WH_target, sim)

        if q_arm_target is None:
            print("Failed to compute IK for target wrist pose")
            return False
        # Set the arm joints directly to the IK solution
        sim.data.qpos[sim.arm_joint_q_indices] = q_arm_target

        # Keep hand in open configuration
        q_hand_open = np.array(sim.config["hand"]["open_hand_qpos"])
        sim.data.qpos[sim.finger_joint_q_indices] = q_hand_open

        # Forward kinematics to update the simulation state
        sim.forward()

        print("Arm moved to target wrist pose via IK")

        # Verify the achieved pose by getting hand-palm body pose
        try:
            from scipy.spatial.transform import Rotation as R

            # Try to get hand-palm body
            hand_body = None
            for root_name in ["hand-palm", "hand-base", "hand-root", "hand-wrist"]:
                try:
                    hand_body = sim.data.body(root_name)
                    break
                except:
                    continue

            if hand_body is not None:
                # Build achieved hand pose
                X_WH_achieved = np.eye(4)
                X_WH_achieved[:3, 3] = hand_body.xpos
                X_WH_achieved[:3, :3] = hand_body.xmat.reshape(3, 3)

                position_error = np.linalg.norm(
                    X_WH_target[:3, 3] - X_WH_achieved[:3, 3]
                )
                R_target = R.from_matrix(X_WH_target[:3, :3])
                R_achieved = R.from_matrix(X_WH_achieved[:3, :3])
                orientation_error = (R_achieved.inv() * R_target).magnitude()

                print(f"  Position error: {position_error * 1000:.2f}mm")
                print(
                    f"  Orientation error: {np.degrees(orientation_error):.2f} degrees"
                )
        except Exception as e:
            print(f"  Could not verify pose: {e}")

        return True

    except Exception as e:
        print(f"Error moving arm to wrist pose via IK: {e}")
        import traceback

        traceback.print_exc()
        return False


def resolve_penetration_by_wrist_adjustment(
    X_WH: np.ndarray,
    clearance_info: dict,
    observation: dict,
    sim,
    env,
    policy,
    min_finger_clearance: float = 0.01,
    max_iterations: int = 10,
    step_size: float = 0.005,
    verbose: bool = True,
    ik_solver=compute_ik_for_wrist_pose,
) -> tuple:
    """
    Resolve finger-object penetration or insufficient clearance by adjusting wrist position.
    Only adjusts position, not orientation. If resolution fails, the pose should be discarded.

    The adjustment direction is computed by moving the wrist away from the object
    along the line from object center to wrist position.

    Args:
        X_WH: 4x4 transformation matrix of current wrist pose
        clearance_info: Dict from check_finger_clearances with violation info
        observation: Current observation dict
        sim: MujocoManip simulation object
        env: Environment object
        policy: Policy object with is_wrist_pose_feasible method
        min_finger_clearance: Required clearance in meters (default: 0.01 = 1cm)
        max_iterations: Maximum adjustment attempts (default: 5)
        step_size: Distance to move wrist per iteration in meters (default: 5mm)
        verbose: Print debug information

    Returns:
        tuple: (success, adjusted_X_WH, final_observation, message)
            - success: True if clearance achieved
            - adjusted_X_WH: Adjusted wrist pose (or original if failed)
            - final_observation: Updated observation after adjustment
            - message: Description of outcome
    """
    if clearance_info is None or clearance_info.get("all_clear", True):
        return (True, X_WH, observation, "No adjustment needed")

    # Get object position from observation
    object_pose = observation.get("ObjectPose")
    if object_pose is None:
        return (False, X_WH, observation, "Cannot get object pose from observation")

    p_object = object_pose[0].squeeze()[:3]  # Object position in world frame
    p_wrist = X_WH[:3, 3].copy()  # Current wrist position

    # Compute adjustment direction: from object toward wrist (moving away from object)
    direction = p_wrist - p_object
    direction_norm = np.linalg.norm(direction)
    if direction_norm < 1e-6:
        return (False, X_WH, observation, "Wrist too close to object center")
    direction = direction / direction_norm  # Normalize

    # Calculate initial deficit (how much clearance is missing)
    violations = clearance_info.get("violations", [])
    if not violations:
        return (True, X_WH, observation, "No violations to resolve")

    max_deficit = max(v["deficit"] for v in violations)

    if verbose:
        print("Resolving penetration/clearance issue:")
        print(f"  Initial deficit: {max_deficit * 1000:.1f}mm")
        print(f"  Adjustment direction: {direction}")
        for v in violations:
            if v["is_penetrating"]:
                print(
                    f"  {v['finger_name']}: penetrating by {abs(v['distance']) * 1000:.1f}mm"
                )
            else:
                print(
                    f"  {v['finger_name']}: {v['distance'] * 1000:.1f}mm (need {min_finger_clearance * 1000:.0f}mm)"
                )

    current_X_WH = X_WH.copy()
    total_adjustment = 0.0

    for iteration in range(max_iterations):
        # Adaptive step size: larger steps when deficit is larger
        adaptive_step = step_size * (1.0 + max_deficit * 20.0)
        adaptive_step = min(adaptive_step, 0.02)  # Cap at 20mm per step

        # Adjust wrist position (keep orientation unchanged)
        current_X_WH[:3, 3] = current_X_WH[:3, 3] + direction * adaptive_step
        total_adjustment += adaptive_step

        # Apply new wrist pose via IK
        ik_success = move_arm_to_wrist_pose_via_ik(
            sim, current_X_WH, ik_solver=ik_solver
        )
        if not ik_success:
            if verbose:
                print(f"  Iteration {iteration + 1}: IK failed, stopping")
            return (
                False,
                X_WH,
                observation,
                f"IK failed after {total_adjustment * 1000:.1f}mm adjustment",
            )

        # Update observation
        new_observation = env.unwrapped._get_obs()
        info = env.unwrapped._get_info()

        # Check if clearance is now sufficient
        is_feasible, _, new_clearance_info = policy.is_wrist_pose_feasible(
            new_observation,
            info,
            env=env,
            min_finger_clearance=min_finger_clearance,
            verbose=False,
        )

        if verbose:
            min_dist = (
                new_clearance_info["min_clearance_distance"]
                if new_clearance_info
                else 0
            )
            print(
                f"  Iteration {iteration + 1}: moved {adaptive_step * 1000:.1f}mm, min clearance now {min_dist * 1000:.1f}mm"
            )

        if is_feasible:
            if verbose:
                print(
                    f"  Resolved after {iteration + 1} iterations, total adjustment: {total_adjustment * 1000:.1f}mm"
                )
            return (
                True,
                current_X_WH,
                new_observation,
                f"Resolved with {total_adjustment * 1000:.1f}mm wrist adjustment",
            )

        # Update deficit for next iteration
        violations = (
            new_clearance_info.get("violations", []) if new_clearance_info else []
        )
        if violations:
            max_deficit = max(v["deficit"] for v in violations)
        else:
            max_deficit = 0

    # Max iterations reached without success
    if verbose:
        print(
            f"  Failed to resolve after {max_iterations} iterations ({total_adjustment * 1000:.1f}mm total)"
        )
    return (
        False,
        X_WH,
        observation,
        f"Could not resolve after {max_iterations} attempts ({total_adjustment * 1000:.1f}mm adjustment)",
    )


def worker_attempt_grasp(args):
    """
    Worker function for parallel grasp attempts with Franka-Allegro setup.

    Args:
        args: Tuple of (wrist_idx, X_WH, grasp_without_finger, policy_config, cbf_tolerance, precomputed_q_arm)

    Returns:
        Tuple of (wrist_idx, result_dict)
    """
    (
        wrist_idx,
        X_WH,
        grasp_without_finger,
        policy_config,
        cbf_tolerance,
        precomputed_q_arm,
    ) = args

    try:
        # Always use headless mode for parallel workers
        result = attempt_grasp_at_X_WH(
            X_WH,
            grasp_without_finger,
            policy_config,
            cbf_tolerance=cbf_tolerance,
            render_mode=None,
            precomputed_q_arm=precomputed_q_arm,
        )

        return (wrist_idx, result)

    except Exception as e:
        print(f"Worker {wrist_idx}: ERROR - {e}")

        return (
            wrist_idx,
            {
                "success": False,
                "quality": 0.0,
                "final_qpos": np.zeros(23),  # 23 DOF for Franka-Allegro
                "steps": 0,
                "X_WH": X_WH,
            },
        )


def compute_grasp_quality(
    observation, info, policy, grasp_without_finger, cbf_tolerance
):
    """
    Compute grasp quality metric based on force closure and stability.

    Args:
        observation: Current observation dict
        info: Current info dict
        policy: Policy instance (for accessing grasp metrics)
        grasp_without_finger: Finger excluded from grasp (or None)
        cbf_tolerance: CBF tolerance threshold for force closure check

    Returns:
        float: Grasp quality score (higher is better, range ~0-1)
    """
    # Check if object is grasped
    is_grasped = policy.is_object_grasped(
        observation, info, grasp_without_finger, cbf_tolerance, env=None
    )

    if not is_grasped:
        return 0.0  # Failed grasp
    # 1. Force closure quality (l* metric)
    force_closure_scores = []
    for finger in FINGERS:
        if finger == grasp_without_finger:
            continue
        cbf_key = f"ForceClosureCBF_exclude_{finger.name}"
        if cbf_key in observation:
            cbf_value = observation[cbf_key][0]
            force_closure_scores.append(max(0.0, cbf_value))

    if force_closure_scores:
        min_force_closure = min(force_closure_scores)
        force_closure_quality = min(1.0, min_force_closure * 10.0)
    else:
        force_closure_quality = 0.0

    # 2. Object stability
    object_vel = observation["qvel"][:6]
    velocity_norm = np.linalg.norm(object_vel)
    stability_score = np.exp(-velocity_norm / 0.01)

    # 3. Contact quality
    contact_quality_scores = []
    for finger in FINGERS:
        if finger == grasp_without_finger:
            continue
        contact_key = f"FingertipCenterObjectDistanceActionTask_{finger.name}"
        if contact_key in observation:
            distance = float(np.asarray(observation[contact_key][0]).flat[0])
            contact_score = max(0.0, 1.0 - distance / 0.02)
            contact_quality_scores.append(contact_score)

    if contact_quality_scores:
        avg_contact_quality = np.mean(contact_quality_scores)
    else:
        avg_contact_quality = 0.5

    # 4. Grasp geometry
    if "FingertipCenterWorldPose" in observation:
        fingertip_positions = observation["FingertipCenterWorldPose"][:, :3]
        object_pos = observation["qpos"][:3]
        contact_vectors = fingertip_positions - object_pos
        position_variance = np.var(contact_vectors, axis=0).sum()
        geometry_score = min(1.0, position_variance / 0.03)
    else:
        geometry_score = 0.5

    # Combined quality metric
    quality = (
        0.4 * force_closure_quality
        + 0.3 * avg_contact_quality
        + 0.2 * stability_score
        + 0.1 * geometry_score
    )

    # Ensure we return a scalar float, not a numpy array
    # Use np.asarray().item() to properly extract scalar from potential array
    return float(np.asarray(quality).item())


def attempt_grasp_at_X_WH(
    X_WH,
    grasp_without_finger,
    policy_config,
    cbf_tolerance,
    render_mode=None,
    franka_controller=None,
    hardware_mode_config=None,
    reuse_env=None,
    reuse_policy=None,
    reuse_sim=None,
    skip_reset=False,
    disable_hardware_for_planning=True,
    precomputed_q_arm=None,
    ik_solver=compute_ik_for_wrist_pose,
):
    """
    Attempt to grasp object with Franka-Allegro hand at specified wrist pose.

    Args:
        X_WH: Hand wrist pose in WORLD FRAME as 4x4 homogeneous transformation matrix
        grasp_without_finger: Finger to exclude from grasp (or None)
        policy_config: Policy configuration dict
        render_mode: Rendering mode for environment
        franka_controller: FrankaController instance for arm hardware (optional)
        hardware_mode_config: Dict with keys:
            - "arm_hardware_enabled": bool
            - "hand_hardware_enabled": bool
        reuse_env: Optional existing environment to reuse (for single-simulation mode)
        reuse_policy: Optional existing policy to reuse (for single-simulation mode)
        reuse_sim: Optional existing sim to reuse (for single-simulation mode)
        skip_reset: If True and reusing environment, skip the reset call (for first use after creation)
        precomputed_q_arm: Optional pre-computed IK solution from pose generation. If provided,
                          skips IK computation and uses this directly. This eliminates IK failures
                          for poses that were already validated during wrist pose generation.

    Returns:
        dict: Result containing 'success', 'quality', 'final_qpos', 'steps', 'X_WH'
    """
    import gc
    from scipy.spatial.transform import Rotation

    config = copy.deepcopy(policy_config)

    # Extract position and quaternion from 4x4 matrix
    p_WH = X_WH[:3, 3]
    R_WH = X_WH[:3, :3]
    q_WH = Rotation.from_matrix(R_WH).as_quat(scalar_first=True)

    # Update hand configuration with wrist pose
    config["hand"]["pos"] = p_WH.tolist()
    config["hand"]["quat"] = q_WH.tolist()

    # Determine if we're reusing an existing environment or creating a new one
    reusing_env = (
        reuse_env is not None and reuse_policy is not None and reuse_sim is not None
    )

    policy = None
    env = None
    sim = None

    try:
        if reusing_env:
            # Reuse existing environment (single-simulation mode)
            policy = reuse_policy
            env = reuse_env
            sim = reuse_sim

            # CRITICAL: Update sim.config with new wrist pose before reset
            # This ensures that when env.reset() copies default_data to data,
            # and then we run IK, the simulation has the correct target wrist pose
            sim.config["hand"]["pos"] = config["hand"]["pos"]
            sim.config["hand"]["quat"] = config["hand"]["quat"]

            # Temporarily disable hardware syncing for initial planning/IK (only if this is a planning attempt)
            if disable_hardware_for_planning:
                if hasattr(sim, "arm_hardware_enabled") and sim.arm_hardware_enabled:
                    if hasattr(sim, "disable_arm_hardware_syncing"):
                        sim.disable_arm_hardware_syncing()
                if hasattr(sim, "hardware_enabled") and sim.hardware_enabled:
                    if hasattr(sim, "disable_hand_hardware_syncing"):
                        sim.disable_hand_hardware_syncing()

            # Reset object and hand to initial state for subsequent attempts
            # Skip reset on first use since environment was just created and already reset
            if skip_reset:
                # Environment was just created - get current observation and info without resetting
                observation = env.unwrapped._get_obs()
                info = env.unwrapped._get_info()
            else:
                # Subsequent use - reset to ensure clean state
                observation, info = env.reset()

                # CRITICAL: Update object pose in simulation after reset
                # reset() restores the object to its initial position, but we need
                # it at the position specified in config (from perception)
                if "object" in config and "pos" in config["object"]:
                    obj_pos = np.array(config["object"]["pos"])
                    obj_quat = np.array(config["object"]["quat"])
                    sim.data.qpos[0:3] = obj_pos
                    sim.data.qpos[3:7] = obj_quat
                    sim.data.qvel[0:6] = 0.0
                    sim.forward()
                    print(
                        f"  [attempt_grasp] Object pose updated after reset: pos={obj_pos}"
                    )
        else:
            # Create new environment with updated wrist pose (legacy multi-simulation mode)
            # Use Franka version of the policy
            result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                config=config, render_mode=render_mode
            )
            policy, env = result

            # Access sim object through environment wrappers
            if hasattr(env, "sim"):
                sim = env.sim
            elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                sim = env.unwrapped.sim
            elif hasattr(env, "env") and hasattr(env.env, "sim"):
                sim = env.env.sim
            else:
                print("ERROR: Cannot access sim object from environment")
                if env is not None:
                    env.close()
                return {
                    "success": False,
                    "quality": 0.0,
                    "final_qpos": np.zeros(23),  # 23 DOF for Franka-Allegro
                    "steps": 0,
                    "X_WH": X_WH,
                }

            observation, info = env.reset()

            # CRITICAL: Update object pose in simulation after reset
            if "object" in config and "pos" in config["object"]:
                obj_pos = np.array(config["object"]["pos"])
                obj_quat = np.array(config["object"]["quat"])
                sim.data.qpos[0:3] = obj_pos
                sim.data.qpos[3:7] = obj_quat
                sim.data.qvel[0:6] = 0.0
                sim.forward()
                print(f"  [attempt_grasp new env] Object pose updated: pos={obj_pos}")

        # Parse hardware configuration
        arm_hardware_enabled = False
        hand_hardware_enabled = False
        if hardware_mode_config:
            arm_hardware_enabled = hardware_mode_config.get(
                "arm_hardware_enabled", False
            )
            hand_hardware_enabled = hardware_mode_config.get(
                "hand_hardware_enabled", False
            )

        # Check if MujocoManip has hand hardware enabled and connected
        hand_hardware_ready = False
        if hand_hardware_enabled:
            sim_hw_enabled = getattr(sim, "hardware_enabled", False)
            sim_hw_connected = getattr(sim, "hardware_connected", False)
            hand_hardware_ready = sim_hw_enabled and sim_hw_connected

            print("Hand hardware status:")
            print(f"  - sim.hardware_enabled: {sim_hw_enabled}")
            print(f"  - sim.hardware_connected: {sim_hw_connected}")
            print(f"  - hand_hardware_ready: {hand_hardware_ready}")

            if not hand_hardware_ready:
                print("WARNING: Hand hardware not ready")
                hand_hardware_enabled = False

        # Move arm to target wrist pose using IK (simulation only)
        # IMPORTANT: Do this BEFORE enabling arm hardware controller
        # This ensures the simulation starts from the correct pre-grasp configuration
        print("Initializing simulation arm to target wrist pose using IK...")
        ik_success = move_arm_to_wrist_pose_via_ik(
            sim, X_WH, precomputed_q_arm=precomputed_q_arm, ik_solver=ik_solver
        )

        if not ik_success:
            print("Failed to move arm to target wrist pose")
            if not reusing_env:
                env.close()
                del policy
                del env
                gc.collect()
            return {
                "success": False,
                "quality": 0.0,
                "final_qpos": np.zeros(23),
                "steps": 0,
                "X_WH": X_WH,
                "failure_reason": "IK failed",
            }

        # CRITICAL: Update observation to reflect the IK-initialized state
        # This ensures observation["qpos"] matches sim.data.qpos before we start sending commands
        observation = env.unwrapped._get_obs()
        info = env.unwrapped._get_info()
        print("Observation updated after IK initialization")

        # Capture initial arm configuration for reproducibility
        # This allows Stage 2 execution to use the exact same IK solution
        initial_q_arm = sim.data.qpos[sim.arm_joint_q_indices].copy()

        # Check if wrist pose is feasible (each finger needs at least 1cm clearance from object)
        MIN_FINGER_CLEARANCE = 0.01  # 1cm minimum clearance
        is_feasible, reason, clearance_info = policy.is_wrist_pose_feasible(
            observation,
            info,
            env=env,
            min_finger_clearance=MIN_FINGER_CLEARANCE,
            verbose=True,
        )

        # If not feasible, attempt to resolve by adjusting wrist position
        current_X_WH = X_WH.copy()
        if not is_feasible:
            print(f"Initial wrist pose not feasible: {reason}")
            print("Attempting to resolve by adjusting wrist position...")

            resolution_success, adjusted_X_WH, new_observation, resolution_msg = (
                resolve_penetration_by_wrist_adjustment(
                    X_WH=current_X_WH,
                    clearance_info=clearance_info,
                    observation=observation,
                    sim=sim,
                    env=env,
                    policy=policy,
                    min_finger_clearance=MIN_FINGER_CLEARANCE,
                    ik_solver=ik_solver,
                    max_iterations=5,
                    step_size=0.005,
                    verbose=True,
                )
            )

            if resolution_success:
                print(f"Wrist pose adjusted successfully: {resolution_msg}")
                current_X_WH = adjusted_X_WH
                observation = new_observation
                is_feasible = True
            else:
                print(f"Failed to resolve: {resolution_msg}")
                if not reusing_env:
                    env.close()
                    del policy
                    del env
                    gc.collect()
                return {
                    "success": False,
                    "quality": 0.0,
                    "final_qpos": np.zeros(23),
                    "steps": 0,
                    "X_WH": X_WH,
                    "failure_reason": f"Wrist pose not feasible: {reason} ({resolution_msg})",
                }

        # CRITICAL: Update default_data to preserve this arm configuration for future resets
        # When reusing the environment, this ensures subsequent resets start from this arm pose
        if reusing_env:
            from safepbds.systems import mujoco_utils

            mujoco_utils.copy_mjdata(sim.default_data, sim.data)
            # Clear caches to ensure fresh computation after configuration change
            env.unwrapped.pbds.clear_cache()
            sim.fingertips_object_mjcontact_cache = {}

        # NOW set/enable arm controller on simulation - AFTER simulation is initialized
        # This prevents the controller from sending commands based on uninitialized state
        if arm_hardware_enabled and franka_controller is not None:
            if reusing_env:
                # When reusing environment, controller should already be set, just enable it
                print("Enabling arm hardware syncing...")
                if hasattr(sim, "enable_arm_hardware_syncing"):
                    sim.enable_arm_hardware_syncing()
                else:
                    sim.set_arm_controller(franka_controller, enable_hardware=True)
            else:
                # When creating new environment, set the controller
                print("Enabling arm hardware controller...")
                sim.set_arm_controller(franka_controller, enable_hardware=True)

        # Enable hand hardware syncing if needed
        if hand_hardware_enabled:
            if reusing_env and hasattr(sim, "enable_hand_hardware_syncing"):
                print("Enabling hand hardware syncing...")
                sim.enable_hand_hardware_syncing()

        print("Starting PBDS control for grasping...")
        if arm_hardware_enabled:
            print("  - Arm: Hardware mirroring enabled")
        else:
            print("  - Arm: Simulation only")
        if hand_hardware_enabled:
            print("  - Hand: Hardware mirroring enabled")

            # Initialize hardware hand to match simulation's current state
            # This ensures the hardware hand starts from the same configuration as simulation
            try:
                # Extract the actual hand joint positions from the updated observation
                q_hand_initial = (
                    observation["qpos"][sim.finger_joint_q_indices].copy().squeeze()
                )
                print("[INIT] Sending initial hand configuration to hardware:")
                print(f"  q_hand from simulation: {q_hand_initial}")
                print(
                    f"  Expected open_hand_qpos: {sim.config['hand']['open_hand_qpos']}"
                )

                sim.send_joint_positions_to_hardware(
                    q_hand_initial,
                    fingertip_p_desired_offset=None,
                    fingers_in_contact=np.zeros(4),
                    use_positioning_mode=True,  # Use JOINT_PD for stable open palm positioning
                )
                time.sleep(0.2)  # Give hardware time to reach initial position
                print("[INIT] Hand hardware initialized to match simulation")
            except Exception as e:
                print(f"Warning: Failed to initialize hand hardware: {e}")
        else:
            print("  - Hand: Simulation only")

        # Execute grasping
        step_count = 0
        max_steps = sim.config["grasp"]["timeout_steps"]
        done = False

        # Variables to store grasp configuration for maintaining squeeze
        grasp_q_hand = None
        grasp_offsets = None
        grasp_fingers_in_contact = None

        # Arm motion monitoring and safety limits
        max_dq_arm = np.zeros(7)
        max_ddq_arm = np.zeros(7)
        FRANKA_VEL_LIMITS = np.array([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610])
        FRANKA_ACCEL_LIMITS = np.array(sim.config["arm"]["acceleration_limits"])
        arm_limit_exceeded = False
        arm_limit_reason = None

        while not done and step_count < max_steps:
            # Set policy to grasping state
            policy.state = grasp_policy.GraspPolicyState.GRASPING

            # Compute actions for grasping (PBDS computes torques for all 23 DOF)
            action_dict = policy.compute_actions(
                observation,
                info,
                finger_to_move=grasp_without_finger,
                p_PF_target=None,
                next_removable_finger=None,
                grasp_with_minimal_fingers=(grasp_without_finger is not None),
            )

            # Step environment - PBDS updates simulation state
            observation, reward, terminated, truncated, info = env.unwrapped.step(
                action_dict, suppress_qp_failure=True
            )
            done = terminated or truncated

            # Monitor arm velocity and acceleration
            dq_arm = observation["qvel"][sim.arm_joint_qdot_indices].flatten()
            ddq_arm = sim.data.qacc[sim.arm_joint_qdot_indices]
            max_dq_arm = np.maximum(max_dq_arm, np.abs(dq_arm))
            max_ddq_arm = np.maximum(max_ddq_arm, np.abs(ddq_arm))

            # Safety check: terminate if limits exceeded
            vel_ratio = np.abs(dq_arm) / FRANKA_VEL_LIMITS
            np.abs(ddq_arm) / FRANKA_ACCEL_LIMITS
            if np.any(vel_ratio > 1.0):
                joint_idx = np.argmax(vel_ratio)
                arm_limit_exceeded = True
                arm_limit_reason = f"Velocity limit exceeded on joint {joint_idx}: {np.abs(dq_arm[joint_idx]):.3f} > {FRANKA_VEL_LIMITS[joint_idx]:.3f} rad/s"
                print(f"[SAFETY] {arm_limit_reason}")
                break
            # if np.any(accel_ratio > 1.0):
            #     joint_idx = np.argmax(accel_ratio)
            #     arm_limit_exceeded = True
            #     arm_limit_reason = f"Acceleration limit exceeded on joint {joint_idx}: {np.abs(ddq_arm[joint_idx]):.3f} > {FRANKA_ACCEL_LIMITS[joint_idx]:.3f} rad/s^2"
            #     print(f"[SAFETY] {arm_limit_reason}")
            #     breakpoint()
            #     break

            # ============================================
            # HARDWARE MIRRORING: Send hand commands
            # Note: Arm commands are now handled automatically by MujocoManip
            # via the step() method when arm_controller is set
            # ============================================
            if hand_hardware_enabled and hand_hardware_ready:
                # Extract hand joint positions from simulation
                # observation["qpos"] is the full state vector (world + robot + object)
                # sim.finger_joint_q_indices are global indices into this full vector
                q_hand = (
                    observation["qpos"][sim.finger_joint_q_indices].copy().squeeze()
                )

                # Send hand commands to Allegro hardware
                try:
                    fingers_in_contact = np.zeros(4)
                    sim.send_joint_positions_to_hardware(
                        q_hand,
                        fingertip_p_desired_offset=None,
                        fingers_in_contact=fingers_in_contact,
                    )
                except Exception as e:
                    print(f"Warning: Failed to send hand commands: {e}")

            step_count += 1

            # Warn on palm-object CBF violations
            palm_cbf_val = observation.get("PalmObjectDistanceCBF")
            if palm_cbf_val is not None:
                if hasattr(palm_cbf_val, "__len__"):
                    palm_val = (
                        float(palm_cbf_val[0])
                        if len(palm_cbf_val) > 0
                        else float(palm_cbf_val)
                    )
                else:
                    palm_val = float(palm_cbf_val)
                if palm_val < 0:
                    print(
                        f"\n[WARNING Step {step_count}] PALM-OBJECT CBF VIOLATION: {palm_val:.6f}"
                    )

            # Warn on proximal-object CBF violations
            for finger in FINGERS:
                proximal_cbf_val = observation.get(
                    f"ProximalObjectDistanceCBF_{finger.name}"
                )
                if proximal_cbf_val is not None:
                    if hasattr(proximal_cbf_val, "__len__"):
                        proximal_val = (
                            float(proximal_cbf_val[0])
                            if len(proximal_cbf_val) > 0
                            else float(proximal_cbf_val)
                        )
                    else:
                        proximal_val = float(proximal_cbf_val)
                    if proximal_val < 0:
                        print(
                            f"\n[WARNING Step {step_count}] PROXIMAL-OBJECT CBF VIOLATION ({finger.name}): {proximal_val:.6f}"
                        )

            # Check for early termination conditions BEFORE checking grasp success
            try:
                should_terminate, termination_reason = (
                    policy.should_terminate_grasp_early(
                        observation,
                        info,
                        env=env,
                        step_count=step_count,
                        max_steps=max_steps,
                        verbose=(step_count % 20 == 0),  # Print every 20 steps
                    )
                )
                if should_terminate:
                    print(
                        f"\nEARLY TERMINATION after {step_count} steps: {termination_reason}"
                    )
                    break  # Exit grasp loop early
            except Exception as e:
                # If early termination check fails, log but continue
                if step_count % 50 == 0:
                    print(
                        f"Warning: Early termination check failed at step {step_count}: {e}"
                    )

            # Check if grasp is successful
            is_grasped = policy.is_object_grasped(
                observation,
                info,
                grasp_without_finger,
                cbf_tolerance,
                verbose=False,
                env=env,
            )
            if is_grasped:
                print(f"Grasp successful at step {step_count}!")

                # Apply squeezing offsets for hand hardware if enabled
                if hand_hardware_enabled and hand_hardware_ready:
                    fingers_in_contact = np.ones(4)
                    if grasp_without_finger is not None:
                        fingers_in_contact[grasp_without_finger.value] = 0

                    print("\n[SQUEEZE] Computing grasp forces...")
                    print(f"[SQUEEZE] Fingers in contact: {fingers_in_contact}")

                    try:
                        # Compute penetration offsets based on optimal grasp forces
                        fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                            fingers_in_contact=fingers_in_contact,
                            max_penetration_depth=sim.config["hardware"][
                                "max_penetration_depth"
                            ],
                            external_wrench=None,
                        )

                        if fingertip_offsets is not None:
                            fingertip_offsets = fingertip_offsets
                            print(
                                f"[SQUEEZE] Computed fingertip offsets (before scaling): {fingertip_offsets}"
                            )
                            print(
                                f"[SQUEEZE] Scaled fingertip offsets (2.5x): {fingertip_offsets}"
                            )
                            print(
                                f"[SQUEEZE] Max offset magnitude: {np.max(np.abs(fingertip_offsets)):.4f}m"
                            )
                        else:
                            print(
                                "[SQUEEZE] WARNING: No fingertip offsets computed (no contacts detected)"
                            )
                            print("[SQUEEZE] Will send squeeze command without offsets")

                        q_hand_final = (
                            observation["qpos"][sim.finger_joint_q_indices]
                            .copy()
                            .squeeze()
                        )

                        # Send initial squeeze command
                        success = sim.send_joint_positions_to_hardware(
                            q_hand_final,
                            fingertip_p_desired_offset=fingertip_offsets,
                            fingers_in_contact=fingers_in_contact,
                        )

                        if success:
                            print(
                                "[SQUEEZE] Successfully sent initial grasp squeeze command"
                            )
                        else:
                            print(
                                "[SQUEEZE] WARNING: Failed to send initial squeeze command"
                            )

                        # Store grasp configuration (for reference only - not used for continuous commands)
                        grasp_q_hand = q_hand_final.copy()
                        grasp_offsets = (
                            fingertip_offsets.copy()
                            if fingertip_offsets is not None
                            else None
                        )
                        grasp_fingers_in_contact = fingers_in_contact.copy()

                        # Hardware will maintain this squeeze configuration automatically
                        # No need to send additional commands
                        print(
                            "[SQUEEZE] Grasp configuration sent - hand will maintain squeeze automatically"
                        )

                    except Exception as e:
                        print(f"[SQUEEZE] ERROR: Failed to apply grasp squeeze: {e}")
                        import traceback

                        traceback.print_exc()

                break

        # Compute final grasp quality
        quality = compute_grasp_quality(
            observation, info, policy, grasp_without_finger, cbf_tolerance
        )

        # Get final configuration (23 DOF for Franka-Allegro)
        # Last 23 elements are robot DOF
        final_qpos = observation["qpos"][-23:].copy()

        # Check success (arm limit violation overrides grasp success)
        if arm_limit_exceeded:
            is_success = False
            failure_reason = arm_limit_reason
        else:
            is_success = policy.is_object_grasped(
                observation,
                info,
                grasp_without_finger,
                cbf_tolerance,
                verbose=False,
                env=env,
            )
            failure_reason = None

        # If grasp failed, print verbose diagnostics to explain why
        if not is_success and not arm_limit_exceeded:
            # Helper to extract scalar from observation
            def get_obs_scalar(obs_value):
                if obs_value is None:
                    return None
                val = obs_value[0]  # Get position part of (pos, vel) tuple
                while hasattr(val, "__len__") and len(val) == 1:
                    val = val[0]
                return float(val)

            # Check if this was a timeout (reached max steps without success)
            is_timeout = step_count >= max_steps
            timeout_str = " (TIMEOUT)" if is_timeout else ""

            print(
                f"\n--- GRASP FAILED after {step_count} steps{timeout_str} - Diagnostics: ---"
            )

            # Get threshold for contact checking
            threshold = policy.config["lift_drop_policy"]["finger_contact_threshold"]

            # Print force closure CBF values (cbf_tolerance comes from function parameter)
            print(f"\n  Force Closure CBF Values (threshold: {cbf_tolerance}):")
            fcbf_none_raw = observation.get("ForceClosureCBF_exclude_None")
            fcbf_none = (
                get_obs_scalar(fcbf_none_raw) if fcbf_none_raw is not None else None
            )
            if fcbf_none is not None:
                status = "PASS" if fcbf_none >= cbf_tolerance else "FAIL"
                print(f"    ForceClosureCBF_exclude_None: {fcbf_none:.4f} ({status})")
            else:
                print("    ForceClosureCBF_exclude_None: NOT AVAILABLE")

            # Check force closure excluding each finger
            for finger in FINGERS:
                key = f"ForceClosureCBF_exclude_{finger.name}"
                fc_raw = observation.get(key)
                if fc_raw is not None:
                    fc_val = get_obs_scalar(fc_raw)
                    status = "PASS" if fc_val >= cbf_tolerance else "FAIL"
                    print(f"    {key}: {fc_val:.4f} ({status})")

            # Print fingertip distances
            print(
                f"\n  Fingertip-Object Distances (threshold: {threshold}m = {threshold * 1000:.1f}mm):"
            )
            finger_dists = {}
            for finger in FINGERS:
                if finger == grasp_without_finger:
                    print(f"    {finger.name}: SKIPPED (excluded finger)")
                    continue
                key = f"FingertipObjectDistanceActionTask_{finger.name}"
                if key in observation:
                    dist_raw = observation[key][0]
                    dist = float(np.array(dist_raw).flatten()[0])
                    finger_dists[finger.name] = dist
                    status = "PASS" if dist <= threshold else "FAIL"
                    excess_mm = (dist - threshold) * 1000 if dist > threshold else 0
                    excess_str = (
                        f" (exceeds by {excess_mm:.2f}mm)" if dist > threshold else ""
                    )
                    print(
                        f"    {finger.name}: {dist:.4f}m = {dist * 1000:.2f}mm ({status}){excess_str}"
                    )
                else:
                    print(f"    {finger.name}: KEY NOT FOUND")

            # Print fingertip attractor convergence status
            print("\n  Fingertip Attractor Errors:")
            for finger in FINGERS:
                key = f"FingertipObjectAttractor_{finger.name}"
                if key in observation:
                    attr_raw = observation[key][0]
                    attr_val = np.array(attr_raw).flatten()
                    error_norm = np.linalg.norm(attr_val)
                    print(
                        f"    {finger.name}: error_norm={error_norm:.4f}, raw={attr_val[:3]}..."
                    )
                else:
                    # Try alternate key format
                    key2 = f"FingertipObjectContactAttractorTask_{finger.name}"
                    if key2 in observation:
                        attr_raw = observation[key2][0]
                        attr_val = np.array(attr_raw).flatten()
                        error_norm = np.linalg.norm(attr_val)
                        print(f"    {finger.name}: error_norm={error_norm:.4f}")

            # Print palm-object CBF value
            print("\n  Palm-Object CBF Value:")
            palm_cbf_val = observation.get("PalmObjectDistanceCBF")
            if palm_cbf_val is not None:
                if hasattr(palm_cbf_val, "__len__"):
                    val = (
                        float(palm_cbf_val[0])
                        if len(palm_cbf_val) > 0
                        else float(palm_cbf_val)
                    )
                else:
                    val = float(palm_cbf_val)
                status = "OK" if val >= 0 else "VIOLATED"
                print(f"    Palm: {val:.6f} ({status})")
            else:
                print("    Palm: NOT IN OBSERVATION")

            # Print proximal-object CBF values
            print("\n  Proximal-Object CBF Values:")
            for finger in FINGERS:
                proximal_cbf_key = f"ProximalObjectDistanceCBF_{finger.name}"
                proximal_cbf_val = observation.get(proximal_cbf_key)
                if proximal_cbf_val is not None:
                    if hasattr(proximal_cbf_val, "__len__"):
                        val = (
                            float(proximal_cbf_val[0])
                            if len(proximal_cbf_val) > 0
                            else float(proximal_cbf_val)
                        )
                    else:
                        val = float(proximal_cbf_val)
                    status = "OK" if val >= 0 else "VIOLATED"
                    print(f"    {finger.name}: {val:.6f} ({status})")
                else:
                    print(f"    {finger.name}: NOT IN OBSERVATION")

            # Print any CBF constraint violations
            print("\n  CBF Constraint Status:")
            cbf_keys = [
                k
                for k in observation.keys()
                if "CBF" in k and k != "ForceClosureCBF_exclude_None"
            ]
            cbf_violations = []
            for key in sorted(cbf_keys):
                if "ForceClosureCBF_exclude_" in key:
                    continue  # Already printed above
                try:
                    cbf_raw = observation.get(key)
                    if cbf_raw is not None:
                        cbf_val = get_obs_scalar(cbf_raw)
                        if cbf_val < cbf_tolerance:
                            cbf_violations.append((key, cbf_val))
                except Exception:
                    pass
            if cbf_violations:
                for key, val in cbf_violations:
                    print(f"    VIOLATED: {key} = {val:.4f}")
            else:
                print("    No CBF violations detected")

            # Determine primary failure reason
            if fcbf_none is not None and fcbf_none < cbf_tolerance:
                failure_reason = (
                    f"Force closure failed (CBF={fcbf_none:.3f} < {cbf_tolerance})"
                )
            else:
                far_fingers = [(f, d) for f, d in finger_dists.items() if d > threshold]
                if far_fingers:
                    finger_details = ", ".join(
                        [
                            f"{f}={d:.4f}m (exceeds by {(d - threshold) * 1000:.2f}mm)"
                            for f, d in far_fingers
                        ]
                    )
                    failure_reason = f"Fingers too far from object (threshold={threshold}m): {finger_details}"
                elif is_timeout:
                    failure_reason = (
                        f"Timeout after {step_count} steps - grasp did not converge"
                    )
                else:
                    failure_reason = "Unknown failure reason"

            print(f"\n--- Primary failure reason: {failure_reason} ---\n")

        result = {
            "success": is_success,
            "quality": quality,
            "final_qpos": final_qpos,
            "steps": step_count,
            "X_WH": current_X_WH,  # Use adjusted wrist pose (may differ from original if penetration was resolved)
            "X_WH_original": X_WH,  # Keep original for reference
            "initial_q_arm": initial_q_arm,  # IK solution used for reproducibility in Stage 2
            "grasp_q_hand": grasp_q_hand,
            "grasp_offsets": grasp_offsets,
            "grasp_fingers_in_contact": grasp_fingers_in_contact,
            "failure_reason": failure_reason,
        }

        # Clean up only if we created a new environment (not reusing)
        if not reusing_env:
            env.close()
            del policy
            del env
            gc.collect()

        return result

    except Exception as e:
        error_msg = str(e)
        print(f"ERROR in attempt_grasp_at_X_WH: {error_msg}")
        import traceback

        traceback.print_exc()

        # Clean up on error only if we created a new environment (not reusing)
        if not reusing_env:
            if env is not None:
                try:
                    env.close()
                except:
                    pass
            if policy is not None:
                del policy
            gc.collect()

        # Determine failure reason from exception
        if "QP" in error_msg or "infeasible" in error_msg:
            failure_reason = "QP solver infeasible"
        elif "IK" in error_msg:
            failure_reason = "IK failed"
        else:
            failure_reason = f"Exception: {error_msg[:50]}"

        return {
            "success": False,
            "quality": 0.0,
            "final_qpos": np.zeros(23),
            "steps": step_count if "step_count" in dir() else 0,
            "X_WH": X_WH,
            "failure_reason": failure_reason,
        }


def attempt_grasp_at_X_WH_with_streaming(
    X_WH,
    grasp_without_finger,
    policy_config,
    cbf_tolerance,
    render_mode=None,
    franka_controller=None,
    hardware_mode_config=None,
    reuse_env=None,
    reuse_policy=None,
    reuse_sim=None,
    skip_reset=False,
    disable_hardware_for_planning=True,
    streaming_manager=None,
    precomputed_q_arm=None,
):
    """
    Attempt to grasp object with Franka-Allegro hand at specified wrist pose with streaming perception.

    This is an enhanced version that supports continuous object pose updates during grasp execution.

    Args:
        X_WH: Hand wrist pose in WORLD FRAME as 4x4 homogeneous transformation matrix
        grasp_without_finger: Finger to exclude from grasp (or None)
        policy_config: Policy configuration dict
        render_mode: Rendering mode for environment
        franka_controller: FrankaController instance for arm hardware (optional)
        hardware_mode_config: Dict with hardware enable flags
        reuse_env: Optional existing environment to reuse
        reuse_policy: Optional existing policy to reuse
        reuse_sim: Optional existing sim to reuse
        skip_reset: If True and reusing environment, skip the reset call
        disable_hardware_for_planning: Disable hardware for planning phase
        streaming_manager: StreamingPerceptionManager instance for continuous updates
                          (updates are applied as soon as new measurements arrive)
        precomputed_q_arm: Optional pre-computed IK solution from pose generation.

    Returns:
        dict: Result containing 'success', 'quality', 'final_qpos', 'steps', 'X_WH'
    """
    import gc
    from scipy.spatial.transform import Rotation

    config = copy.deepcopy(policy_config)

    # Extract position and quaternion from 4x4 matrix
    p_WH = X_WH[:3, 3]
    R_WH = X_WH[:3, :3]
    q_WH = Rotation.from_matrix(R_WH).as_quat(scalar_first=True)

    # Update hand configuration with wrist pose
    config["hand"]["pos"] = p_WH.tolist()
    config["hand"]["quat"] = q_WH.tolist()

    # Determine if we're reusing an existing environment or creating a new one
    reusing_env = (
        reuse_env is not None and reuse_policy is not None and reuse_sim is not None
    )

    policy = None
    env = None
    sim = None

    try:
        if reusing_env:
            # Reuse existing environment (single-simulation mode)
            policy = reuse_policy
            env = reuse_env
            sim = reuse_sim

            # Update sim.config with new wrist pose before reset
            sim.config["hand"]["pos"] = config["hand"]["pos"]
            sim.config["hand"]["quat"] = config["hand"]["quat"]

            # Temporarily disable hardware syncing for initial planning/IK
            if disable_hardware_for_planning:
                if hasattr(sim, "arm_hardware_enabled") and sim.arm_hardware_enabled:
                    if hasattr(sim, "disable_arm_hardware_syncing"):
                        sim.disable_arm_hardware_syncing()
                if hasattr(sim, "hardware_enabled") and sim.hardware_enabled:
                    if hasattr(sim, "disable_hand_hardware_syncing"):
                        sim.disable_hand_hardware_syncing()

            # Reset or get initial observation
            if skip_reset:
                observation = env.unwrapped._get_obs()
                info = env.unwrapped._get_info()
            else:
                observation, info = env.reset()

                # CRITICAL: Update object pose in simulation after reset
                if "object" in config and "pos" in config["object"]:
                    obj_pos = np.array(config["object"]["pos"])
                    obj_quat = np.array(config["object"]["quat"])
                    sim.data.qpos[0:3] = obj_pos
                    sim.data.qpos[3:7] = obj_quat
                    sim.data.qvel[0:6] = 0.0
                    sim.forward()
                    print(
                        f"  [attempt_grasp_streaming] Object pose updated: pos={obj_pos}"
                    )
        else:
            # Create new environment with updated wrist pose
            result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                config=config, render_mode=render_mode
            )
            policy, env = result

            # Access sim object through environment wrappers
            if hasattr(env, "sim"):
                sim = env.sim
            elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                sim = env.unwrapped.sim
            elif hasattr(env, "env") and hasattr(env.env, "sim"):
                sim = env.env.sim
            else:
                print("ERROR: Cannot access sim object from environment")
                if env is not None:
                    env.close()
                return {
                    "success": False,
                    "quality": 0.0,
                    "final_qpos": np.zeros(23),  # 23 DOF for Franka-Allegro
                    "steps": 0,
                    "X_WH": X_WH,
                }

            observation, info = env.reset()

            # CRITICAL: Update object pose in simulation after reset
            if "object" in config and "pos" in config["object"]:
                obj_pos = np.array(config["object"]["pos"])
                obj_quat = np.array(config["object"]["quat"])
                sim.data.qpos[0:3] = obj_pos
                sim.data.qpos[3:7] = obj_quat
                sim.data.qvel[0:6] = 0.0
                sim.forward()
                print(f"  [attempt_grasp new env] Object pose updated: pos={obj_pos}")

        # Parse hardware configuration
        arm_hardware_enabled = False
        hand_hardware_enabled = False
        if hardware_mode_config:
            arm_hardware_enabled = hardware_mode_config.get(
                "arm_hardware_enabled", False
            )
            hand_hardware_enabled = hardware_mode_config.get(
                "hand_hardware_enabled", False
            )

        # Check if MujocoManip has hand hardware enabled and connected
        hand_hardware_ready = False
        if hand_hardware_enabled:
            sim_hw_enabled = getattr(sim, "hardware_enabled", False)
            sim_hw_connected = getattr(sim, "hardware_connected", False)
            hand_hardware_ready = sim_hw_enabled and sim_hw_connected

            print("Hand hardware status:")
            print(f"  - sim.hardware_enabled: {sim_hw_enabled}")
            print(f"  - sim.hardware_connected: {sim_hw_connected}")
            print(f"  - hand_hardware_ready: {hand_hardware_ready}")

            if not hand_hardware_ready:
                print("WARNING: Hand hardware not ready")
                hand_hardware_enabled = False

        # Move arm to target wrist pose using IK (simulation only)
        print("Initializing simulation arm to target wrist pose using IK...")
        ik_success = move_arm_to_wrist_pose_via_ik(
            sim, X_WH, precomputed_q_arm=precomputed_q_arm
        )

        if not ik_success:
            print("Failed to move arm to target wrist pose")
            if not reusing_env:
                env.close()
                del policy
                del env
                gc.collect()
            return {
                "success": False,
                "quality": 0.0,
                "final_qpos": np.zeros(23),
                "steps": 0,
                "X_WH": X_WH,
                "failure_reason": "IK failed",
            }

        # Update observation to reflect the IK-initialized state
        observation = env.unwrapped._get_obs()
        info = env.unwrapped._get_info()
        print("Observation updated after IK initialization")

        # Capture initial arm configuration for reproducibility
        # This allows Stage 2 execution to use the exact same IK solution
        initial_q_arm = sim.data.qpos[sim.arm_joint_q_indices].copy()

        # Check if wrist pose is feasible (each finger needs at least 1cm clearance from object)
        MIN_FINGER_CLEARANCE = 0.01  # 1cm minimum clearance
        is_feasible, reason, clearance_info = policy.is_wrist_pose_feasible(
            observation,
            info,
            env=env,
            min_finger_clearance=MIN_FINGER_CLEARANCE,
            verbose=True,
        )

        # If not feasible, attempt to resolve by adjusting wrist position
        current_X_WH = X_WH.copy()
        if not is_feasible:
            print(f"Initial wrist pose not feasible: {reason}")
            print("Attempting to resolve by adjusting wrist position...")

            resolution_success, adjusted_X_WH, new_observation, resolution_msg = (
                resolve_penetration_by_wrist_adjustment(
                    X_WH=current_X_WH,
                    clearance_info=clearance_info,
                    observation=observation,
                    sim=sim,
                    env=env,
                    policy=policy,
                    min_finger_clearance=MIN_FINGER_CLEARANCE,
                    max_iterations=5,
                    step_size=0.005,
                    verbose=True,
                )
            )

            if resolution_success:
                print(f"Wrist pose adjusted successfully: {resolution_msg}")
                current_X_WH = adjusted_X_WH
                observation = new_observation
                is_feasible = True
            else:
                print(f"Failed to resolve: {resolution_msg}")
                if not reusing_env:
                    env.close()
                    del policy
                    del env
                    gc.collect()
                return {
                    "success": False,
                    "quality": 0.0,
                    "final_qpos": np.zeros(23),
                    "steps": 0,
                    "X_WH": X_WH,
                    "failure_reason": f"Wrist pose not feasible: {reason} ({resolution_msg})",
                }

        # Update default_data to preserve this arm configuration for future resets
        if reusing_env:
            from safepbds.systems import mujoco_utils

            mujoco_utils.copy_mjdata(sim.default_data, sim.data)
            # Clear caches to ensure fresh computation after configuration change
            env.unwrapped.pbds.clear_cache()
            sim.fingertips_object_mjcontact_cache = {}

        # NOW set/enable arm controller on simulation - AFTER simulation is initialized
        if arm_hardware_enabled and franka_controller is not None:
            if reusing_env:
                print("Enabling arm hardware syncing...")
                if hasattr(sim, "enable_arm_hardware_syncing"):
                    sim.enable_arm_hardware_syncing()
                else:
                    sim.set_arm_controller(franka_controller, enable_hardware=True)
            else:
                print("Enabling arm hardware controller...")
                sim.set_arm_controller(franka_controller, enable_hardware=True)

        # Enable hand hardware syncing if needed
        if hand_hardware_enabled:
            if reusing_env and hasattr(sim, "enable_hand_hardware_syncing"):
                print("Enabling hand hardware syncing...")
                sim.enable_hand_hardware_syncing()

        print("Starting PBDS control for grasping...")
        if arm_hardware_enabled:
            print("  - Arm: Hardware mirroring enabled")
        else:
            print("  - Arm: Simulation only")
        if hand_hardware_enabled:
            print("  - Hand: Hardware mirroring enabled")

            # Initialize hardware hand to match simulation's current state
            try:
                q_hand_initial = (
                    observation["qpos"][sim.finger_joint_q_indices].copy().squeeze()
                )
                print("[INIT] Sending initial hand configuration to hardware:")
                print(f"  q_hand from simulation: {q_hand_initial}")
                print(
                    f"  Expected open_hand_qpos: {sim.config['hand']['open_hand_qpos']}"
                )

                sim.send_joint_positions_to_hardware(
                    q_hand_initial,
                    fingertip_p_desired_offset=None,
                    fingers_in_contact=np.zeros(4),
                    use_positioning_mode=True,  # Use JOINT_PD for stable open palm positioning
                )
                time.sleep(0.2)  # Give hardware time to reach initial position
                print("[INIT] Hand hardware initialized to match simulation")
            except Exception as e:
                print(f"Warning: Failed to initialize hand hardware: {e}")
        else:
            print("  - Hand: Simulation only")

        # Initialize streaming perception tracking
        if streaming_manager and streaming_manager.enable_streaming:
            print("\n[STREAMING] Perception streaming enabled")
            print(f"  - Update rate: {streaming_manager.update_rate_hz} Hz")
            print("  - Updates applied: as soon as new measurements arrive")
            print(
                f"  - Smoothing: {'ON' if streaming_manager.pose_smoothing else 'OFF'}"
            )

        # Execute grasping
        step_count = 0
        max_steps = sim.config["grasp"]["timeout_steps"]
        done = False
        perception_updates = 0
        last_perception_timestamp = None

        # Variables to store grasp configuration for maintaining squeeze
        grasp_q_hand = None
        grasp_offsets = None
        grasp_fingers_in_contact = None

        while not done and step_count < max_steps:
            # Set policy to grasping state
            policy.state = grasp_policy.GraspPolicyState.GRASPING

            # Compute actions for grasping (PBDS computes torques for all 23 DOF)
            action_dict = policy.compute_actions(
                observation,
                info,
                finger_to_move=grasp_without_finger,
                p_PF_target=None,
                next_removable_finger=None,
                grasp_with_minimal_fingers=(grasp_without_finger is not None),
            )

            # Step environment - PBDS updates simulation state
            observation, reward, terminated, truncated, info = env.unwrapped.step(
                action_dict, suppress_qp_failure=True
            )
            done = terminated or truncated

            # ============================================
            # STREAMING PERCEPTION UPDATE
            # Update object pose AFTER env.step() to override physics
            # ============================================
            if streaming_manager:
                current_time = time.time()

                # Get latest pose from streaming manager
                latest_pose = streaming_manager.get_latest_pose()

                # Check if this is new perception data (timestamp changed)
                if latest_pose is not None:
                    is_new_data = (
                        last_perception_timestamp is None
                        or latest_pose.timestamp != last_perception_timestamp
                    )

                if latest_pose is not None and is_new_data:
                    # Calculate latency: how old is this perception data?
                    perception_latency = current_time - latest_pose.timestamp

                    # Get current object pose from simulation BEFORE update
                    sim.data.qpos[:3].copy()
                    sim.data.qpos[3:7].copy()

                    # Always update object pose in simulation when new data arrives
                    # Update sim.data.qpos (always 1D) directly
                    sim.data.qpos[:3] = latest_pose.position
                    sim.data.qpos[3:7] = latest_pose.quaternion
                    sim.data.qvel[:6] = 0.0  # Zero out object velocities
                    sim.forward()

                    # Read back from simulation to VERIFY it was actually updated
                    sim_pos_after = sim.data.qpos[:3].copy()
                    sim_quat_after = sim.data.qpos[3:7].copy()

                    # Update observation with new state
                    observation = env.unwrapped._get_obs()
                    info = env.unwrapped._get_info()

                    # Verify the update actually happened
                    np.linalg.norm(sim_pos_after - latest_pose.position)
                    np.linalg.norm(sim_quat_after - latest_pose.quaternion)

                    # Always log first 10 updates with detailed timing

                    # WARNING if latency exceeds 4Hz threshold
                    if perception_latency > 0.25:  # 250ms = 4Hz
                        print(
                            f"  *** WARNING: LATENCY TOO HIGH ({perception_latency * 1000:.1f}ms > 250ms) ***"
                        )
                    perception_updates += 1
                    # Update last perception timestamp
                    last_perception_timestamp = latest_pose.timestamp

            # ============================================
            # HARDWARE MIRRORING: Send hand commands
            # ============================================
            if hand_hardware_enabled and hand_hardware_ready:
                # Extract hand joint positions from simulation
                q_hand = (
                    observation["qpos"][sim.finger_joint_q_indices].copy().squeeze()
                )

                # Send hand commands to Allegro hardware
                try:
                    fingers_in_contact = np.zeros(4)
                    sim.send_joint_positions_to_hardware(
                        q_hand,
                        fingertip_p_desired_offset=None,
                        fingers_in_contact=fingers_in_contact,
                    )
                except Exception as e:
                    print(f"Warning: Failed to send hand commands: {e}")

            step_count += 1

            # Warn on palm-object CBF violations
            palm_cbf_val = observation.get("PalmObjectDistanceCBF")
            if palm_cbf_val is not None:
                if hasattr(palm_cbf_val, "__len__"):
                    palm_val = (
                        float(palm_cbf_val[0])
                        if len(palm_cbf_val) > 0
                        else float(palm_cbf_val)
                    )
                else:
                    palm_val = float(palm_cbf_val)
                if palm_val < 0:
                    print(
                        f"\n[WARNING Step {step_count}] PALM-OBJECT CBF VIOLATION: {palm_val:.6f}"
                    )

            # Warn on proximal-object CBF violations
            for finger in FINGERS:
                proximal_cbf_val = observation.get(
                    f"ProximalObjectDistanceCBF_{finger.name}"
                )
                if proximal_cbf_val is not None:
                    if hasattr(proximal_cbf_val, "__len__"):
                        proximal_val = (
                            float(proximal_cbf_val[0])
                            if len(proximal_cbf_val) > 0
                            else float(proximal_cbf_val)
                        )
                    else:
                        proximal_val = float(proximal_cbf_val)
                    if proximal_val < 0:
                        print(
                            f"\n[WARNING Step {step_count}] PROXIMAL-OBJECT CBF VIOLATION ({finger.name}): {proximal_val:.6f}"
                        )

            # Check for early termination conditions
            try:
                should_terminate, termination_reason = (
                    policy.should_terminate_grasp_early(
                        observation,
                        info,
                        env=env,
                        step_count=step_count,
                        max_steps=max_steps,
                        verbose=(step_count % 20 == 0),
                    )
                )
                if should_terminate:
                    print(
                        f"\nEARLY TERMINATION after {step_count} steps: {termination_reason}"
                    )
                    break
            except Exception as e:
                if step_count % 50 == 0:
                    print(
                        f"Warning: Early termination check failed at step {step_count}: {e}"
                    )

            # Check if grasp is successful
            is_grasped = policy.is_object_grasped(
                observation,
                info,
                grasp_without_finger,
                cbf_tolerance,
                verbose=False,
                env=env,
            )
            if is_grasped:
                print(f"Grasp successful at step {step_count}!")

                # Log streaming perception stats
                if streaming_manager and streaming_manager.enable_streaming:
                    print(
                        f"[STREAMING] Total perception updates applied: {perception_updates}"
                    )

                # Apply squeezing offsets for hand hardware if enabled
                if hand_hardware_enabled and hand_hardware_ready:
                    fingers_in_contact = np.ones(4)
                    if grasp_without_finger is not None:
                        fingers_in_contact[grasp_without_finger.value] = 0

                    print("\n[SQUEEZE] Computing grasp forces...")
                    print(f"[SQUEEZE] Fingers in contact: {fingers_in_contact}")

                    try:
                        # Compute penetration offsets based on optimal grasp forces
                        fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                            fingers_in_contact=fingers_in_contact,
                            max_penetration_depth=sim.config["hardware"][
                                "max_penetration_depth"
                            ],
                            external_wrench=None,
                        )

                        if fingertip_offsets is not None:
                            print(
                                f"[SQUEEZE] Computed fingertip offsets: {fingertip_offsets}"
                            )
                        else:
                            print("[SQUEEZE] WARNING: No fingertip offsets computed")

                        q_hand_final = (
                            observation["qpos"][sim.finger_joint_q_indices]
                            .copy()
                            .squeeze()
                        )

                        # Send initial squeeze command
                        success = sim.send_joint_positions_to_hardware(
                            q_hand_final,
                            fingertip_p_desired_offset=fingertip_offsets,
                            fingers_in_contact=fingers_in_contact,
                        )

                        if success:
                            print(
                                "[SQUEEZE] Successfully sent initial grasp squeeze command"
                            )
                        else:
                            print(
                                "[SQUEEZE] WARNING: Failed to send initial squeeze command"
                            )

                        # Store grasp configuration
                        grasp_q_hand = q_hand_final.copy()
                        grasp_offsets = (
                            fingertip_offsets.copy()
                            if fingertip_offsets is not None
                            else None
                        )
                        grasp_fingers_in_contact = fingers_in_contact.copy()

                        print(
                            "[SQUEEZE] Grasp configuration sent - hand will maintain squeeze automatically"
                        )

                    except Exception as e:
                        print(f"[SQUEEZE] ERROR: Failed to apply grasp squeeze: {e}")
                        import traceback

                        traceback.print_exc()

                break

        # Compute final grasp quality
        quality = compute_grasp_quality(
            observation, info, policy, grasp_without_finger, cbf_tolerance
        )

        # Get final configuration (23 DOF for Franka-Allegro)
        final_qpos = observation["qpos"][-23:].copy()

        # Check success
        is_success = policy.is_object_grasped(
            observation,
            info,
            grasp_without_finger,
            cbf_tolerance,
            verbose=False,
            env=env,
        )

        result = {
            "success": is_success,
            "quality": quality,
            "final_qpos": final_qpos,
            "steps": step_count,
            "X_WH": current_X_WH,  # Use adjusted wrist pose (may differ from original if penetration was resolved)
            "X_WH_original": X_WH,  # Keep original for reference
            "initial_q_arm": initial_q_arm,  # IK solution used for reproducibility in Stage 2
            "grasp_q_hand": grasp_q_hand,
            "grasp_offsets": grasp_offsets,
            "grasp_fingers_in_contact": grasp_fingers_in_contact,
            "perception_updates": perception_updates,
        }

        # Clean up only if we created a new environment (not reusing)
        if not reusing_env:
            env.close()
            del policy
            del env
            gc.collect()

        return result

    except Exception as e:
        print(f"ERROR in attempt_grasp_at_X_WH_with_streaming: {e}")
        import traceback

        traceback.print_exc()

        # Clean up on error only if we created a new environment (not reusing)
        if not reusing_env:
            if env is not None:
                try:
                    env.close()
                except:
                    pass
            if policy is not None:
                del policy
            gc.collect()

        return {
            "success": False,
            "quality": 0.0,
            "final_qpos": np.zeros(23),
            "steps": 0,
            "X_WH": X_WH,
        }


def run_grasp_planning_and_execution_franka(
    object_name="002_master_chef_can",
    hand="right",
    headless=False,
    seed=None,
    use_perception=False,
    grasp_without_finger=None,
    num_parallel_workers=4,
    force_sequential=False,
    hardware=False,
    hardware_arm=False,
    hardware_hand=False,
    mock_arm=False,
    zmq_address="tcp://localhost:5556",
    single_grasp=False,
    persistent_state=None,
    streaming_perception=False,
    perception_update_rate=30.0,
    perception_smoothing=False,
    skip_sim_grasp_planning=False,
    visualize_wrist_poses=False,
):
    """
    Run grasp planning and execution for Franka-Allegro setup with 23 DOF PBDS control.

    Args:
        object_name: Name of object to grasp
        hand: "left" or "right" hand
        headless: Run without visualization
        seed: Random seed
        use_perception: Use perception for object pose (recommended for continuous grasping)
        grasp_without_finger: Exclude this finger from grasp
        num_parallel_workers: Number of parallel workers
        force_sequential: Force sequential execution (for visualization of each attempt)
        hardware: Enable hardware mode for both arm and hand
        hardware_arm: Enable hardware mode for arm only
        hardware_hand: Enable hardware mode for hand only
        mock_arm: Enable mock arm mode for testing
        zmq_address: ZMQ server address for hand hardware
        single_grasp: If True, exit after one grasp. If False (default), continuous grasping mode.
        persistent_state: Dict containing shared_env, shared_policy, shared_sim, and controller
                         to reuse across grasp cycles. If None, new state is created.
        streaming_perception: Enable continuous object pose streaming during grasp execution
        perception_update_rate: Rate (Hz) at which to fetch perception updates
        perception_smoothing: Apply exponential smoothing to reduce perception jitter
        skip_sim_grasp_planning: Skip simulation testing and execute directly on hardware

    Returns:
        tuple: (result_dict, persistent_state)
            - result_dict: Dict with 'success', 'quality', 'final_qpos', 'steps', 'X_WH'
            - persistent_state: Dict with simulation state for reuse in next cycle

    Note:
        In continuous mode (single_grasp=False), the persistent_state dict is used to
        maintain simulation environments and controllers across grasp cycles, avoiding
        expensive recreation. Enable use_perception to get fresh object observations.
        Enable streaming_perception for continuous updates during grasp execution.
    """
    if seed is not None:
        np.random.seed(seed)
        import random

        random.seed(seed)

    # Initialize or reuse persistent state
    if persistent_state is None:
        persistent_state = {
            "shared_env": None,
            "shared_policy": None,
            "shared_sim": None,
            "controller": None,
            "wrist_pose_index": 0,
        }

    # Determine hardware modes
    arm_hardware_enabled = hardware or hardware_arm
    hand_hardware_enabled = hardware or hardware_hand

    # Mock arm mode enables the Franka controller pipeline but in mock mode
    arm_mock_enabled = mock_arm and not arm_hardware_enabled

    # Initialize or reuse Franka controller
    controller = persistent_state.get("controller", None)
    franka_utils = None

    if controller is None and (arm_hardware_enabled or arm_mock_enabled):
        print(f"\n{'=' * 60}")
        if arm_hardware_enabled:
            print("INITIALIZING FRANKA CONTROLLER (HARDWARE MODE)")
        else:
            print("INITIALIZING FRANKA CONTROLLER (MOCK MODE)")
        print(f"{'=' * 60}")

        try:
            from safepbds.utils import franka_deoxys_utils as franka_utils

            # Use mock mode if mock_arm flag set OR if hardware is not enabled
            use_mock_mode = arm_mock_enabled or not arm_hardware_enabled
            # Only use visualizer if not in headless mode
            controller = franka_utils.get_controller(
                mock_mode=use_mock_mode, use_visualizer=(not headless)
            )

            if use_mock_mode:
                print("Franka controller initialized in MOCK MODE")
                print("  - No real robot connection")
                print("  - PyBullet visualization available")
                print("  - Full control pipeline testing enabled")
            else:
                print("Franka controller initialized in HARDWARE MODE")
                print("  - Connected to real robot")
            print(f"{'=' * 60}\n")

        except ImportError as e:
            print(f"ERROR: Failed to import Franka utilities: {e}")
            print("Make sure safepbds.utils.franka_deoxys_utils module exists")
            controller = None
            franka_utils = None
        except Exception as e:
            print(f"ERROR: Failed to initialize Franka controller: {e}")
            print("\nFalling back to SIMULATION-ONLY mode.")
            controller = None
            franka_utils = None

        # Save controller to persistent state for reuse
        if controller is not None:
            persistent_state["controller"] = controller
            print("Controller saved to persistent state for reuse in continuous mode")
    elif controller is not None:
        print("Reusing existing Franka controller from previous grasp cycle")

    # Get configuration for Franka-Allegro
    # This now automatically merges panda_allegro base config with object-specific config
    policy_config = grasp_policy.get_config(object_name, hand)

    # Load planning config to get cbf_tolerance (force_closure_threshold)
    import safepbds.utils.json_utils as json_utils

    planning_config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../planning/configs/object_surface_gaiting_planning_allegro_default.json",
    )
    planner_config = json_utils.load_json_config(planning_config_path)
    cbf_tolerance = planner_config.get("force_closure_threshold")
    print(f"Using cbf_tolerance (force_closure_threshold): {cbf_tolerance}")

    # Save to persistent state for access in continuous grasping loop
    persistent_state["policy_config"] = policy_config
    persistent_state["cbf_tolerance"] = cbf_tolerance
    persistent_state["hand_hardware_enabled"] = hand_hardware_enabled

    # Verify arm is configured (should be set by get_config)
    assert policy_config["arm_type"] == "franka"

    # Get object pose
    if use_perception:
        object_pos, object_quat = get_object_pose_from_perception()
        # Combine into single array [x, y, z, qw, qx, qy, qz]
        object_pose = np.concatenate([object_pos, object_quat])
        # Update config with actual measured pose
        policy_config["object"]["pos"] = object_pos.tolist()
        policy_config["object"]["quat"] = object_quat.tolist()
    else:
        # Get from config - need to combine position and quaternion into single array
        object_pos = policy_config["object"]["pos"]
        object_quat = policy_config["object"]["quat"]  # [qw, qx, qy, qz]
        # Combine into single array [x, y, z, qw, qx, qy, qz]
        object_pose = np.concatenate([object_pos, object_quat])

    # Initialize streaming perception manager if requested
    streaming_manager = None
    if streaming_perception and use_perception:
        print(f"\n{'=' * 60}")
        print("INITIALIZING STREAMING PERCEPTION")
        print(f"{'=' * 60}")
        streaming_manager = StreamingPerceptionManager(
            enable_streaming=True,
            update_rate_hz=perception_update_rate,
            pose_smoothing=perception_smoothing,
            smoothing_factor=0.3,  # Reasonable default
        )

        # Start streaming in background
        streaming_manager.start()

        # Wait for initial pose
        print("Waiting for initial perception data...")
        initial_pose = streaming_manager.wait_for_initial_pose(timeout=5.0)

        if initial_pose:
            print(f"  Initial position: {initial_pose.position}")
            print(f"  Initial quaternion: {initial_pose.quaternion}")
            print(f"  Streaming rate: {perception_update_rate} Hz")
            print("  Updates applied: as soon as new measurements arrive")
            print(f"  Smoothing: {'ENABLED' if perception_smoothing else 'DISABLED'}")
        else:
            print(
                "WARNING: No initial perception data received, continuing with static pose"
            )
            streaming_manager.stop()
            streaming_manager = None
        print(f"{'=' * 60}\n")

    # Get object mesh path and configure custom mesh if needed
    if object_name.startswith("custom:"):
        # For custom objects, extract the mesh path from the config
        obj_spec = object_name[7:]  # Remove "custom:" prefix

        # Determine mesh path
        if os.path.isabs(obj_spec) or obj_spec.endswith(".obj"):
            # Direct file path provided
            object_mesh_path = obj_spec
            texture_path = ""
            print(f"Loading custom mesh from file: {object_mesh_path}")
        else:
            # Object name from the object-scan directory. Set OBJECT_SCANS_DIR
            # to the directory holding <object>/OBJ/3DModel.obj scans.
            scan_dir = os.environ.get("OBJECT_SCANS_DIR")
            if not scan_dir:
                raise ValueError(
                    "Custom object scans requested but OBJECT_SCANS_DIR is not "
                    "set. Point it at the directory holding "
                    "<object>/OBJ/3DModel.obj."
                )
            object_mesh_path = os.path.join(scan_dir, obj_spec, "OBJ", "3DModel.obj")
            texture_path = os.path.join(
                scan_dir,
                obj_spec,
                "OBJ",
                "3DModel",
                "baked_mesh_tex0.png",
            )

            if not os.path.exists(texture_path):
                texture_path = ""

            print(f"Loading custom mesh: {obj_spec}")
            print(f"  Mesh: {object_mesh_path}")
            print(f"  Texture: {texture_path or 'None'}")

        # Check mesh exists
        if not os.path.exists(object_mesh_path):
            raise FileNotFoundError(f"Mesh file not found: {object_mesh_path}")

        # Configure custom mesh in policy config at runtime
        policy_config["object"]["custom_mesh"]["mesh_path"] = object_mesh_path
        policy_config["object"]["custom_mesh"]["texture_path"] = texture_path
        policy_config["object"]["custom_mesh"]["mass"] = 0.3  # kg
    else:
        # YCB object
        repo_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        ycb_dir = os.path.join(repo_root, "external", "YCB_sim")
        object_mesh_path = os.path.join(ycb_dir, "meshes", f"{object_name}.msh")

    # Configure hardware for MujocoManip (hand hardware)
    print(f"\n{'=' * 60}")
    print("HARDWARE CONFIGURATION")
    print(f"{'=' * 60}")
    if arm_hardware_enabled:
        print("Franka Arm: HARDWARE MODE (real robot)")
    elif arm_mock_enabled:
        print("Franka Arm: MOCK MODE (Deoxys simulation)")
    else:
        print("Franka Arm: DISABLED (MuJoCo IK only)")

    print(
        f"Allegro Hand Hardware: {'ENABLED' if hand_hardware_enabled else 'DISABLED'}"
    )
    if hand_hardware_enabled:
        print(f"ZMQ Server Address: {zmq_address}")
    print(f"{'=' * 60}\n")

    # Configure hand hardware in policy_config for simulation testing
    # Initialize hardware connection but keep it disabled for planning phase
    # This allows us to enable it later for final execution without recreating the environment
    if "hardware" not in policy_config:
        policy_config["hardware"] = {}
    # Set enabled = hand_hardware_enabled so the connection is established during init
    # We'll disable it immediately after creation for the planning phase
    policy_config["hardware"]["enabled"] = hand_hardware_enabled
    policy_config["hardware"]["zmq_address"] = zmq_address
    policy_config["hardware"]["sync_simulation_with_hardware"] = False

    # Attempt grasps at each wrist pose
    best_result = None
    best_quality = -1.0
    render_mode = None if headless else "human"

    # Generate wrist pose candidates based on current object pose
    # This happens here so it can be regenerated with new object pose in continuous mode
    # Get the current wrist pose index from persistent state
    current_wrist_index = persistent_state.get("wrist_pose_index", 0)

    # In skip_sim mode, we'll generate wrist poses one at a time inside the execution loop
    # with fresh perception updates. For now, just set X_WH_candidates to empty list.
    # In simulation mode, we generate all poses upfront since perception doesn't update.
    if not skip_sim_grasp_planning:
        print(f"\nGenerating wrist pose candidates for object at pos={object_pose[:3]}")
        print("Mode: SIMULATION (all IK-valid poses)")
        print(f"Starting from wrist pose index: {current_wrist_index}")

        # Ensure simulation is available for IK/FK-based collision checking during pose generation
        shared_sim_for_poses = persistent_state.get("shared_sim", None)
        if shared_sim_for_poses is None:
            print("Creating simulation environment for wrist pose generation...")
            result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                config=policy_config, render_mode=render_mode
            )
            shared_policy, shared_env = result

            # Access sim object through environment wrappers
            if hasattr(shared_env, "sim"):
                shared_sim_for_poses = shared_env.sim
            elif hasattr(shared_env, "unwrapped") and hasattr(
                shared_env.unwrapped, "sim"
            ):
                shared_sim_for_poses = shared_env.unwrapped.sim
            elif hasattr(shared_env, "env") and hasattr(shared_env.env, "sim"):
                shared_sim_for_poses = shared_env.env.sim
            else:
                raise RuntimeError("Failed to access simulation object")

            # Update persistent state with new shared resources
            persistent_state["shared_env"] = shared_env
            persistent_state["shared_policy"] = shared_policy
            persistent_state["shared_sim"] = shared_sim_for_poses

        X_WH_candidates, X_WH_names, X_WH_q_arms = (
            generate_X_WH_candidates_grasp_modality(
                object_pose=object_pose,
                mesh_path=object_mesh_path,
                hand_config=policy_config["hand"],
                hand_side=hand,
                start_index=current_wrist_index,
                sim=shared_sim_for_poses,
                ik_func=compute_ik_for_wrist_pose,
            )
        )
        print(
            f"Generated {len(X_WH_candidates)} wrist pose candidates (indices {current_wrist_index} to {current_wrist_index + len(X_WH_candidates) - 1})"
        )

        # Interactive visualization of wrist poses if requested
        # Allow visualization even in headless mode (can use offscreen rendering)
        if visualize_wrist_poses and len(X_WH_candidates) > 0:
            print(f"\n{'=' * 60}")
            print("WRIST POSE VISUALIZATION MODE")
            print(f"{'=' * 60}")
            print("Controls:")
            print("  SPACE/ENTER: Next pose")
            print("  1-5: Jump to specific pose")
            print("  P: Print pose info")
            print("  Q/ESC: Exit and continue")
            print(f"\nShowing {len(X_WH_candidates)} wrist pose candidates")

            # Get shared_sim from persistent state if available
            shared_sim = persistent_state.get("shared_sim", None)

            # Use the shared sim from persistent state if available
            if shared_sim is None:
                print("Creating simulation environment for visualization...")
                # Create environment and policy using the same method as grasp attempts
                # Use appropriate render mode based on headless flag
                render_mode = None if headless else "human"
                result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                    config=policy_config, render_mode=render_mode
                )
                shared_policy, shared_env = result

                # Access sim object through environment wrappers
                if hasattr(shared_env, "sim"):
                    shared_sim = shared_env.sim
                elif hasattr(shared_env, "unwrapped") and hasattr(
                    shared_env.unwrapped, "sim"
                ):
                    shared_sim = shared_env.unwrapped.sim
                elif hasattr(shared_env, "env") and hasattr(shared_env.env, "sim"):
                    shared_sim = shared_env.env.sim
                else:
                    print("ERROR: Cannot access sim object from shared environment")
                    raise RuntimeError("Failed to access simulation object")

                # Update persistent state with new shared resources
                persistent_state["shared_env"] = shared_env
                persistent_state["shared_policy"] = shared_policy
                persistent_state["shared_sim"] = shared_sim

            current_pose_idx = 0

            iteration_count = 0

            # Store the initial object pose (first 7 DOF of qpos)
            initial_object_qpos = shared_sim.data.qpos[:7].copy()

            while True:
                iteration_count += 1
                # Get current wrist pose and pre-computed IK solution
                X_WH = X_WH_candidates[current_pose_idx]
                pose_name = (
                    X_WH_names[current_pose_idx]
                    if current_pose_idx < len(X_WH_names)
                    else f"pose_{current_pose_idx + 1}"
                )

                # Use pre-computed IK solution (already validated during generation)
                q_arm_target = (
                    X_WH_q_arms[current_pose_idx]
                    if current_pose_idx < len(X_WH_q_arms)
                    else None
                )

                if q_arm_target is not None:
                    # Preserve object pose (first 7 DOF)
                    shared_sim.data.qpos[:7] = initial_object_qpos

                    # Set arm configuration
                    # The arm joints depend on the system configuration
                    if (
                        hasattr(shared_sim, "arm_joint_q_indices")
                        and shared_sim.arm_joint_q_indices is not None
                    ):
                        # Use the actual arm joint indices from the simulation
                        shared_sim.data.qpos[shared_sim.arm_joint_q_indices] = (
                            q_arm_target
                        )
                    else:
                        # Fallback: arm joints are typically after object (7-13)
                        arm_indices = list(range(7, 14))
                        shared_sim.data.qpos[arm_indices] = q_arm_target

                    # Set hand to open palm configuration
                    if hasattr(shared_sim, "finger_joint_q_indices"):
                        # Use the actual finger joint indices from the simulation
                        hand_indices = shared_sim.finger_joint_q_indices
                    else:
                        # Fallback: hand joints typically follow arm joints
                        hand_indices = list(range(14, 30))  # Adjust based on hand DOF

                    open_palm_positions = policy_config["hand"]["open_hand_qpos"]
                    shared_sim.data.qpos[hand_indices] = open_palm_positions

                    # Reset velocities to zero to avoid drift
                    shared_sim.data.qvel[:] = 0

                    # Update simulation
                    shared_sim.forward(visualize=True)

                    # Check for table collision using FK
                    open_palm_qpos = np.array(policy_config["hand"]["open_hand_qpos"])
                    table_collision, fingertip_positions, _ = (
                        check_fingertip_table_collision_with_fk(
                            sim=shared_sim,
                            q_arm=q_arm_target,
                            open_palm_qpos=open_palm_qpos,
                            table_z=0.0,
                            margin=0.02,
                            debug=False,
                        )
                    )

                    # Get ACTUAL achieved hand pose from simulation (not target!)
                    # Try common hand body names for different model configurations
                    actual_hand_pos = None
                    actual_hand_rot = None
                    for body_name in [
                        "robot-palm",
                        "hand-palm",
                        "hand-base",
                        "hand-root",
                    ]:
                        try:
                            hand_body = shared_sim.data.body(body_name)
                            actual_hand_pos = hand_body.xpos.copy()
                            actual_hand_rot = hand_body.xmat.reshape(3, 3).copy()
                            break
                        except:
                            continue

                    if actual_hand_pos is not None:
                        # Compute Euler angles for meaningful orientation display
                        from scipy.spatial.transform import Rotation as R_scipy

                        euler_achieved = R_scipy.from_matrix(actual_hand_rot).as_euler(
                            "xyz", degrees=True
                        )

                        # Compute position error vs target
                        pos_error = (
                            np.linalg.norm(actual_hand_pos - X_WH[:3, 3]) * 1000
                        )  # mm

                        # Show actual achieved pose with Euler angles and collision status
                        collision_status = (
                            "TABLE COLLISION" if table_collision else "OK"
                        )
                        print(
                            f"\rPose {current_pose_idx + 1}/{len(X_WH_candidates)}: {pose_name.upper():8} | "
                            f"Pos: [{actual_hand_pos[0]:.2f}, {actual_hand_pos[1]:.2f}, {actual_hand_pos[2]:.2f}] | "
                            f"RPY: [{euler_achieved[0]:.0f}, {euler_achieved[1]:.0f}, {euler_achieved[2]:.0f}] | "
                            f"{collision_status}",
                            end="",
                            flush=True,
                        )
                        if pos_error > 5.0:
                            print(f" | Err: {pos_error:.0f}mm", end="", flush=True)

                        # Print fingertip heights if collision detected
                        if table_collision:
                            print(
                                "\n    Fingertip Z positions (table at z=0.0, margin=0.02m):"
                            )
                            for finger_name, pos in fingertip_positions.items():
                                status = "BELOW" if pos[2] < 0.02 else "OK"
                                print(f"      {finger_name}: z={pos[2]:.4f}m {status}")
                    else:
                        # Fallback: show target pose if we can't read actual
                        position = X_WH[:3, 3]
                        print(
                            f"\rPose {current_pose_idx + 1}/{len(X_WH_candidates)}: {pose_name.upper():8} | "
                            f"Target: [{position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}] (actual pose unavailable)",
                            end="",
                            flush=True,
                        )
                else:
                    print(
                        f"\rPose {current_pose_idx + 1}/{len(X_WH_candidates)}: {pose_name.upper():8} - IK FAILED (unreachable)",
                        end="",
                        flush=True,
                    )

                # Update viewer if not headless
                if not headless and hasattr(shared_env, "render"):
                    shared_env.render()

                # In headless mode or for automated testing, just cycle through poses
                if headless:
                    # Automatic cycling in headless mode
                    time.sleep(1.0)  # Show each pose for 1 second

                    # Check if we've shown all poses
                    if iteration_count >= len(X_WH_candidates):
                        print("\n\nVisualization complete - cycled through all poses")
                        break

                    current_pose_idx = (current_pose_idx + 1) % len(X_WH_candidates)
                else:
                    # Interactive mode when not headless
                    # Simple keyboard input handling
                    time.sleep(0.5)  # Small delay to allow visualization

                    # For now, let's use simple input
                    # In a full implementation, you'd integrate with MuJoCo's keyboard callbacks
                    user_input = input("\n> ")  # Simple input prompt

                    if user_input.lower() in ["q", "quit", "exit"]:
                        print("\nExiting visualization mode...")
                        break
                    elif user_input.lower() in ["", " ", "n", "next"]:
                        current_pose_idx = (current_pose_idx + 1) % len(X_WH_candidates)
                    elif user_input.lower() in ["b", "back", "prev"]:
                        current_pose_idx = (current_pose_idx - 1) % len(X_WH_candidates)
                    elif user_input.lower() in ["p", "print"]:
                        from scipy.spatial.transform import Rotation as R_scipy

                        print(
                            f"\nDetailed info for Pose {current_pose_idx + 1} ({pose_name}):"
                        )
                        # Show target pose
                        target_euler = R_scipy.from_matrix(X_WH[:3, :3]).as_euler(
                            "xyz", degrees=True
                        )
                        print("  TARGET Pose:")
                        print(
                            f"    Position: [{X_WH[0, 3]:.4f}, {X_WH[1, 3]:.4f}, {X_WH[2, 3]:.4f}]"
                        )
                        print(
                            f"    Euler RPY (deg): [{target_euler[0]:.1f}, {target_euler[1]:.1f}, {target_euler[2]:.1f}]"
                        )
                        print(
                            f"    Palm normal (X): [{X_WH[0, 0]:.3f}, {X_WH[1, 0]:.3f}, {X_WH[2, 0]:.3f}]"
                        )
                        print(
                            f"    Middle finger (Z): [{X_WH[0, 2]:.3f}, {X_WH[1, 2]:.3f}, {X_WH[2, 2]:.3f}]"
                        )
                        # Show achieved pose
                        if actual_hand_pos is not None and actual_hand_rot is not None:
                            achieved_euler = R_scipy.from_matrix(
                                actual_hand_rot
                            ).as_euler("xyz", degrees=True)
                            pos_err = (
                                np.linalg.norm(actual_hand_pos - X_WH[:3, 3]) * 1000
                            )
                            rot_err = (
                                R_scipy.from_matrix(actual_hand_rot).inv()
                                * R_scipy.from_matrix(X_WH[:3, :3])
                            ).magnitude()
                            print("  ACHIEVED Pose:")
                            print(
                                f"    Position: [{actual_hand_pos[0]:.4f}, {actual_hand_pos[1]:.4f}, {actual_hand_pos[2]:.4f}]"
                            )
                            print(
                                f"    Euler RPY (deg): [{achieved_euler[0]:.1f}, {achieved_euler[1]:.1f}, {achieved_euler[2]:.1f}]"
                            )
                            print("  ERROR:")
                            print(f"    Position: {pos_err:.2f} mm")
                            print(f"    Rotation: {np.degrees(rot_err):.2f} deg")
                    elif user_input in ["1", "2", "3", "4", "5"]:
                        new_idx = int(user_input) - 1
                        if new_idx < len(X_WH_candidates):
                            current_pose_idx = new_idx
                        else:
                            print(f"Only {len(X_WH_candidates)} poses available")

            print(f"\n{'=' * 60}")
            print("Continuing with grasp planning...")
            print(f"{'=' * 60}\n")
    else:
        # Skip_sim mode: wrist poses will be generated inside the loop with fresh perception
        X_WH_candidates = []
        X_WH_q_arms = []
        print("\nMode: HARDWARE (will generate poses with fresh perception)")
        print(f"Starting from wrist pose index: {current_wrist_index}")

    # Check if we should skip simulation and go directly to hardware
    if skip_sim_grasp_planning:
        # Skip simulation testing - we'll try each wrist pose directly on hardware
        print(f"\n{'=' * 60}")
        print("SKIPPING SIMULATION - DIRECT HARDWARE EXECUTION MODE")
        print(f"{'=' * 60}")
        print(
            f"Will attempt up to {len(X_WH_candidates)} wrist poses directly on hardware"
        )
        print("\nSkipping Stage 1 (simulation testing)")
        print("Proceeding directly to Stage 2 (PBDS control execution)")

        # We'll iterate through wrist poses directly in the hardware execution section
        # Set best_result to None to trigger the hardware execution loop
        best_result = None
        skip_sim_mode = True
    else:
        skip_sim_mode = False
        # Original simulation testing flow
        # Determine whether to run in parallel or sequential
        use_parallel = (
            num_parallel_workers > 1
            and len(X_WH_candidates) > 1
            and not force_sequential
            and headless
        )  # Only use parallel in headless mode

        # Initialize shared variables to None - they are only set in sequential mode
        # This ensures they're defined in both code paths for later checks
        shared_env = None
        shared_policy = None
        shared_sim = None

        if use_parallel:
            # Parallel execution (headless only)
            print(
                f"Running {len(X_WH_candidates)} grasp attempts in parallel with {num_parallel_workers} workers"
            )

            # Prepare arguments for workers (include pre-computed IK solutions)
            worker_args = [
                (i, X_WH, grasp_without_finger, policy_config, cbf_tolerance, q_arm)
                for i, (X_WH, q_arm) in enumerate(zip(X_WH_candidates, X_WH_q_arms))
            ]

            # Run workers using 'spawn' context to avoid fork issues with MuJoCo/OpenGL
            # The default 'fork' method can cause hangs when MuJoCo resources are initialized
            # before forking, as child processes inherit corrupted OpenGL/mutex state
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=num_parallel_workers) as pool:
                results = pool.map(worker_attempt_grasp, worker_args)

            # Find best result
            for wrist_idx, result in results:
                print(
                    f"Wrist {wrist_idx}: Success={result['success']}, Quality={result['quality']:.3f}"
                )

                # Only count grasps with quality > 0 as valid best grasps
                if result["quality"] > 0 and result["quality"] > best_quality:
                    best_quality = result["quality"]
                    best_result = result
        else:
            # Sequential execution - always use single simulation instance
            print(f"Running {len(X_WH_candidates)} grasp attempts sequentially")
            if not headless:
                print("Visualization enabled - each attempt will be shown")

            # Reuse or create simulation instance
            shared_env = persistent_state.get("shared_env", None)
            shared_policy = persistent_state.get("shared_policy", None)
            shared_sim = persistent_state.get("shared_sim", None)

            if shared_env is None:
                # Create single simulation instance for all grasp attempts
                print("\n" + "=" * 60)
                print("Creating single simulation instance for all grasp attempts")
                print("=" * 60)

                # Create environment once with initial configuration
                initial_config = copy.deepcopy(policy_config)
                result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                    config=initial_config, render_mode=render_mode
                )
                shared_policy, shared_env = result

                # Access sim object
                shared_sim = None
                if hasattr(shared_env, "sim"):
                    shared_sim = shared_env.sim
                elif hasattr(shared_env, "unwrapped") and hasattr(
                    shared_env.unwrapped, "sim"
                ):
                    shared_sim = shared_env.unwrapped.sim
                elif hasattr(shared_env, "env") and hasattr(shared_env.env, "sim"):
                    shared_sim = shared_env.env.sim

                if shared_sim is None:
                    print("ERROR: Cannot access sim object from shared environment")
                    raise RuntimeError("Failed to create simulation environment")

                # Save to persistent state for reuse
                persistent_state["shared_env"] = shared_env
                persistent_state["shared_policy"] = shared_policy
                persistent_state["shared_sim"] = shared_sim
                print("Simulation environment saved to persistent state for reuse")
            else:
                print("\n" + "=" * 60)
                print("Reusing existing simulation instance from previous grasp cycle")
                print("=" * 60)

                # CRITICAL: Reset the environment to clean state for new grasp cycle
                # This resets robot to initial configuration while keeping the simulation alive
                print("Resetting simulation to initial state...")

            # First, reset the robot (arm and hand) to initial configuration
            observation, info = shared_env.reset()
            print("Robot reset to initial configuration")

            # Then, update object pose directly in simulation
            # (reset() doesn't update object pose, it uses the original config)
            if use_perception:
                print("Updating object pose from new perception data...")

            object_pos = policy_config["object"]["pos"]
            object_quat = policy_config["object"]["quat"]
            print(f"  Setting object pose: pos={object_pos}, quat={object_quat}")

            # Update object pose directly in MuJoCo simulation
            if hasattr(shared_sim, "data") and hasattr(shared_sim.data, "qpos"):
                # Object qpos is the first 7 elements: [x, y, z, qw, qx, qy, qz]
                shared_sim.data.qpos[0:3] = object_pos
                shared_sim.data.qpos[3:7] = object_quat
                # Zero out object velocities
                shared_sim.data.qvel[0:6] = 0.0
                # Forward kinematics to update positions
                shared_sim.forward()
                print("  Object pose updated in simulation")

                # Verify the update
                actual_pos = shared_sim.data.qpos[0:3].copy()
                actual_quat = shared_sim.data.qpos[3:7].copy()
                print(f"  Verification: actual pos={actual_pos}, quat={actual_quat}")
            else:
                print("  WARNING: Could not access simulation qpos for object update")

            # Disable hand hardware for planning phase (hardware was initialized but we don't want to send commands yet)
            if (
                hand_hardware_enabled
                and hasattr(shared_sim, "hardware_enabled")
                and shared_sim.hardware_enabled
            ):
                print("Disabling hand hardware syncing for planning phase")
                if hasattr(shared_sim, "disable_hand_hardware_syncing"):
                    shared_sim.disable_hand_hardware_syncing()
                else:
                    shared_sim.hardware_enabled = False

            # Set arm controller on shared simulation if needed (but keep it disabled initially)
            if controller is not None:
                print(
                    "Setting arm controller on shared simulation (initially disabled)"
                )
                shared_sim.set_arm_controller(controller, enable_hardware=False)

            # Track all grasp attempt results for statistics
            all_grasp_results = []

            try:
                for i, (X_WH, q_arm) in enumerate(zip(X_WH_candidates, X_WH_q_arms)):
                    print(f"\n{'=' * 60}")
                    print(f"Attempting grasp {i + 1}/{len(X_WH_candidates)}")
                    print(f"{'=' * 60}")
                    print(
                        "Finger config:",
                        shared_sim.data.qpos[shared_sim.finger_joint_q_indices],
                    )
                    # Extract position for logging
                    wrist_pos = X_WH[:3, 3]
                    print(
                        f"Wrist position: [{wrist_pos[0]:.4f}, {wrist_pos[1]:.4f}, {wrist_pos[2]:.4f}]"
                    )

                    # Use shared simulation (single-simulation mode)
                    # Skip reset on first iteration since environment was just created
                    # Pass pre-computed q_arm to avoid IK failures for already-validated poses
                    result = attempt_grasp_at_X_WH(
                        X_WH,
                        grasp_without_finger,
                        policy_config,
                        cbf_tolerance=cbf_tolerance,
                        render_mode=render_mode,
                        reuse_env=shared_env,
                        reuse_policy=shared_policy,
                        reuse_sim=shared_sim,
                        skip_reset=(i == 0),
                        precomputed_q_arm=q_arm,
                    )

                    if result["success"]:
                        print(
                            f"Result: Success=True, Quality={result['quality']:.3f}, Steps={result['steps']}"
                        )
                    else:
                        failure_info = result.get("failure_reason", "Unknown")
                        print(
                            f"Result: Success=False, Quality={result['quality']:.3f}, Steps={result['steps']}, Reason: {failure_info}"
                        )

                    # Track result for statistics
                    all_grasp_results.append(result)

                    # Only count grasps with quality > 0 as valid best grasps
                    if result["quality"] > 0 and result["quality"] > best_quality:
                        best_quality = result["quality"]
                        best_result = result
                        print(f"New best grasp found! Quality: {best_quality:.3f}")
            finally:
                # Don't clean up yet - we'll reuse the environment for STAGE 2 execution
                pass

            # Print grasp attempt statistics
            if all_grasp_results:
                print(f"\n{'=' * 60}")
                print("GRASP ATTEMPT STATISTICS")
                print(f"{'=' * 60}")

                total_attempts = len(all_grasp_results)
                successful = sum(
                    1 for r in all_grasp_results if r.get("success", False)
                )
                failed = total_attempts - successful
                success_rate = (
                    (successful / total_attempts * 100) if total_attempts > 0 else 0
                )

                print(f"Total attempts: {total_attempts}")
                print(f"Successful: {successful}")
                print(f"Failed: {failed}")
                print(f"Success rate: {success_rate:.1f}%")

                # Breakdown by failure reason
                if failed > 0:
                    print("\nFailure breakdown:")
                    failure_reasons = {}
                    for r in all_grasp_results:
                        if not r.get("success", False):
                            reason = r.get("failure_reason", "Unknown")
                            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                    for reason, count in sorted(
                        failure_reasons.items(), key=lambda x: -x[1]
                    ):
                        print(f"  {reason}: {count}")

                print(f"{'=' * 60}\n")

    # Execute hardware if we have a successful simulation result OR if we're in skip_sim_mode
    hardware_success = False
    hardware_attempt_results = []

    if (best_result and best_result["success"]) or skip_sim_mode:
        # Determine how many wrist poses to try
        if skip_sim_mode:
            print(f"\n{'=' * 60}")
            print("DIRECT HARDWARE EXECUTION MODE - MULTIPLE WRIST POSES")
            print(f"{'=' * 60}")
            print(
                "Will generate 1 wrist pose with fresh perception (total attempts controlled by outer loop)"
            )
            # In skip_sim mode with streaming perception, we only generate 1 pose per grasp attempt
            # The outer continuous loop will call this function multiple times with fresh perception
            # Use range(1) to iterate once
            wrist_poses_to_try = range(1)

            # Create/reuse shared simulation environment for skip_sim_mode
            # This prevents relaunching simulation for each wrist pose
            if persistent_state.get("shared_env", None) is None:
                print(
                    "\nCreating shared simulation environment for hardware execution..."
                )
                initial_config = copy.deepcopy(policy_config)
                initial_config["hardware"]["enabled"] = hand_hardware_enabled
                initial_config["hardware"]["zmq_address"] = zmq_address
                initial_config["hardware"]["sync_simulation_with_hardware"] = (
                    False  # Will enable later
                )

                result = grasp_policy.create_finger_lift_and_drop_policy_and_env(
                    config=initial_config, render_mode=None if headless else "human"
                )
                shared_policy, shared_env = result

                # Access sim object
                shared_sim = None
                if hasattr(shared_env, "sim"):
                    shared_sim = shared_env.sim
                elif hasattr(shared_env, "unwrapped") and hasattr(
                    shared_env.unwrapped, "sim"
                ):
                    shared_sim = shared_env.unwrapped.sim
                elif hasattr(shared_env, "env") and hasattr(shared_env.env, "sim"):
                    shared_sim = shared_env.env.sim

                if shared_sim is None:
                    print("ERROR: Cannot access sim object from shared environment")
                    raise RuntimeError("Failed to create simulation environment")

                # Set arm controller on shared simulation if needed (but keep it disabled initially)
                # This is critical for arm hardware tracking during PBDS execution
                if controller is not None:
                    print(
                        "Setting arm controller on shared simulation (initially disabled)"
                    )
                    shared_sim.set_arm_controller(controller, enable_hardware=False)

                # Save to persistent state for reuse
                persistent_state["shared_env"] = shared_env
                persistent_state["shared_policy"] = shared_policy
                persistent_state["shared_sim"] = shared_sim
                print("Shared simulation environment created for hardware execution")
            else:
                print("\nReusing existing shared simulation environment")
                shared_env = persistent_state["shared_env"]
                shared_policy = persistent_state["shared_policy"]
                shared_sim = persistent_state["shared_sim"]

                # CRITICAL: Update object pose in simulation BEFORE generating wrist poses
                # The simulation was created with the old object pose, but we have new
                # perception data. We must update the simulation's object pose so that
                # collision checking during wrist pose generation uses the correct pose.
                print("Updating object pose in simulation from perception data...")
                print(
                    f"  Model nq={shared_sim.model.nq}, qpos shape={shared_sim.data.qpos.shape}"
                )
                print(f"  Object body ID: {shared_sim.object_body_id}")
                print(f"  BEFORE: qpos[0:7]={shared_sim.data.qpos[0:7]}")
                print(
                    f"  BEFORE: body('object').xpos={shared_sim.data.body('object').xpos}"
                )
                shared_sim.data.qpos[0:3] = object_pose[:3]
                shared_sim.data.qpos[3:7] = object_pose[3:7]
                shared_sim.data.qvel[0:6] = 0.0
                shared_sim.forward()
                print(f"  AFTER:  qpos[0:7]={shared_sim.data.qpos[0:7]}")
                print(
                    f"  AFTER:  body('object').xpos={shared_sim.data.body('object').xpos}"
                )
                print(
                    f"  Target from perception: pos={object_pose[:3]}, quat={object_pose[3:7]}"
                )
        else:
            # Normal mode - single best result from simulation
            print(f"Best grasp found with quality {best_quality:.3f}")
            wrist_poses_to_try = [best_result["X_WH"]]

        # Loop through wrist poses (single iteration for normal mode, multiple for skip_sim_mode)
        for wrist_idx_or_pose in wrist_poses_to_try:
            if skip_sim_mode:
                wrist_idx = wrist_idx_or_pose  # It's just an index in skip_sim mode
                print(f"\n{'=' * 80}")
                print(f"HARDWARE ATTEMPT {wrist_idx + 1}/{len(wrist_poses_to_try)}")
                print(f"{'=' * 80}")

                # Get fresh object pose from streaming perception
                if streaming_manager is not None:
                    latest_pose = streaming_manager.get_latest_pose()
                    if latest_pose is not None:
                        object_pose = np.concatenate(
                            [latest_pose.position, latest_pose.quaternion]
                        )
                        print("Using fresh perception update:")
                        print(f"  Position: {latest_pose.position}")
                        print(f"  Quaternion: {latest_pose.quaternion}")
                    else:
                        print(
                            "Warning: No fresh perception data, using previous object pose"
                        )

                # Generate the i'th wrist pose sample for current object pose
                sample_index = current_wrist_index + wrist_idx
                print(
                    f"Generating wrist pose sample {sample_index} for current object pose"
                )
                # Use shared_sim if available for FK-based collision checking
                sim_for_poses = shared_sim if "shared_sim" in locals() else None
                X_WH_list, X_WH_name_list, X_WH_q_arm_list = (
                    generate_X_WH_candidates_grasp_modality(
                        object_pose=object_pose,
                        mesh_path=object_mesh_path,
                        hand_config=policy_config["hand"],
                        hand_side=hand,
                        start_index=sample_index,
                        sim=sim_for_poses,
                        ik_func=compute_ik_for_wrist_pose,
                    )
                )
                if len(X_WH_list) == 0:
                    print(f"Failed to generate wrist pose {sample_index}, skipping")
                    continue

                # Use the best pose directly
                pose_name = X_WH_name_list[0] if len(X_WH_name_list) > 0 else "pose_0"
                q_arm_for_pose = (
                    X_WH_q_arm_list[0] if len(X_WH_q_arm_list) > 0 else None
                )
                X_WH = X_WH_list[0]
                print(f"Available poses: {len(X_WH_list)}")
                print(
                    f"Wrist pose position: [{X_WH[0, 3]:.3f}, {X_WH[1, 3]:.3f}, {X_WH[2, 3]:.3f}]"
                )
                print(f"Pose type: {pose_name}")

                # Reset the simulation environment for a clean state
                if "shared_env" in locals() and shared_env is not None:
                    print("Resetting simulation to initial state for new wrist pose...")
                    observation, info = shared_env.reset()
                    print("Simulation reset complete")

                    # Update object pose in simulation from latest perception data
                    # This is CRITICAL - reset() restores the object to its initial position,
                    # but we need it at the new perception-detected position
                    if "shared_sim" in locals() and shared_sim is not None:
                        # Use latest streaming pose if available, otherwise use object_pose
                        if streaming_manager is not None:
                            latest_pose = streaming_manager.get_latest_pose()
                            if latest_pose is not None:
                                obj_pos = latest_pose.position
                                obj_quat = latest_pose.quaternion
                            else:
                                # Fallback to object_pose computed earlier
                                obj_pos = object_pose[:3]
                                obj_quat = object_pose[3:7]
                        else:
                            obj_pos = object_pose[:3]
                            obj_quat = object_pose[3:7]

                        # Update object pose in simulation qpos
                        shared_sim.data.qpos[0:3] = obj_pos
                        shared_sim.data.qpos[3:7] = obj_quat
                        shared_sim.data.qvel[0:6] = 0.0
                        shared_sim.forward()
                        print(f"  Object pose updated: pos={obj_pos}, quat={obj_quat}")

                    # Update simulation configuration with new wrist pose
                    if "shared_sim" in locals() and shared_sim is not None:
                        shared_sim.config["hand"]["pos"] = X_WH[:3, 3].tolist()
                        from scipy.spatial.transform import Rotation

                        quat = Rotation.from_matrix(
                            X_WH[:3, :3]
                        ).as_quat()  # xyzw format
                        shared_sim.config["hand"]["quat"] = quat.tolist()

                # Create a mock best_result for this wrist pose
                best_result = {
                    "success": True,  # Assume success to trigger hardware execution
                    "X_WH": X_WH,
                    "quality": 0.0,
                    "steps": 0,
                }
                best_quality = 0.0

            # ===================================================================
            # CRITICAL: RESET ARM TO HOME POSITION FIRST
            # ===================================================================
            # Move to home before attempting any grasp motions
            if (arm_hardware_enabled or arm_mock_enabled) and controller is not None:
                print("\n" + "=" * 80)
                print("MOVING ARM TO HOME POSITION BEFORE GRASP ATTEMPT")
                print("=" * 80)
                try:
                    if controller.reset():
                        print("SUCCESS: Arm reached home position")
                    else:
                        print("ERROR: Failed to move arm to home position")
                        print("Cannot proceed with grasp attempt")
                        continue
                except Exception as e:
                    print(f"ERROR: Exception while resetting arm: {e}")
                    print("Cannot proceed with grasp attempt")
                    continue

            # ===================================================================
            # OPEN HAND TO PALM POSE (while arm is at home, before approach)
            # ===================================================================
            hand_open_ok = not hand_hardware_enabled  # True if no hand hw
            if hand_hardware_enabled:
                print("\n" + "=" * 60)
                print("OPENING HAND TO PALM POSE (arm at home)")
                print("=" * 60)
                try:
                    open_hand_qpos = np.array(policy_config["hand"]["open_hand_qpos"])

                    # Resolve sim object for sending hand commands
                    sim_for_hand = None
                    if "shared_sim" in locals() and shared_sim is not None:
                        sim_for_hand = shared_sim
                    else:
                        # Fallback: create temporary environment
                        print(
                            "WARNING: No shared simulation found, creating temporary environment"
                        )
                        temp_config = copy.deepcopy(policy_config)
                        temp_config["hardware"]["enabled"] = True
                        temp_config["hardware"]["zmq_address"] = zmq_address

                        temp_result = (
                            grasp_policy.create_finger_lift_and_drop_policy_and_env(
                                config=temp_config, render_mode=None
                            )
                        )
                        temp_policy, temp_env = temp_result

                        if hasattr(temp_env, "sim"):
                            sim_for_hand = temp_env.sim
                        elif hasattr(temp_env, "unwrapped"):
                            sim_for_hand = temp_env.unwrapped.sim
                        elif hasattr(temp_env, "env"):
                            sim_for_hand = temp_env.env.sim

                    if sim_for_hand is None:
                        print("ERROR: Cannot get sim object for hand control")
                    else:
                        # Force-enable hardware syncing (disabled during planning)
                        # Also restore hardware_connected if client exists
                        # (it gets set to False on any prior exception)
                        if (
                            hasattr(sim_for_hand, "hardware_client")
                            and sim_for_hand.hardware_client is not None
                        ):
                            sim_for_hand.hardware_connected = True
                            sim_for_hand.hardware_enabled = True
                        if hasattr(sim_for_hand, "enable_hand_hardware_syncing"):
                            enabled = sim_for_hand.enable_hand_hardware_syncing()
                            if not enabled:
                                print(
                                    "ERROR: enable_hand_hardware_syncing() returned False"
                                )

                        # Verify hardware state before sending
                        hw_en = getattr(sim_for_hand, "hardware_enabled", None)
                        hw_co = getattr(sim_for_hand, "hardware_connected", None)
                        print(f"Hardware state: enabled={hw_en}, connected={hw_co}")

                        if not hw_en or not hw_co:
                            print("ERROR: Hand hardware not ready, cannot open hand")
                        else:
                            # Two-phase hand opening:
                            #  Phase A: FINGERTIP_IMPEDANCE to handle the large
                            #           displacement (bypasses anti-windup).
                            #  Phase B: JOINT_PD to fine-tune to exact joint
                            #           angles (remaining error within anti-windup).
                            tol = 0.1  # radians
                            cmd_interval = 0.1
                            hand_converged = False

                            # Phase A: FINGERTIP_IMPEDANCE (coarse move)
                            impedance_time = 4.0
                            for _ in range(int(impedance_time / cmd_interval)):
                                result = sim_for_hand.send_joint_positions_to_hardware(
                                    open_hand_qpos,
                                    fingers_in_contact=np.zeros(4),
                                    use_positioning_mode=False,
                                )
                                if not result:
                                    print(
                                        "ERROR: send_joint_positions_to_hardware returned False"
                                    )
                                    break
                                measured = getattr(
                                    sim_for_hand,
                                    "latest_hardware_measured_positions",
                                    None,
                                )
                                if measured is not None and np.allclose(
                                    measured, open_hand_qpos, atol=tol
                                ):
                                    hand_converged = True
                                    break
                                time.sleep(cmd_interval)

                            # Phase B: JOINT_PD to fine-tune (small residual error)
                            if not hand_converged:
                                pd_time = 3.0
                                for _ in range(int(pd_time / cmd_interval)):
                                    result = (
                                        sim_for_hand.send_joint_positions_to_hardware(
                                            open_hand_qpos,
                                            fingers_in_contact=np.zeros(4),
                                            use_positioning_mode=True,
                                        )
                                    )
                                    if not result:
                                        break
                                    measured = getattr(
                                        sim_for_hand,
                                        "latest_hardware_measured_positions",
                                        None,
                                    )
                                    if measured is not None and np.allclose(
                                        measured, open_hand_qpos, atol=tol
                                    ):
                                        hand_converged = True
                                        break
                                    time.sleep(cmd_interval)

                            # Probe: report actual hardware state
                            measured = getattr(
                                sim_for_hand,
                                "latest_hardware_measured_positions",
                                None,
                            )
                            if measured is not None:
                                error = np.abs(
                                    np.array(measured) - np.array(open_hand_qpos)
                                )
                                print(
                                    f"[HAND PROBE] Converged: {'YES' if hand_converged else 'NO (timed out)'}"
                                )
                                print(
                                    f"[HAND PROBE] Max joint error: {np.max(error):.4f} rad"
                                )
                                print(
                                    f"[HAND PROBE] Measured: {np.round(measured, 4).tolist()}"
                                )
                                print(
                                    f"[HAND PROBE] Target:   {np.round(open_hand_qpos, 4).tolist()}"
                                )
                            else:
                                print(
                                    "[HAND PROBE] No measured positions from hardware"
                                )

                            hand_open_ok = hand_converged

                    # Clean up temp environment if it was created
                    if "temp_env" in locals():
                        temp_env.close()
                        del temp_env, temp_policy
                        import gc

                        gc.collect()

                except Exception as e:
                    print(f"WARNING: Failed to open hand: {e}")
                    import traceback

                    traceback.print_exc()

            # Fail-safe: do not approach the object with a closed hand
            if not hand_open_ok:
                print(
                    "ERROR: Hand failed to open - skipping this grasp to avoid collision"
                )
                continue

            # ===================================================================
            # STAGE 1: POSITION FRANKA ARM TO GRASP WRIST POSE
            # ===================================================================
            arm_positioned = False
            if (arm_hardware_enabled or arm_mock_enabled) and controller is not None:
                print(f"\n{'=' * 60}")
                print("STAGE 1: POSITIONING FRANKA ARM TO GRASP WRIST POSE")
                print(f"{'=' * 60}")

                # Move arm to approach position (15cm above grasp)
                X_WH_approach = best_result["X_WH"].copy()
                X_WH_approach[2, 3] += 0.15

                # Debug: Print the target wrist pose for arm movement
                print(
                    f"Target wrist pose from best_result: pos=[{best_result['X_WH'][0, 3]:.3f}, {best_result['X_WH'][1, 3]:.3f}, {best_result['X_WH'][2, 3]:.3f}]"
                )
                print(
                    f"Moving to approach position (15cm above grasp): pos=[{X_WH_approach[0, 3]:.3f}, {X_WH_approach[1, 3]:.3f}, {X_WH_approach[2, 3]:.3f}]"
                )
                success_approach, _ = controller.move_to_X_WH(
                    X_WH_approach,
                    num_steps=80,
                    position_tolerance=0.1,
                    required_settling_steps=2,
                )

                if success_approach:
                    print("Successfully reached approach position")
                    print("Now descending to grasp position...")

                    success, achieved_X_WH = controller.move_to_X_WH(
                        best_result["X_WH"], num_steps=80
                    )

                    if success:
                        print("Franka arm positioned at grasp wrist pose")
                        arm_positioned = True
                    else:
                        print("ERROR: Failed to position arm at grasp pose")
                else:
                    print("WARNING: Failed approach, attempting direct move...")
                    success, achieved_X_WH = controller.move_to_X_WH(
                        best_result["X_WH"], num_steps=60
                    )
                    if success:
                        print("Franka arm positioned at grasp wrist pose (direct)")
                        arm_positioned = True
                    else:
                        print("ERROR: Failed to position arm at grasp pose")

            # ===================================================================
            # STAGE 2: EXECUTE GRASP WITH PBDS (SIMULATION + HARDWARE MIRROR)
            # ===================================================================
            print(f"\n{'=' * 60}")
            print("STAGE 2: EXECUTING GRASP WITH PBDS CONTROL")
            print(f"{'=' * 60}")

            # Synchronize arm joint configuration between hardware and simulation
            # CRITICAL: Even if hardware arm is already at the target wrist pose (from Stage 1),
            # it may have different joint angles than what the simulation's IK will compute.
            # We need both to have the EXACT same joint configuration before PBDS control begins.
            if (arm_hardware_enabled or arm_mock_enabled) and controller is not None:
                if "shared_sim" in locals() and shared_sim is not None:
                    print(
                        "  - Arm: Synchronizing joint configuration with simulation IK solution"
                    )

                    try:
                        # Use the saved IK solution from trial for exact reproducibility
                        # This ensures Stage 2 uses the exact same arm configuration as the successful trial
                        q_arm_sim_ik = best_result.get("initial_q_arm")
                        if q_arm_sim_ik is None:
                            # Fallback to computing IK if not saved (for backwards compatibility)
                            print("  - No saved IK solution, computing IK...")
                            q_arm_sim_ik = compute_ik_for_wrist_pose(
                                best_result["X_WH"], shared_sim
                            )

                        if q_arm_sim_ik is None:
                            print(
                                "WARNING: Failed to compute simulation IK, skipping joint sync"
                            )
                        else:
                            # Get current hardware joint configuration
                            q_current = controller.robot_interface.last_q
                            if q_current is not None:
                                initial_diff = np.linalg.norm(
                                    np.array(q_current) - np.array(q_arm_sim_ik)
                                )
                                print(
                                    f"[SYNC] Initial joint configuration difference: {initial_diff:.4f} rad"
                                )

                            print("[SYNC] IK difference:")
                            print(
                                f"  q_current-q_arm_sim_ik: {q_current - q_arm_sim_ik}"
                            )

                            # Move hardware arm to match the simulation's IK solution
                            # This ensures both have the same joint angles, not just the same wrist pose
                            num_sync_steps = 100
                            joint_tolerance = 0.01  # radians - same tolerance used in controller.reset()

                            for step in range(num_sync_steps):
                                if not controller.send_joint_positions(
                                    q_arm_sim_ik, use_impedance=False
                                ):
                                    print(
                                        f"WARNING: Failed to send joint positions at step {step}"
                                    )
                                    break

                                # Check convergence to the exact joint configuration
                                q_current = controller.robot_interface.last_q
                                if q_current is not None:
                                    joint_error = np.linalg.norm(
                                        np.array(q_current) - np.array(q_arm_sim_ik)
                                    )
                                    if joint_error < joint_tolerance:
                                        print(
                                            f"[SYNC] Joint configuration synchronized in {step + 1} steps (error: {joint_error:.4f} rad)"
                                        )
                                        break

                                time.sleep(1.0 / controller.control_freq)

                            # Final verification
                            q_current = controller.robot_interface.last_q
                            if q_current is not None:
                                final_diff = np.linalg.norm(
                                    np.array(q_current) - np.array(q_arm_sim_ik)
                                )
                                print(
                                    f"[SYNC] Final joint configuration difference: {final_diff:.4f} rad"
                                )
                                if final_diff < joint_tolerance:
                                    print(
                                        "[SYNC] SUCCESS: Hardware and simulation will have identical joint configurations"
                                    )
                                else:
                                    print(
                                        "[SYNC] WARNING: Joint configurations may differ slightly"
                                    )

                    except Exception as e:
                        print(
                            f"Warning: Failed to synchronize joint configuration: {e}"
                        )

            # Prepare final policy config
            # CRITICAL: Set the default finger_qpos to open_hand_qpos
            # This ensures env.reset() initializes the hand to open position
            # preventing movement when IK sets it to open again
            final_policy_config = copy.deepcopy(policy_config)
            final_policy_config["hand"]["finger_qpos"] = final_policy_config["hand"][
                "open_hand_qpos"
            ]

            if hand_hardware_enabled:
                final_policy_config["hardware"]["enabled"] = True
                final_policy_config["hardware"]["sync_simulation_with_hardware"] = True
            else:
                final_policy_config["hardware"]["enabled"] = False
                final_policy_config["hardware"]["sync_simulation_with_hardware"] = False

            # Prepare hardware mode configuration
            # Enable arm mirroring if either hardware or mock mode is enabled
            # For mock/hardware mode, enable streaming even if Stage 1 positioning failed
            # (simulation will start from IK solution anyway)
            hardware_mode_config = {
                "arm_hardware_enabled": (arm_hardware_enabled or arm_mock_enabled),
                "hand_hardware_enabled": hand_hardware_enabled,
            }

            final_render_mode = None if headless else "human"

            # Execute grasp with hardware mirroring
            # Reuse shared environment from planning if available (sequential mode or skip_sim_mode)
            if "shared_env" in locals() and shared_env is not None:
                print("Reusing shared simulation for final execution")

                # Enable hand hardware on the shared sim if needed
                # The shared environment was created with hardware disabled for planning
                # Now we need to enable it for the final execution
                if (
                    hand_hardware_enabled
                    and hasattr(shared_sim, "hardware_connected")
                    and shared_sim.hardware_connected
                ):
                    print(
                        "Enabling hand hardware on shared simulation for final execution"
                    )
                    if hasattr(shared_sim, "enable_hand_hardware_syncing"):
                        shared_sim.enable_hand_hardware_syncing()
                    else:
                        shared_sim.hardware_enabled = True

                # Choose grasp function based on streaming perception
                # Use the saved initial_q_arm from trial for exact reproducibility
                precomputed_q_arm = best_result.get("initial_q_arm")
                if streaming_manager is not None:
                    final_result = attempt_grasp_at_X_WH_with_streaming(
                        best_result["X_WH"],
                        grasp_without_finger,
                        final_policy_config,
                        cbf_tolerance=cbf_tolerance,
                        render_mode=final_render_mode,
                        franka_controller=controller,
                        hardware_mode_config=hardware_mode_config,
                        reuse_env=shared_env,
                        reuse_policy=shared_policy,
                        reuse_sim=shared_sim,
                        skip_reset=False,  # Reset to ensure clean state
                        disable_hardware_for_planning=False,  # This is final execution, keep hardware enabled
                        streaming_manager=streaming_manager,
                        precomputed_q_arm=precomputed_q_arm,
                    )
                else:
                    final_result = attempt_grasp_at_X_WH(
                        best_result["X_WH"],
                        grasp_without_finger,
                        final_policy_config,
                        cbf_tolerance=cbf_tolerance,
                        render_mode=final_render_mode,
                        franka_controller=controller,
                        hardware_mode_config=hardware_mode_config,
                        reuse_env=shared_env,
                        reuse_policy=shared_policy,
                        reuse_sim=shared_sim,
                        skip_reset=False,  # Reset to ensure clean state
                        disable_hardware_for_planning=False,  # This is final execution, keep hardware enabled
                        precomputed_q_arm=precomputed_q_arm,
                    )
            else:
                # Create new environment (parallel mode)
                # Use the saved initial_q_arm from trial for exact reproducibility
                precomputed_q_arm = best_result.get("initial_q_arm")
                if streaming_manager is not None:
                    final_result = attempt_grasp_at_X_WH_with_streaming(
                        best_result["X_WH"],
                        grasp_without_finger,
                        final_policy_config,
                        cbf_tolerance=cbf_tolerance,
                        render_mode=final_render_mode,
                        franka_controller=controller,
                        hardware_mode_config=hardware_mode_config,
                        streaming_manager=streaming_manager,
                        precomputed_q_arm=precomputed_q_arm,
                    )
                else:
                    final_result = attempt_grasp_at_X_WH(
                        best_result["X_WH"],
                        grasp_without_finger,
                        final_policy_config,
                        cbf_tolerance=cbf_tolerance,
                        render_mode=final_render_mode,
                        franka_controller=controller,
                        hardware_mode_config=hardware_mode_config,
                        precomputed_q_arm=precomputed_q_arm,
                    )

            print(f"\n{'=' * 60}")
            print("GRASP EXECUTION COMPLETED")
            print(f"{'=' * 60}")
            print(f"Success: {final_result['success']}")
            print(f"Quality: {final_result['quality']:.3f}")
            print(f"Steps: {final_result['steps']}")
            if streaming_manager and "perception_updates" in final_result:
                print(f"Perception updates: {final_result['perception_updates']}")
            print(f"{'=' * 60}")

            # Note: Do NOT stop streaming perception here - it needs to continue for subsequent wrist poses
            # Streaming will be stopped after all wrist pose attempts are complete

            # ===================================================================
            # STAGE 3: LIFT OBJECT AFTER SUCCESSFUL GRASP
            # ===================================================================
            if (
                final_result["success"]
                and (arm_hardware_enabled or arm_mock_enabled)
                and controller is not None
            ):
                print(f"\n{'=' * 60}")
                print("STAGE 3: LIFTING OBJECT AFTER GRASP")
                print(f"{'=' * 60}")

                # Hand hardware maintains squeeze automatically - no additional commands needed
                if (
                    hand_hardware_enabled
                    and final_result.get("grasp_q_hand") is not None
                ):
                    print(
                        "[LIFT] Hand hardware is maintaining grasp squeeze automatically"
                    )

                try:
                    # Get current end-effector pose
                    X_WE_current = controller.get_current_X_WE()

                    # Convert to hand pose
                    from safepbds.utils.franka_config_loader import load_default_config

                    franka_config = load_default_config()
                    X_EH = franka_config.get_X_EH()
                    X_WH_current = X_WE_current @ X_EH

                    # Lift 20cm
                    lift_height = 0.2
                    X_WH_lift = X_WH_current.copy()
                    X_WH_lift[2, 3] += lift_height

                    print(
                        f"[LIFT] Lifting object by {lift_height}m to height {X_WH_lift[2, 3]:.3f}m..."
                    )

                    # Execute lift using Cartesian control (OSC_POSE) to avoid
                    # IK joint limit violations that occur near workspace boundaries
                    success_lift, achieved_X_WH_lift = (
                        controller.move_to_X_WH_cartesian(
                            X_WH_lift, num_steps=NUM_EE_MOVE_STEPS
                        )
                    )

                    if success_lift:
                        print(
                            f"[LIFT] Successfully lifted object to {achieved_X_WH_lift[2, 3]:.3f}m"
                        )
                    else:
                        print("[LIFT] WARNING: Failed to reach target lift height")

                except Exception as e:
                    print(f"[LIFT] ERROR during lift: {e}")
                    import traceback

                    traceback.print_exc()

            # Clean up shared environment if it was used (only in single grasp mode)
            if single_grasp and "shared_env" in locals() and shared_env is not None:
                print("\nCleaning up shared simulation environment")
                shared_env.close()
                del shared_env
                del shared_policy
                del shared_sim
                # Clear persistent state in single grasp mode
                persistent_state["shared_env"] = None
                persistent_state["shared_policy"] = None
                persistent_state["shared_sim"] = None
                persistent_state["controller"] = None
                import gc

                gc.collect()
            elif not single_grasp:
                print(
                    "\nContinuous mode: Keeping simulation environment alive for next grasp"
                )

            # Check if we should continue with next wrist pose in skip_sim_mode
            if skip_sim_mode:
                hardware_attempt_results.append(
                    {
                        "wrist_idx": wrist_idx,
                        "X_WH": X_WH,
                        "success": final_result["success"],
                        "quality": final_result.get("quality", 0.0),
                        "steps": final_result.get("steps", 0),
                    }
                )

                if final_result["success"]:
                    print(
                        f"\nHARDWARE GRASP SUCCESSFUL with wrist pose {wrist_idx + 1}"
                    )
                    hardware_success = True
                    break  # Exit the wrist pose loop
                else:
                    print(f"\nHardware attempt {wrist_idx + 1} failed")
                    if wrist_idx < len(wrist_poses_to_try) - 1:
                        print("Trying next wrist pose...")
                        # Reset arm to home position before next attempt
                        if controller is not None:
                            print("Resetting Franka to home position...")
                            controller.reset()
                            time.sleep(1.0)  # Wait for reset to complete
                        # Continue to next iteration of the for loop
                        continue

        # End of wrist pose loop

        # Stop streaming perception after all wrist pose attempts are complete
        if streaming_manager is not None:
            print("\nStopping streaming perception after all wrist pose attempts...")
            streaming_manager.stop()
            streaming_manager = None

        if skip_sim_mode and not hardware_success:
            print(f"\n{'=' * 60}")
            print("DIRECT HARDWARE EXECUTION RESULTS")
            print(f"{'=' * 60}")
            print(f"Total wrist poses attempted: {len(hardware_attempt_results)}")
            print("FINAL RESULT: FAILED - All wrist poses failed on hardware")
            final_result = {"success": False, "quality": 0.0, "steps": 0}

        # Update wrist pose index for next grasp attempt
        if final_result["success"]:
            # Reset to 0 on success - start fresh for next grasp cycle
            persistent_state["wrist_pose_index"] = 0
            print("Grasp succeeded - resetting wrist pose index to 0 for next cycle")
        else:
            # Increment by 1 on failure
            # In hardware mode (skip_sim), we only tried 1 pose with latest perception
            # In simulation mode, we tried multiple poses but conceptually moved to "next sample set"
            persistent_state["wrist_pose_index"] = current_wrist_index + 1
            print(
                f"Grasp failed - incrementing wrist pose index from {current_wrist_index} to {persistent_state['wrist_pose_index']}"
            )

        return final_result, persistent_state
    else:
        print("No successful grasp found")

        # Stop streaming perception if it was running
        if streaming_manager is not None:
            print("Stopping streaming perception...")
            streaming_manager.stop()
            streaming_manager = None

        # Clean up shared environment if it exists (only in single grasp mode)
        if single_grasp and "shared_env" in locals() and shared_env is not None:
            print("\nCleaning up shared simulation environment")
            shared_env.close()
            del shared_env
            del shared_policy
            del shared_sim
            # Clear persistent state in single grasp mode
            persistent_state["shared_env"] = None
            persistent_state["shared_policy"] = None
            persistent_state["shared_sim"] = None
            persistent_state["controller"] = None
            import gc

            gc.collect()
        elif not single_grasp and "shared_env" in locals() and shared_env is not None:
            print(
                "\nContinuous mode: Keeping simulation environment alive for next grasp"
            )

        # Update wrist pose index for next grasp attempt (failure case)
        # Increment by 1 on failure
        if "X_WH_candidates" in locals() and len(X_WH_candidates) > 0:
            persistent_state["wrist_pose_index"] = current_wrist_index + 1
            print(
                f"No successful grasp - incrementing wrist pose index from {current_wrist_index} to {persistent_state['wrist_pose_index']}"
            )

        return {
            "success": False,
            "quality": 0.0,
            "final_qpos": np.zeros(23),
            "steps": 0,
            "X_WH": None,
        }, persistent_state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Franka-Allegro grasp planning and execution with 23 DOF PBDS"
    )
    parser.add_argument(
        "--object",
        type=str,
        default="002_master_chef_can",
        help="Object name",
    )
    parser.add_argument(
        "--hand",
        type=str,
        default="right",
        choices=["left", "right"],
        help="Hand to use",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without visualization",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--use-perception",
        action="store_true",
        help="Use perception for object pose",
    )
    parser.add_argument(
        "--grasp-without-finger",
        type=str,
        default=None,
        choices=["INDEX", "MIDDLE", "RING", "THUMB", None],
        help="Exclude this finger from grasp",
    )
    parser.add_argument(
        "--num-parallel-workers",
        type=int,
        default=4,
        help="Number of parallel workers for grasp attempts",
    )
    parser.add_argument(
        "--force-sequential",
        action="store_true",
        help="Force sequential execution to visualize each grasp attempt",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        default=False,
        help="Enable hardware mode for both Franka arm and Allegro hand.",
    )
    parser.add_argument(
        "--hardware-arm",
        action="store_true",
        default=False,
        help="Enable hardware mode for Franka arm only.",
    )
    parser.add_argument(
        "--hardware-hand",
        action="store_true",
        default=False,
        help="Enable hardware mode for Allegro hand only.",
    )
    parser.add_argument(
        "--mock-arm",
        action="store_true",
        default=False,
        help="Enable mock Franka arm (Deoxys mock mode) for testing hardware pipeline without real robot.",
    )
    parser.add_argument(
        "--zmq-address",
        type=str,
        default="tcp://localhost:5556",
        help="ZMQ server address for Allegro hand hardware communication.",
    )
    parser.add_argument(
        "--single-grasp",
        action="store_true",
        default=False,
        help="Enable single grasp mode - exit after one grasp attempt. Default is continuous grasping.",
    )
    parser.add_argument(
        "--streaming-perception",
        action="store_true",
        default=False,
        help="Enable continuous object pose streaming during grasp execution (requires --use-perception).",
    )
    parser.add_argument(
        "--perception-update-rate",
        type=float,
        default=10.0,
        help="Rate (Hz) at which to fetch perception updates when streaming (default: 10 Hz).",
    )
    parser.add_argument(
        "--perception-smoothing",
        action="store_true",
        default=False,
        help="Apply exponential smoothing to reduce perception jitter.",
    )
    parser.add_argument(
        "--skip-sim-grasp-planning",
        action="store_true",
        default=False,
        help="Skip initial simulation testing and execute directly on hardware using the sampled wrist poses.",
    )
    parser.add_argument(
        "--visualize-wrist-poses",
        action="store_true",
        default=False,
        help="Enable interactive visualization mode to cycle through all 5 wrist poses with IK. "
        "Use SPACE to cycle, 1-5 to jump to specific poses, Q to exit.",
    )

    args = parser.parse_args()

    # Convert finger string to FINGERS enum
    if args.grasp_without_finger:
        grasp_without_finger = FINGERS[args.grasp_without_finger]
    else:
        grasp_without_finger = None

    # Continuous grasping loop
    grasp_count = 0

    # Persistent state for continuous mode - these will be reused across grasp cycles
    persistent_state = {
        "shared_env": None,
        "shared_policy": None,
        "shared_sim": None,
        "controller": None,
        "wrist_pose_index": 0,
    }

    try:
        while True:
            grasp_count += 1
            print(f"\n{'=' * 60}")
            print(f"GRASP ATTEMPT #{grasp_count}")
            print(f"{'=' * 60}")

            # Run grasp planning and execution
            # Pass persistent state to enable simulation reuse across grasp cycles
            result, persistent_state = run_grasp_planning_and_execution_franka(
                object_name=args.object,
                hand=args.hand,
                headless=args.headless,
                seed=args.seed,
                use_perception=args.use_perception,
                grasp_without_finger=grasp_without_finger,
                num_parallel_workers=args.num_parallel_workers,
                force_sequential=args.force_sequential,
                hardware=args.hardware,
                hardware_arm=args.hardware_arm,
                hardware_hand=args.hardware_hand,
                mock_arm=args.mock_arm,
                zmq_address=args.zmq_address,
                single_grasp=args.single_grasp,
                persistent_state=persistent_state,
                streaming_perception=args.streaming_perception,
                perception_update_rate=args.perception_update_rate,
                perception_smoothing=args.perception_smoothing,
                skip_sim_grasp_planning=args.skip_sim_grasp_planning,
                visualize_wrist_poses=args.visualize_wrist_poses,
            )

            # Print final result
            print(f"\n{'=' * 60}")
            print(f"GRASP ATTEMPT #{grasp_count} RESULT")
            print(f"{'=' * 60}")
            print(f"Success: {result['success']}")
            print(f"Quality: {result['quality']:.3f}")
            print(f"Steps: {result['steps']}")
            print(
                f"Current wrist pose index: {persistent_state.get('wrist_pose_index', 0)}"
            )

            # Exit if single grasp mode
            if args.single_grasp:
                print("\nSingle grasp mode - exiting")
                break

            # Wait for user input to continue
            print("\n" + "=" * 60)
            print("CONTINUOUS GRASPING MODE")
            print("=" * 60)
            try:
                # Different prompts based on success/failure
                if result["success"]:
                    user_input = (
                        input("Press ENTER to grasp again (or 'q' to quit): ")
                        .strip()
                        .lower()
                    )
                else:
                    # Grasp failed - offer option to reset wrist pose index
                    user_input = (
                        input(
                            "Press ENTER to continue, 'r' to reset wrist pose index, or 'q' to quit: "
                        )
                        .strip()
                        .lower()
                    )

                # Helper function to release object
                def release_object():
                    print("\nReleasing object...")

                    # Get variables from persistent state
                    hand_hw_enabled = persistent_state.get(
                        "hand_hardware_enabled", False
                    )
                    ctrl = persistent_state.get("controller", None)
                    pol_config = persistent_state.get("policy_config", None)

                    # ============================================================
                    # STEP 1: Move arm to home while hand still holds the object
                    # ============================================================
                    if ctrl is not None:
                        try:
                            print(
                                "Moving arm to home configuration (hand still holding)..."
                            )
                            if ctrl.reset():
                                print("Arm moved to home position successfully")
                            else:
                                print("WARNING: Failed to move arm to home position")
                        except Exception as e:
                            print(f"WARNING: Failed to reset arm: {e}")

                    # ============================================================
                    # STEP 2: Release and open the hand to drop the object
                    # ============================================================
                    if hand_hw_enabled and pol_config is not None:
                        try:
                            print("Opening Allegro hand to drop object...")
                            open_hand_qpos = np.array(
                                pol_config["hand"]["open_hand_qpos"]
                            )

                            # Use the shared simulation environment to send hand commands
                            sim_to_use = None
                            if persistent_state["shared_sim"] is not None:
                                sim_to_use = persistent_state["shared_sim"]
                            elif persistent_state["shared_env"] is not None:
                                env = persistent_state["shared_env"]
                                if hasattr(env, "sim"):
                                    sim_to_use = env.sim
                                elif hasattr(env, "unwrapped"):
                                    sim_to_use = env.unwrapped.sim
                                elif hasattr(env, "env"):
                                    sim_to_use = env.env.sim

                            # Force-enable hardware syncing (disabled during planning,
                            # or hardware_connected set False by prior exception)
                            if sim_to_use is not None:
                                if (
                                    hasattr(sim_to_use, "hardware_client")
                                    and sim_to_use.hardware_client is not None
                                ):
                                    sim_to_use.hardware_connected = True
                                    sim_to_use.hardware_enabled = True
                                if hasattr(sim_to_use, "enable_hand_hardware_syncing"):
                                    sim_to_use.enable_hand_hardware_syncing()

                            if sim_to_use and hasattr(
                                sim_to_use, "send_joint_positions_to_hardware"
                            ):
                                # Phase 1: Release squeeze by switching to JOINT_PD at current
                                # position WITHOUT squeeze offsets. This prevents the jolt that
                                # occurs when transitioning directly from FINGERTIP_IMPEDANCE
                                # with squeeze to JOINT_PD with open palm target.
                                print(
                                    "  Phase 1: Releasing squeeze (switching to JOINT_PD at current position)..."
                                )

                                # Get current hand position
                                current_qpos = None
                                if (
                                    hasattr(
                                        sim_to_use, "latest_hardware_measured_positions"
                                    )
                                    and sim_to_use.latest_hardware_measured_positions
                                    is not None
                                ):
                                    current_qpos = sim_to_use.latest_hardware_measured_positions.copy()

                                if current_qpos is None:
                                    # Fallback to simulation state
                                    if hasattr(sim_to_use, "finger_joint_q_indices"):
                                        current_qpos = sim_to_use.data.qpos[
                                            sim_to_use.finger_joint_q_indices
                                        ].copy()
                                    else:
                                        current_qpos = open_hand_qpos.copy()
                                        print(
                                            "  WARNING: Could not get current position, skipping Phase 1"
                                        )

                                # Send JOINT_PD commands at current position to release squeeze
                                # 1.0s at 50Hz = 50 commands to ensure mode transition
                                release_squeeze_time = 1.0
                                command_interval = 0.02  # 50Hz for smooth transition
                                for _ in range(
                                    int(release_squeeze_time / command_interval)
                                ):
                                    sim_to_use.send_joint_positions_to_hardware(
                                        current_qpos,
                                        fingertip_p_desired_offset=None,  # No squeeze offsets
                                        fingers_in_contact=np.zeros(4),
                                        use_positioning_mode=True,  # JOINT_PD mode
                                    )
                                    time.sleep(command_interval)

                                # Probe: verify squeeze was actually released
                                measured = getattr(
                                    sim_to_use,
                                    "latest_hardware_measured_positions",
                                    None,
                                )
                                if measured is not None and current_qpos is not None:
                                    phase1_error = np.max(
                                        np.abs(
                                            np.array(measured) - np.array(current_qpos)
                                        )
                                    )
                                    print(
                                        f"  Phase 1 complete: max error from current pose = {phase1_error:.4f} rad"
                                    )
                                else:
                                    print("  Phase 1 complete: Squeeze released")

                                # Phase 2: Two-phase hand opening
                                #  Phase 2a: FINGERTIP_IMPEDANCE for large move
                                #  Phase 2b: JOINT_PD to fine-tune joint angles
                                print("  Phase 2: Moving to open palm position...")

                                tol = 0.1  # Position tolerance in radians
                                command_interval = 0.1
                                release_converged = False

                                # Phase 2a: FINGERTIP_IMPEDANCE (coarse move)
                                impedance_time = 4.0
                                for _ in range(int(impedance_time / command_interval)):
                                    sim_to_use.send_joint_positions_to_hardware(
                                        open_hand_qpos,
                                        fingers_in_contact=np.zeros(4),
                                        use_positioning_mode=False,
                                    )
                                    measured = getattr(
                                        sim_to_use,
                                        "latest_hardware_measured_positions",
                                        None,
                                    )
                                    if measured is not None and np.allclose(
                                        measured, open_hand_qpos, atol=tol
                                    ):
                                        release_converged = True
                                        break
                                    time.sleep(command_interval)

                                # Phase 2b: JOINT_PD to fine-tune
                                if not release_converged:
                                    pd_time = 3.0
                                    for _ in range(int(pd_time / command_interval)):
                                        sim_to_use.send_joint_positions_to_hardware(
                                            open_hand_qpos,
                                            fingers_in_contact=np.zeros(4),
                                            use_positioning_mode=True,
                                        )
                                        measured = getattr(
                                            sim_to_use,
                                            "latest_hardware_measured_positions",
                                            None,
                                        )
                                        if measured is not None and np.allclose(
                                            measured, open_hand_qpos, atol=tol
                                        ):
                                            release_converged = True
                                            break
                                        time.sleep(command_interval)

                                # Probe: report actual hardware state
                                measured = getattr(
                                    sim_to_use,
                                    "latest_hardware_measured_positions",
                                    None,
                                )
                                if measured is not None:
                                    error = np.abs(
                                        np.array(measured) - np.array(open_hand_qpos)
                                    )
                                    print(
                                        f"[RELEASE PROBE] Converged: {'YES' if release_converged else 'NO (timed out)'}"
                                    )
                                    print(
                                        f"[RELEASE PROBE] Max joint error: {np.max(error):.4f} rad"
                                    )
                                    print(
                                        f"[RELEASE PROBE] Measured: {np.round(measured, 4).tolist()}"
                                    )
                                    print(
                                        f"[RELEASE PROBE] Target:   {np.round(open_hand_qpos, 4).tolist()}"
                                    )
                            else:
                                print(
                                    "WARNING: Could not access simulation to open hand"
                                )
                        except Exception as e:
                            print(f"WARNING: Failed to open hand: {e}")

                    print("Object released")

                if user_input == "q" or user_input == "quit":
                    print("Exiting continuous grasping mode")
                    release_object()
                    break
                elif user_input == "r" or user_input == "reset":
                    # Reset wrist pose index to 0
                    old_index = persistent_state.get("wrist_pose_index", 0)
                    persistent_state["wrist_pose_index"] = 0
                    print(f"\nWrist pose index reset from {old_index} to 0")
                    print("Next grasp will start sampling from the beginning")

                    # Release object and wait for scene setup
                    release_object()

                    # Wait for user to set up the next scene
                    print("\n" + "=" * 60)
                    print("SCENE SETUP")
                    print("=" * 60)
                    print(
                        "Please set up the next scene (place object, adjust pose, etc.)"
                    )
                    try:
                        scene_response = input(
                            "Press ENTER when ready to continue (or 'q' to quit)..."
                        )
                        if scene_response.lower() == "q":
                            print("\nExiting continuous grasping mode")
                            break
                    except (EOFError, KeyboardInterrupt):
                        print("\nExiting continuous grasping mode")
                        break
                else:
                    # User wants another grasp - release object and wait for scene setup
                    release_object()

                    # Wait for user to set up the next scene
                    print("\n" + "=" * 60)
                    print("SCENE SETUP")
                    print("=" * 60)
                    print(
                        "Please set up the next scene (place object, adjust pose, etc.)"
                    )
                    try:
                        scene_response = input(
                            "Press ENTER when ready to continue (or 'q' to quit)..."
                        )
                        if scene_response.lower() == "q":
                            print("\nExiting continuous grasping mode")
                            break
                    except (EOFError, KeyboardInterrupt):
                        print("\nExiting continuous grasping mode")
                        break

            except (EOFError, KeyboardInterrupt):
                print("\nExiting continuous grasping mode")
                break

            print("\nTaking new observation and planning next grasp...")

            # If using perception, the next iteration will automatically get a new observation
            # If not using perception, the same object pose from config will be used
            if not args.use_perception:
                print(
                    "NOTE: Running without perception - object pose from config will be reused"
                )
                print("      For new observations, enable --use-perception flag")

    finally:
        # Final cleanup when exiting the loop
        print("\nPerforming final cleanup...")

        # Clean up persistent state
        if persistent_state["shared_env"] is not None:
            print("Closing shared simulation environment")
            try:
                persistent_state["shared_env"].close()
            except:
                pass

        import gc

        gc.collect()
