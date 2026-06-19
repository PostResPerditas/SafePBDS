import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from safepbds.systems.mujoco_manip import FINGERS
import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
import os
from safepbds.utils import json_utils
import dill
import time
import queue
import multiprocessing as mp
from dataclasses import dataclass
from typing import Optional, List, Union, Dict

# NOTE: Do NOT set mp.set_start_method() globally here!
# Setting it at import time can corrupt GPU/OpenGL state if MuJoCo was already initialized.
# Instead, we use mp.get_context("spawn") explicitly when creating workers.
# "spawn" is the safest method - it starts a fresh Python interpreter without inheriting
# any OpenGL/GPU state from the parent process.

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(CURRENT_DIR, "configs")

MAX_RANDOM_BACKOFF_TIME = 0.5

# Verbosity control for grid search - set to True to see why nodes fail
VERBOSE_GRID_SEARCH = False


def get_config(object_name=None):
    """Load planner config, using hierarchical config merging.

    Loads the default config first, then merges any object-specific overrides
    on top. This allows object-specific configs to only specify the parameters
    they want to change.

    Args:
        object_name: Optional object name (e.g., 'cylinder_52x90'). If provided and
                    an object-specific config exists, its values will be merged
                    on top of the default config.

    Returns:
        dict: Planner configuration
    """
    # Always load the default config first
    default_config_path = os.path.join(
        CONFIG_DIR, "object_surface_gaiting_planning_allegro_default.json"
    )
    config = json_utils.load_json_config(default_config_path)

    # Merge object-specific overrides if available
    if object_name is not None:
        object_config_path = os.path.join(
            CONFIG_DIR, f"object_surface_gaiting_planning_{object_name}.json"
        )
        if os.path.exists(object_config_path):
            object_config = json_utils.load_json_config(object_config_path)
            if object_config:  # Only merge if not empty
                print(f"Merging object-specific planner config: {object_config_path}")
                config.update(object_config)

    return config


@dataclass
class GridNode:
    """Node for grid search tree."""

    state: np.ndarray
    parent: Optional["GridNode"] = None
    finger_moved: Optional[FINGERS] = None
    action: Optional[np.ndarray] = None  # p_O_step_direction (in object frame)
    depth: int = 0
    fully_explored: bool = False  # True when all children have been evaluated
    # Track moves per finger
    finger_move_counts: Optional[Dict[FINGERS, int]] = None
    next_removable_finger: Optional[FINGERS] = None
    # Debug information - store full simulation trajectory
    # Stores states, observations, actions at each timestep
    debug_trajectory: Optional[Dict] = None

    def __post_init__(self):
        if self.parent is not None:
            self.depth = self.parent.depth + 1
            # Initialize or update finger move counts
            if self.parent.finger_move_counts is not None:
                self.finger_move_counts = self.parent.finger_move_counts.copy()
            else:
                # Initialize counts for all fingers
                self.finger_move_counts = {finger: 0 for finger in FINGERS}

            # Increment count for the finger that was moved
            if self.finger_moved is not None:
                if self.finger_move_counts is None:
                    self.finger_move_counts = {finger: 0 for finger in FINGERS}
                self.finger_move_counts[self.finger_moved] += 1
        elif self.finger_move_counts is None:
            # Root node initialization
            self.finger_move_counts = {finger: 0 for finger in FINGERS}

    @property
    def nominal_state(self):
        """Compatibility with rotation progress functions."""
        return self.state


def compute_heuristics(observation):
    """
    Compute the heuristics for the grid search.
    """
    raise NotImplementedError("Not implemented")


def observation_to_state(observation):
    """
    Convert the observation to the state.
    The state is the concatenation of the 4 p_OFs plus qpos, which is
    [p_WO, q_WO, sigma]
    """
    # Validate required keys exist
    if "qpos" not in observation:
        raise KeyError("Missing 'qpos' in observation dictionary")

    # Check for required finger plane tasks
    for finger_idx in range(4):
        key = f"FingerPlaneActionTask_exclude_{FINGERS(finger_idx).name}"
        if key not in observation:
            raise KeyError(f"Missing '{key}' in observation dictionary")

    output = np.zeros((3 * 4 + observation["qpos"].shape[0], 1))
    for finger_idx in range(4):
        output[3 * finger_idx : 3 * finger_idx + 3] = observation[
            f"FingerPlaneActionTask_exclude_{FINGERS(finger_idx).name}"
        ][0][-3:]
    output[-observation["qpos"].shape[0] :] = observation["qpos"]
    return output


def state_to_qpos(state):
    """
    Convert the state to the qpos.
    """
    return state[12:]


def set_simulation_to_state(
    env, policy, state: np.ndarray, impedance_grasp_stabilization=False, max_time=4.0
):
    options = {"qpos": state_to_qpos(state)}
    # Always use a fixed seed to ensure deterministic behavior
    # This ensures numpy's random state is consistent for each reset
    observation, info = env.reset(seed=42, options=options)
    # Also set numpy's global random seed for consistency
    np.random.seed(42)
    # Force a forward pass to ensure all derived quantities are computed
    if hasattr(env, "sim"):
        env.sim.forward()
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        env.unwrapped.sim.forward()

    # Always use clean reset - no special cases
    policy.reset(observation)
    if impedance_grasp_stabilization:
        # Try to find the sim object through potential wrappers
        sim = None
        if hasattr(env, "sim"):
            sim = env.sim
        elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
            sim = env.unwrapped.sim
        elif hasattr(env, "env") and hasattr(env.env, "sim"):
            sim = env.env.sim

        if sim is not None:
            print("Adjusting fingertip positions to stabilize grasp...")
            sim.sync_hardware_with_simulation(max_time=max_time, use_impedance=True)
            print("...done")
        else:
            print(
                "Warning: Could not access sim object for impedance grasp stabilization"
            )
    return observation, info


def compute_movable_fingers(observation, planner_config):
    """
    Compute the fingers that are movable given a observation.
    Sugar function that checks the force closure constraints.
    """
    finger_candidates = [FINGERS.INDEX, FINGERS.MIDDLE, FINGERS.THUMB, FINGERS.RING]
    fingers_list = []
    for finger in finger_candidates:
        force_closure_value = observation[f"ForceClosureCBF_exclude_{finger.name}"][0]
        if force_closure_value < planner_config.get("force_closure_threshold"):
            continue
        fingers_list.append(finger)
    return fingers_list


def check_finger_move_range(
    node: GridNode, finger_to_move: FINGERS, max_range: int
) -> bool:
    """
    Check if moving the specified finger would violate the range constraint.

    Args:
        node: Current grid node
        finger_to_move: Finger that would be moved
        max_range: Maximum allowed range between most and least moved fingers

    Returns:
        bool: True if move is allowed, False if it would violate the range constraint
    """
    if node.finger_move_counts is None:
        return True  # No tracking, allow move

    # Create a copy of counts with the proposed move
    proposed_counts = node.finger_move_counts.copy()

    # Ensure all fingers are represented in the counts
    for finger in FINGERS:
        if finger not in proposed_counts:
            proposed_counts[finger] = 0

    # Add the proposed move
    proposed_counts[finger_to_move] += 1

    # Get counts for ALL fingers
    all_counts = [proposed_counts[finger] for finger in FINGERS]

    # Check if the range would exceed the maximum allowed
    min_moves = min(all_counts)
    max_moves = max(all_counts)
    proposed_range = max_moves - min_moves

    return proposed_range <= max_range


def compute_finger_angular_positions(observation, object_position=None):
    """
    Compute angular positions of all fingers relative to object center in XY plane.

    Args:
        observation: Current observation dict
        object_position: Optional object position, will be extracted from observation if None

    Returns:
        dict: {FINGERS.enum: angle_in_radians} for each finger in contact
    """
    if object_position is None:
        object_position = observation["ObjectPose"][0][:3].copy().flatten()

    finger_angles = {}
    finger_positions = observation["FingerWorldPosesActionTask"][0].copy().reshape(4, 7)

    for finger in [FINGERS.INDEX, FINGERS.MIDDLE, FINGERS.RING, FINGERS.THUMB]:
        # Check if finger is in contact
        contact_distance = observation[
            f"FingertipObjectDistanceActionTask_{finger.name}"
        ][0]
        if contact_distance < 0.01:  # Consider in contact if very close
            finger_pos = finger_positions[finger.value, :3]
            # Compute angle in XY plane relative to object center
            relative_pos = finger_pos[:2] - object_position[:2]
            angle = np.arctan2(relative_pos[1], relative_pos[0])
            finger_angles[finger] = angle

    return finger_angles


def compute_angular_gaps(finger_angles):
    """
    Compute angular gaps between adjacent fingers.

    Args:
        finger_angles: dict of {FINGERS.enum: angle_in_radians}

    Returns:
        list: [(gap_size, midpoint_angle)] sorted by gap size (largest first)
    """
    if len(finger_angles) < 2:
        return []

    # Sort fingers by angle
    sorted_fingers = sorted(finger_angles.items(), key=lambda x: x[1])
    angles = [angle for _, angle in sorted_fingers]

    gaps = []
    for i in range(len(angles)):
        next_i = (i + 1) % len(angles)
        gap = angles[next_i] - angles[i]
        if gap < 0:
            gap += 2 * np.pi  # Handle wraparound
        midpoint = (angles[i] + gap / 2) % (2 * np.pi)
        gaps.append((gap, midpoint))

    # Sort by gap size (largest first)
    gaps.sort(reverse=True)
    return gaps


def detect_finger_clustering(observation, threshold_degrees=30.0):
    """
    Detect if fingers are clustered too closely together.

    Args:
        observation: Current observation
        threshold_degrees: Minimum desired angular spacing between fingers

    Returns:
        bool: True if fingers are clustered (too close together)
    """
    finger_angles = compute_finger_angular_positions(observation)
    if len(finger_angles) < 2:
        return False

    # Check minimum angular distance between any two fingers
    angles = list(finger_angles.values())
    threshold_rad = np.deg2rad(threshold_degrees)

    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):
            angular_dist = abs(angles[i] - angles[j])
            # Handle wraparound
            angular_dist = min(angular_dist, 2 * np.pi - angular_dist)
            if angular_dist < threshold_rad:
                return True

    return False


def score_direction_for_spacing(finger_to_move, direction, observation, planner_config):
    """
    Score a direction based on how much it improves finger spacing.

    Args:
        finger_to_move: Finger that would be moved
        direction: Proposed movement direction in object frame
        observation: Current observation
        planner_config: Planner configuration

    Returns:
        float: Score (higher is better for spacing)
    """
    # Get current finger positions
    finger_angles = compute_finger_angular_positions(observation)

    if len(finger_angles) < 2:
        return 0.0  # No spacing to optimize

    # Get object and finger positions
    object_pos = observation["ObjectPose"][0][:3].copy().flatten()
    finger_positions = observation["FingerWorldPosesActionTask"][0].copy().reshape(4, 7)
    current_finger_pos = finger_positions[finger_to_move.value, :3]

    # Estimate where finger would move (simplified - doesn't do full ray tracing)
    # Convert direction from object frame to world frame
    relative_pos = current_finger_pos - object_pos
    tangent_dir = np.cross([0, 0, 1], relative_pos)
    tangent_dir = tangent_dir / (np.linalg.norm(tangent_dir) + 1e-8)

    # Apply direction
    world_direction = direction[0] * tangent_dir + direction[
        1
    ] * relative_pos / np.linalg.norm(relative_pos)
    new_pos = current_finger_pos + world_direction * 0.02  # Approximate step size

    # Compute new angle
    new_relative = new_pos[:2] - object_pos[:2]
    new_angle = np.arctan2(new_relative[1], new_relative[0])

    # Score based on distance to nearest neighbor
    min_spacing = 2 * np.pi
    for other_finger, other_angle in finger_angles.items():
        if other_finger != finger_to_move:
            spacing = abs(new_angle - other_angle)
            spacing = min(spacing, 2 * np.pi - spacing)  # Handle wraparound
            min_spacing = min(min_spacing, spacing)

    # Also consider gap filling - bonus for moving toward large gaps
    gaps = compute_angular_gaps(finger_angles)
    gap_bonus = 0.0
    if gaps:
        largest_gap_size, largest_gap_midpoint = gaps[0]
        angle_to_gap = abs(new_angle - largest_gap_midpoint)
        angle_to_gap = min(angle_to_gap, 2 * np.pi - angle_to_gap)
        # Bonus for moving toward large gaps
        gap_bonus = np.exp(-angle_to_gap) * largest_gap_size

    # Combined score
    spacing_score = min_spacing + 0.3 * gap_bonus
    return spacing_score


def detect_rotation_direction(root_state, current_state):
    """
    Detect Z-rotation direction from root to current state.
    Returns the Z-axis rotation angle in radians (positive = counterclockwise, negative = clockwise).
    """
    if root_state is None or current_state is None:
        return None

    # Extract quaternions from states (positions 15-19 in concatenated state)
    # [qw, qx, qy, qz] scalar_first=True
    root_quat = root_state[15:19].flatten()
    current_quat = current_state[15:19].flatten()

    # Convert to rotation objects
    root_rot = scipy.spatial.transform.Rotation.from_quat(
        [root_quat[1], root_quat[2], root_quat[3], root_quat[0]]  # [qx, qy, qz, qw]
    )
    current_rot = scipy.spatial.transform.Rotation.from_quat(
        [
            current_quat[1],
            current_quat[2],
            current_quat[3],
            current_quat[0],
        ]  # [qx, qy, qz, qw]
    )

    # Compute relative rotation
    relative_rot = current_rot * root_rot.inv()

    # Extract Z-axis rotation component
    euler = relative_rot.as_euler("xyz")
    z_rotation = euler[2]  # Z-axis rotation in radians

    return z_rotation


def validate_rotation_direction(parent_state, new_state, target_direction, threshold):
    """
    Validate that the rotation from parent to new state matches the target direction.
    Only accept rotations that are in the correct direction or very small.

    Args:
        parent_state: Parent node state
        new_state: New node state
        target_direction: "clockwise" or "counterclockwise"
        threshold_deg: Maximum allowed rotation in wrong direction (degrees)

    Returns:
        bool: True if rotation is valid for target direction, False otherwise
    """
    z_rotation = detect_rotation_direction(parent_state, new_state)
    if z_rotation is None:
        return True  # Can't determine direction, allow by default

    # Check direction based on target
    if target_direction == "clockwise":
        # For clockwise, we want negative rotation
        # Reject if rotation is too positive (wrong direction)
        if z_rotation > threshold:
            print(
                f"  Rejecting: {z_rotation:.1f} is too counterclockwise (threshold: {threshold})"
            )
            return False
        return True
    elif target_direction == "counterclockwise":
        # For counterclockwise, we want positive rotation
        # Reject if rotation is too negative (wrong direction)
        if z_rotation < -threshold:
            print(
                f"  Rejecting: {z_rotation:.1f} is too clockwise (threshold: -{threshold})"
            )
            return False
        return True
    else:
        raise ValueError(
            f"Invalid target_direction: {target_direction}. "
            f"Must be 'clockwise', 'counterclockwise'"
        )


def compute_node_progress_score(node):
    """
    Compute a progress score for a node based on rotation achieved and path efficiency.

    Args:
        node: RRT node to evaluate

    Returns:
        float: Progress score (higher is better)
    """
    if node is None:
        return 0.0

    # Base score from rotation progress
    # Note: compute_heuristic doesn't have access to planner_config, so we default to clockwise
    # This is just for heuristic scoring, not critical for correctness
    rotation_progress = compute_cumulative_rotation_progress(node)
    base_score = rotation_progress / 180.0  # Normalize to 0-2 range

    # Penalty for excessive path length (depth in tree)
    depth = 0
    current = node
    while current.parent is not None:
        depth += 1
        current = current.parent

    # Efficiency bonus: more rotation per step is better
    # Only calculate efficiency bonus if we have a valid depth
    efficiency_bonus = 0.0
    if depth > 0:
        efficiency_bonus = rotation_progress / (
            depth * 10.0
        )  # Bonus for efficient paths

    return base_score + efficiency_bonus


def compute_cumulative_rotation_progress(
    node, root_state=None, target_direction="clockwise"
):
    """
    Compute the cumulative rotation progress (in degrees) from root to current node.
    Uses the object quaternion to track total Z-axis rotation achieved.
    Properly handles rotations beyond ±180° by accumulating incremental rotations.

    Args:
        node: Current node to compute rotation for
        root_state: Optional root state to compute from
        target_direction: "clockwise" or "counterclockwise" - determines what counts as positive progress

    Returns:
        Positive rotation progress in degrees (always positive for correct direction)
    """
    if node is None:
        return 0.0

    current_state = node.state
    if current_state is None:
        return 0.0

    # If no root state provided, traverse to root node
    if root_state is None:
        root_node = node
        while root_node.parent is not None:
            root_node = root_node.parent
        root_state = root_node.state

    if root_state is None:
        return 0.0

    try:
        # Build path from root to current node
        path = []
        temp_node = node
        while temp_node is not None:
            path.append(temp_node)
            temp_node = temp_node.parent
        path.reverse()  # Now path goes from root to current node

        # Accumulate rotation incrementally to handle rotations beyond ±180°
        cumulative_rotation = 0.0
        prev_quat = root_state[15:19].flatten()

        for i in range(1, len(path)):
            current_node = path[i]
            if current_node.state is None:
                continue

            curr_quat = current_node.state[15:19].flatten()

            # Convert quaternions to rotation objects
            prev_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    prev_quat[1],
                    prev_quat[2],
                    prev_quat[3],
                    prev_quat[0],
                ]  # [qx, qy, qz, qw]
            )
            curr_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    curr_quat[1],
                    curr_quat[2],
                    curr_quat[3],
                    curr_quat[0],
                ]  # [qx, qy, qz, qw]
            )

            # Compute incremental rotation
            incremental_rot = curr_rot * prev_rot.inv()

            # Extract Z-axis rotation component
            euler = incremental_rot.as_euler("xyz")
            z_rotation_rad = euler[2]

            # Accumulate the rotation (keeping sign for direction)
            cumulative_rotation += np.rad2deg(z_rotation_rad)

            # Update previous quaternion for next iteration
            prev_quat = curr_quat

        # Return rotation progress based on target direction
        # For clockwise: negative rotation is progress (so we negate to make it positive)
        # For counterclockwise: positive rotation is progress
        if target_direction == "clockwise":
            return -cumulative_rotation if cumulative_rotation < 0 else 0.0
        elif target_direction == "counterclockwise":
            return cumulative_rotation if cumulative_rotation > 0 else 0.0
        else:
            raise ValueError(
                f"Invalid target_direction: {target_direction}. "
                f"Must be 'clockwise' or 'counterclockwise'."
            )

    except Exception as e:
        # Return 0.0 if rotation computation fails
        import traceback

        print(f"Warning: Failed to compute cumulative rotation: {e}")
        traceback.print_exc()
        return 0.0


def compute_object_yaw(node, root_state=None):
    """
    Compute the object yaw rotation (in degrees) from root/initial orientation to current node.
    Yaw is the rotation around the vertical Z-axis.
    Returns absolute value of yaw rotation in degrees.
    Properly handles rotations beyond ±180° by accumulating incremental rotations.
    """
    if node is None:
        return 0.0

    current_state = node.state
    if current_state is None:
        return 0.0

    # If no root state provided, traverse to root node
    if root_state is None:
        root_node = node
        while root_node.parent is not None:
            root_node = root_node.parent
        root_state = root_node.state

    try:
        # Build path from root to current node
        path = []
        temp_node = node
        while temp_node is not None:
            path.append(temp_node)
            temp_node = temp_node.parent
        path.reverse()  # Now path goes from root to current node

        # Accumulate yaw rotation incrementally
        cumulative_yaw = 0.0
        prev_quat = root_state[15:19].flatten()

        for i in range(1, len(path)):
            current_node = path[i]
            if current_node.state is None:
                continue

            curr_quat = current_node.state[15:19].flatten()

            # Convert quaternions to rotation objects
            prev_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    prev_quat[1],
                    prev_quat[2],
                    prev_quat[3],
                    prev_quat[0],
                ]  # [qx, qy, qz, qw]
            )
            curr_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    curr_quat[1],
                    curr_quat[2],
                    curr_quat[3],
                    curr_quat[0],
                ]  # [qx, qy, qz, qw]
            )

            # Compute incremental rotation
            incremental_rot = curr_rot * prev_rot.inv()

            # Extract Z-axis rotation component
            euler = incremental_rot.as_euler("xyz")
            z_rotation_rad = euler[2]

            # Accumulate the yaw rotation
            cumulative_yaw += np.rad2deg(z_rotation_rad)

            # Update previous quaternion for next iteration
            prev_quat = curr_quat

        # Return absolute value for compatibility with existing code
        return np.abs(cumulative_yaw)

    except Exception:
        # Fallback to old method if new method fails
        z_rotation = detect_rotation_direction(root_state, current_state)
        if z_rotation is None:
            return 0.0
        return abs(np.rad2deg(z_rotation))


def compute_rotation_between_states(initial_state, current_state):
    """
    Compute the signed rotation (in degrees) between two states using their quaternions.
    Returns values in range [-180, 180] for compatibility with existing code.
    Positive values indicate counterclockwise rotation, negative indicate clockwise.

    Args:
        initial_state: The starting state (numpy array)
        current_state: The current state (numpy array)

    Returns:
        float: The rotation in degrees from initial to current state
    """
    try:
        import scipy.spatial.transform

        # Extract quaternions from states
        initial_quat = initial_state[15:19].flatten()
        current_quat = current_state[15:19].flatten()

        # Convert quaternions to rotation objects
        initial_rot = scipy.spatial.transform.Rotation.from_quat(
            [
                initial_quat[1],
                initial_quat[2],
                initial_quat[3],
                initial_quat[0],
            ]  # [qx, qy, qz, qw]
        )
        current_rot = scipy.spatial.transform.Rotation.from_quat(
            [
                current_quat[1],
                current_quat[2],
                current_quat[3],
                current_quat[0],
            ]  # [qx, qy, qz, qw]
        )

        # Compute relative rotation
        relative_rot = current_rot * initial_rot.inv()

        # Get Euler angles to extract z-rotation
        # Using 'xyz' order to get yaw as the z component
        euler = relative_rot.as_euler("xyz")
        z_rotation_rad = euler[2]

        # Convert to degrees - will be in range [-180, 180]
        return np.rad2deg(z_rotation_rad)

    except Exception as e:
        print(f"Warning: Failed to compute rotation between states: {e}")
        return 0.0


def compute_cumulative_rotation_signed(node, root_state=None):
    """
    Compute the signed cumulative rotation (in degrees) from root to current node.
    Positive values indicate counterclockwise rotation, negative indicate clockwise.
    Can return values beyond ±180° or ±360° by accumulating incremental rotations.
    """
    if node is None:
        return 0.0

    current_state = node.state
    if current_state is None:
        return 0.0

    # If no root state provided, traverse to root node
    if root_state is None:
        root_node = node
        while root_node.parent is not None:
            root_node = root_node.parent
        root_state = root_node.state

    if root_state is None:
        return 0.0

    try:
        # Build path from root to current node
        path = []
        temp_node = node
        while temp_node is not None:
            path.append(temp_node)
            temp_node = temp_node.parent
        path.reverse()  # Now path goes from root to current node

        # Accumulate rotation incrementally to handle rotations beyond ±180°
        cumulative_rotation = 0.0
        prev_quat = root_state[15:19].flatten()

        for i in range(1, len(path)):
            current_node = path[i]
            if current_node.state is None:
                continue

            curr_quat = current_node.state[15:19].flatten()

            # Convert quaternions to rotation objects
            prev_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    prev_quat[1],
                    prev_quat[2],
                    prev_quat[3],
                    prev_quat[0],
                ]  # [qx, qy, qz, qw]
            )
            curr_rot = scipy.spatial.transform.Rotation.from_quat(
                [
                    curr_quat[1],
                    curr_quat[2],
                    curr_quat[3],
                    curr_quat[0],
                ]  # [qx, qy, qz, qw]
            )

            # Compute incremental rotation
            incremental_rot = curr_rot * prev_rot.inv()

            # Extract Z-axis rotation component
            euler = incremental_rot.as_euler("xyz")
            z_rotation_rad = euler[2]

            # Accumulate the rotation (keeping sign for direction)
            cumulative_rotation += np.rad2deg(z_rotation_rad)

            # Update previous quaternion for next iteration
            prev_quat = curr_quat

        return cumulative_rotation

    except Exception as e:
        # Return 0.0 if rotation computation fails
        import traceback

        print(f"Warning: Failed to compute signed cumulative rotation: {e}")
        traceback.print_exc()
        return 0.0


def compute_object_tilt(node, root_state=None):
    """
    Compute the object tilt (in degrees) from root/initial orientation to current node.
    Tilt is measured as the magnitude of XY rotation (roll and pitch) from upright position.
    Lower tilt means the object is more stable/upright.
    """
    if node is None:
        return 0.0

    current_state = node.state
    if current_state is None:
        return 0.0

    # If no root state provided, traverse to root node
    if root_state is None:
        root_node = node
        while root_node.parent is not None:
            root_node = root_node.parent
        root_state = root_node.state

    if root_state is None:
        return 0.0

    # Extract quaternions from states (positions 15-19 in concatenated state)
    # [qw, qx, qy, qz] scalar_first=True
    root_quat = root_state[15:19].flatten()
    current_quat = current_state[15:19].flatten()

    try:
        # Convert to rotation objects
        root_rot = scipy.spatial.transform.Rotation.from_quat(
            [root_quat[1], root_quat[2], root_quat[3], root_quat[0]]  # [qx, qy, qz, qw]
        )
        current_rot = scipy.spatial.transform.Rotation.from_quat(
            [
                current_quat[1],
                current_quat[2],
                current_quat[3],
                current_quat[0],
            ]  # [qx, qy, qz, qw]
        )

        # Compute relative rotation
        relative_rot = current_rot * root_rot.inv()

        # Extract Euler angles to get roll and pitch
        euler = relative_rot.as_euler("xyz")
        roll_rad = euler[0]  # X-axis rotation
        pitch_rad = euler[1]  # Y-axis rotation

        # Compute tilt magnitude as combined XY rotation
        tilt_rad = np.sqrt(roll_rad**2 + pitch_rad**2)
        tilt_deg = np.rad2deg(tilt_rad)

        return tilt_deg

    except Exception:
        # Return 0.0 if tilt computation fails
        return 0.0


def compute_target_p_PF_P_from_p_C_step_direction(
    env, observation, finger_to_move, p_C_step_direction
):
    """
    Given the desired step direction of the finger in the contact frame C,
    run ray tracing to find the corresponding target point on the object surface.

    The step direction is interpreted in the surface frame at the contact location.

    Args:
        env: Environment instance
        observation: Current observation dict
        finger_to_move: FINGERS enum specifying which finger to move
        p_C_step_direction: Step direction in contact frame (3D vector)

    Returns:
        target_p_PF_P: Target position in the finger's plane frame
    """
    p_WF = (
        observation["FingerWorldPosesActionTask"][0]
        .copy()
        .reshape(4, 7)[finger_to_move.value, :3]
    )

    # Get the object world center for ray tracing
    p_WO = observation["ObjectPose"][0][:3].copy().flatten()  # Object position

    # Construct the contact location surface frame
    p_OF_W = p_WF - p_WO
    y_C = p_OF_W / np.linalg.norm(p_OF_W)
    # Cross this with the Z axis. This should be the offset
    x_C = np.cross(y_C, np.array([0, 0, 1]))
    x_C = x_C / (np.linalg.norm(x_C) + 1e-8)  # Normalize to avoid issues
    z_C = np.cross(x_C, y_C)
    # The "Surface frame" is the frame whose x is tangential, y is radial, z is vertical
    R_WC = np.array([x_C, y_C, z_C]).T

    # Transform step direction from object frame to world frame
    # This ensures all fingers interpret the step direction consistently
    p_W_step_direction = (R_WC @ p_C_step_direction.reshape(-1, 1)).squeeze()
    # Calculate target finger position in world frame
    p_WF_target = p_WF + p_W_step_direction

    # Get intersection with object surface
    target_p_WF_W = env.env.env.get_object_surface_ray_intersections(
        p_WO, p_WF_target - p_WO
    ).reshape(3, 1)  # (3, 1)

    # Convert target to finger plane frame for the policy
    R_WP = Rotation.from_quat(
        observation[f"FingerPlaneActionTask_exclude_{finger_to_move.name}"][0][
            3:7
        ].squeeze(),
        scalar_first=True,
    ).as_matrix()

    # Get the fingertip plane center in world frame
    p_WP = observation[f"FingerPlaneActionTask_exclude_{finger_to_move.name}"][0][
        :3
    ].squeeze()

    # Get the fingertip plane center in finger plane frame
    # Get the fingertip plane center in world frame
    target_p_PF_W = target_p_WF_W.squeeze() - p_WP
    target_p_PF_P = R_WP.T @ target_p_PF_W.reshape(-1, 1)
    return target_p_PF_P


def _grid_worker_function(
    idx,
    input_queue,
    output_queue,
    policy_config,
    planner_config,
    is_done,
    debug_trajectory_mode="none",
    use_direct_qp=False,
):
    """Worker function for grid search multiprocessing"""
    # Limit thread spawning in numerical libraries for spawned worker processes.
    # Without this, each worker spawns ~180 threads (OpenBLAS default), causing
    # massive CPU contention with many workers (e.g., 112 workers x 180 threads).
    # Must be set before importing numpy/scipy/torch in the worker process.
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    import sys

    sys.stdout.flush()

    try:
        # Add a small delay to stagger worker initialization
        # Reduced from 0.5s to 0.05s to speed up initialization with many workers
        time.sleep(idx * 0.05)  # Worker 0: 0s, Worker 192: 9.6s

        # Ensure hardware is disabled for worker processes
        import copy

        worker_config = copy.deepcopy(policy_config)
        assert not worker_config["hardware"]["enabled"]

        # Create environment and policy for this worker
        policy, env = (
            finger_lift_and_drop_policy.create_finger_lift_and_drop_policy_and_env(
                config=worker_config,
                render_mode=None,
                planner_config=planner_config,
                use_direct_qp=use_direct_qp,
            )
        )
        # IMPORTANT: Run a warm-up simulation to resolve first-run initialization issues
        # This ensures all workers have consistent behavior from their first real task
        try:
            # Create a dummy initial state (will be overridden by actual tasks)
            dummy_state = np.zeros((35, 1))
            # Set some reasonable qpos values to avoid errors
            # Object position slightly above ground
            dummy_state[12:15, 0] = [0.0, 0.0, 0.1]
            # Object quaternion (identity)
            dummy_state[15:19, 0] = [1.0, 0.0, 0.0, 0.0]

            # Reset to dummy state
            set_simulation_to_state(env, policy, dummy_state)

            # Run a simple forward dynamics simulation as warm-up
            from safepbds.systems.mujoco_manip import FINGERS

            forward_dynamics_sim(
                env,
                policy,
                planner_config,
                dummy_state,
                FINGERS.INDEX,  # Dummy finger
                np.array([0.01, 0.0, 0.0]),  # Small dummy action
                FINGERS.RING,  # Dummy next removable finger
            )
        except Exception:
            # Warm-up failed but continue anyway - better than nothing
            pass

        sys.stdout.flush()
    except Exception as e:
        print(f"Grid worker {idx} failed during initialization: {e}")
        import traceback

        traceback.print_exc()
        return

    import queue as queue_module

    while True:
        # Use blocking get with timeout instead of polling
        try:
            input_data = input_queue.get(timeout=1.0)
        except queue_module.Empty:
            # Check if we should terminate
            if is_done.value:
                break
            continue  # Keep waiting for tasks

        if input_data is None or is_done.value:
            break

        (
            task_id,
            starting_state,
            finger_to_move,
            p_O_step_direction,
            next_finger_to_move,
        ) = input_data

        try:
            # Set simulation to parent state
            set_simulation_to_state(env, policy, starting_state)

            # Execute forward dynamics simulation
            # Always store debug trajectories to ensure best path has them available
            result_state, success, debug_trajectory = forward_dynamics_sim(
                env,
                policy,
                planner_config,
                starting_state,
                finger_to_move,
                p_O_step_direction,
                next_finger_to_move,
                store_debug_trajectory=True,
            )

            state_output = result_state if success else starting_state
            output_queue.put((task_id, idx, state_output, success, debug_trajectory))

        except Exception:
            output_queue.put((task_id, idx, starting_state, False, None))


def get_finger_position_in_object_frame(env, observation, finger):
    """
    Get the position of a finger in the object frame.

    Args:
        env: MuJoCo environment
        observation: Current observation dict
        finger: Finger enum (FINGERS.INDEX, etc.)

    Returns:
        p_CF_C: Position of fingertip in object frame (3,)
    """
    # Access the underlying sim object properly
    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        raise AttributeError("Cannot access sim object from environment")

    # Get object pose in world frame
    X_WO = sim.get_object_center_pos_quat_WE()
    p_WO = X_WO[:3]
    R_WO = Rotation.from_quat(X_WO[3:]).as_matrix()

    # Get fingertip position in world frame
    # Returns shape (num_fingers, num_links, 7) where 7 = [pos(3), quat(4)]
    fingertip_pose = sim.get_finger_link_geom_pos_quat_WF(
        fingers=[finger],
        link_names=["fingertip-center"],
    )
    # Extract position from first finger, first link
    p_WF = fingertip_pose[0, 0, :3]

    # Transform to object frame
    p_OF_W = p_WF - p_WO
    p_CF_C = R_WO.T @ p_OF_W

    return p_CF_C


def check_for_distal_middle_collisions(env, max_allowed_penetration):
    """
    Check for collisions between distal/middle finger links and the object.

    Args:
        env: The MuJoCo environment (may be wrapped)
        max_allowed_penetration: Maximum allowed penetration in meters (default 0.1mm)

    Returns:
        tuple: (has_collision, collision_details)
            has_collision: True if distal or middle link collision detected
            collision_details: List of collision information dicts
    """
    has_collision = False
    collision_details = []

    # Unwrap the environment to get the actual MuJoCo environment
    actual_env = env
    if hasattr(env, "unwrapped"):
        actual_env = env.unwrapped
    elif hasattr(env, "env"):
        actual_env = env.env

    # Get the MujocoManip object which has the data and model
    if hasattr(actual_env, "sim"):
        mujoco_env = actual_env.sim
    else:
        mujoco_env = actual_env

    # Access MuJoCo data
    data = mujoco_env.data

    # Check all contacts
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]

        # Get geometry IDs
        geom1_id = contact.geom[0]
        geom2_id = contact.geom[1]

        # Check if this involves the object
        is_object_contact = (
            geom1_id == mujoco_env.object_geom_id
            or geom2_id == mujoco_env.object_geom_id
        )

        if not is_object_contact:
            continue

        # Determine which geometry is the finger
        finger_geom_id = geom2_id if geom1_id == mujoco_env.object_geom_id else geom1_id

        # Check if it's a distal or middle link
        for finger in FINGERS:
            finger_geoms = mujoco_env.finger_geom_ids.get(finger, {})

            # Check distal link
            if finger_geoms.get("distal") == finger_geom_id:
                penetration = -contact.dist
                if penetration > max_allowed_penetration:
                    has_collision = True
                    collision_details.append(
                        {
                            "finger": finger.name,
                            "link": "distal",
                            "penetration": penetration,
                        }
                    )
                break

            # Check middle link
            elif finger_geoms.get("middle") == finger_geom_id:
                penetration = -contact.dist
                if penetration > max_allowed_penetration:
                    has_collision = True
                    collision_details.append(
                        {
                            "finger": finger.name,
                            "link": "middle",
                            "penetration": penetration,
                        }
                    )
                break

            # Check proximal link (also forbidden)
            elif finger_geoms.get("proximal") == finger_geom_id:
                penetration = -contact.dist
                if penetration > max_allowed_penetration:
                    has_collision = True
                    collision_details.append(
                        {
                            "finger": finger.name,
                            "link": "proximal",
                            "penetration": penetration,
                        }
                    )
                break

    return has_collision, collision_details


def forward_dynamics_sim(
    env,
    policy,
    planner_config,
    starting_state,
    finger_to_move,
    p_C_step_direction,
    next_removable_finger,
    no_termination=False,
    impedance_grasp_stabilization=False,
    store_debug_trajectory=False,
):
    """
    Step forward the system by trying to move the
    :return: A tuple of (resulting_states, resulting_modes, has_collision) or
             (resulting_states, resulting_modes, has_collision, debug_trajectory) if store_debug_trajectory=True
    """
    # Set numpy's random seed to ensure deterministic behavior
    np.random.seed(42)
    # Reset the simulation to the qpos given in the sample_node
    # Simulate forwrad and try to match sample_action
    # If the action is not matched, return has_collision = True
    # Otherwise, return the new q_pos and the new mode, which is the same as sample_next_mode
    try:
        # Reset and run the simulation
        observation, info = set_simulation_to_state(
            env, policy, starting_state, impedance_grasp_stabilization
        )

        # Store initial observation and finger position for movement validation
        observation_before = observation.copy()

        # Store initial finger position in object frame for validation
        if planner_config.get("enable_movement_validation", True):
            p_CF_C_before = get_finger_position_in_object_frame(
                env, observation_before, finger_to_move
            )

        # Determine whether to use surface point or ray direction based on config
        # Use the original ray-based computation
        target_p_PF_P = compute_target_p_PF_P_from_p_C_step_direction(
            env, observation, finger_to_move, p_C_step_direction
        )

        # Initialize debug trajectory storage if requested
        debug_trajectory = None
        if store_debug_trajectory:
            debug_trajectory = {
                "starting_state": starting_state.copy(),
                "finger_to_move": finger_to_move.name if finger_to_move else None,
                "p_C_step_direction": (
                    p_C_step_direction.copy()
                    if p_C_step_direction is not None
                    else None
                ),
                "next_removable_finger": (
                    next_removable_finger.name if next_removable_finger else None
                ),
                "timesteps": [],
            }

        if VERBOSE_GRID_SEARCH:
            print(
                f"Trying: finger={finger_to_move.name}, direction={p_C_step_direction}"
            )
        for i in range(planner_config["max_num_steps"]):
            actions_dict = policy.compute_actions(
                observation,
                info,
                finger_to_move,
                target_p_PF_P.squeeze(),
                next_removable_finger,
            )

            # Store debug info before step if requested
            if store_debug_trajectory:
                timestep_data = {
                    "timestep": i,
                    "observation_before": {
                        k: v.copy() if hasattr(v, "copy") else v
                        for k, v in observation.items()
                    },
                    "actions": {
                        k: v.copy() if hasattr(v, "copy") else v
                        for k, v in actions_dict.items()
                    },
                }
            # Pass suppress_qp_failure when no_termination is set to handle contact loss gracefully
            if no_termination:
                # Try to access the underlying environment to pass suppress_qp_failure
                try:
                    if hasattr(env, "unwrapped"):
                        observation, info, terminated, truncated, info = (
                            env.unwrapped.step(actions_dict, suppress_qp_failure=True)
                        )
                    elif hasattr(env, "env"):
                        observation, info, terminated, truncated, info = env.env.step(
                            actions_dict, suppress_qp_failure=True
                        )
                    else:
                        # Fallback to normal step
                        observation, info, terminated, truncated, info = env.step(
                            actions_dict
                        )
                except TypeError:
                    # If suppress_qp_failure parameter is not supported, use normal step
                    observation, info, terminated, truncated, info = env.step(
                        actions_dict
                    )
            else:
                observation, info, terminated, truncated, info = env.step(actions_dict)

            # Store debug info after step if requested
            if store_debug_trajectory:
                timestep_data["observation_after"] = {
                    k: v.copy() if hasattr(v, "copy") else v
                    for k, v in observation.items()
                }
                timestep_data["info"] = {
                    k: v for k, v in info.items() if not callable(v)
                }  # Skip callable values
                timestep_data["terminated"] = terminated
                debug_trajectory["timesteps"].append(timestep_data)

            # Override termination flag if no_termination is set
            if no_termination:
                terminated = False

            # Check for distal/middle link collisions every 20 steps
            if i % 20 == 0 or i == 0:
                has_link_collision, collision_info = check_for_distal_middle_collisions(
                    env,
                    max_allowed_penetration=planner_config.get(
                        "distal_object_penetration_tolerance"
                    ),
                )
                if has_link_collision:
                    if VERBOSE_GRID_SEARCH:
                        print(f"FAILED: Collision detected at step {i}:")
                        for coll in collision_info:
                            print(
                                f"  {coll['finger']} {coll['link']} link: penetration={coll['penetration'] * 1000:.2f}mm"
                            )
                    is_success = False
                    break

            # Check if the finger is in contact with the object
            for finger in FINGERS:
                if finger == finger_to_move:
                    continue
                finger_object_dist_x, finger_object_dist_dot_x = observation[
                    f"FingertipObjectDistanceActionTask_{finger.name}"
                ]
                if (
                    finger_object_dist_x
                    > planner_config["finger_contact_loss_threshold"]
                ):
                    if VERBOSE_GRID_SEARCH:
                        print(
                            f"  Contact loss: {finger.name} dist={float(finger_object_dist_x):.4f} > threshold={planner_config['finger_contact_loss_threshold']}"
                        )
                        # Print ALL joint angles when contact is lost
                        if finger.name == "THUMB" and "qpos" in observation:
                            qpos = observation["qpos"].flatten()
                            # All Allegro joint limits (from wonik_allegro/right_hand.xml)
                            all_limits = [
                                (-0.57, 0.57),
                                (-0.296, 1.71),
                                (-0.274, 1.809),
                                (-0.327, 1.718),  # INDEX 0-3 (ff)
                                (-0.57, 0.57),
                                (-0.296, 1.71),
                                (-0.274, 1.809),
                                (-0.327, 1.718),  # MIDDLE 4-7 (mf)
                                (-0.57, 0.57),
                                (-0.296, 1.71),
                                (-0.274, 1.809),
                                (-0.327, 1.718),  # RING 8-11 (rf)
                                (0.36, 1.496),
                                (-0.204, 1.263),
                                (-0.289, 1.744),
                                (-0.26, 1.819),  # THUMB 12-15 (th)
                            ]
                            finger_names = ["INDEX", "MIDDLE", "RING", "THUMB"]
                            print(f"    ALL joints at THUMB contact loss (step {i}):")
                            near_limit_joints = []
                            for j in range(16):
                                val = qpos[j]
                                lo, hi = all_limits[j]
                                margin_lo = val - lo
                                margin_hi = hi - val
                                if min(margin_lo, margin_hi) < 0.1:
                                    near_limit_joints.append(
                                        (
                                            j,
                                            finger_names[j // 4],
                                            val,
                                            lo,
                                            hi,
                                            margin_lo,
                                            margin_hi,
                                        )
                                    )
                            if near_limit_joints:
                                print("    JOINTS NEAR LIMITS:")
                                for (
                                    j,
                                    fname,
                                    val,
                                    lo,
                                    hi,
                                    mlo,
                                    mhi,
                                ) in near_limit_joints:
                                    print(
                                        f"      j{j} ({fname}): {val:.4f} [{lo:.3f},{hi:.3f}] margins: lo={mlo:.3f} hi={mhi:.3f}"
                                    )
                            else:
                                print("    No joints near limits")
                            # Check FingerPlanePosition CBF values
                            for obs_key in observation:
                                if (
                                    "FingerPlanePosition" in obs_key
                                    and "THUMB" not in obs_key
                                ):
                                    val = observation[obs_key]
                                    if hasattr(val, "__len__") and len(val) == 2:
                                        print(f"    {obs_key}: x={float(val[0]):.4f}")
                            # Check JointLimitCBF values for joint 8 (RING abduction)
                            joint_keys = [k for k in observation if "Joint" in k]
                            if joint_keys:
                                print(f"    Joint-related obs keys: {joint_keys[:5]}")
                            for obs_key in observation:
                                if "JointLimitCBF" in obs_key and "_8" in obs_key:
                                    val = observation[obs_key]
                                    if hasattr(val, "__len__") and len(val) == 2:
                                        print(
                                            f"    {obs_key}: x={float(val[0]):.4f} (should be >0)"
                                        )
                    if not no_termination:
                        terminated = True
                    break

            if terminated:
                is_success = False
                if VERBOSE_GRID_SEARCH:
                    print(f"FAILED: Terminated due to contact loss at step {i}")
                break

            is_success = policy.is_success(
                observation, info, finger_to_move, target_p_PF_P, next_removable_finger
            )

            # Debug output only at end
            # if i % 50 == 0 and i > 0:
            #     print(f"  Step {i}: is_success = {is_success}")

            if is_success:
                # Stricter success criteria
                min_meaningful_steps = max(20, planner_config["max_num_steps"] * 0.05)
                if info["step_counter"] < min_meaningful_steps:
                    is_success = False
                    if VERBOSE_GRID_SEARCH:
                        print(
                            f"FAILED: Trivial solution (steps: {info['step_counter']}, min: {min_meaningful_steps})"
                        )
                    break

                # Validate finger movement on surface if enabled
                if planner_config.get("enable_movement_validation", True):
                    # Get current position and compare with stored initial position
                    p_CF_C_after = get_finger_position_in_object_frame(
                        env, observation, finger_to_move
                    )

                    # Calculate movement
                    movement_vector = p_CF_C_after - p_CF_C_before
                    movement_distance = np.linalg.norm(movement_vector)

                    # Check validation criteria
                    min_dist = planner_config.get("min_finger_movement_distance")
                    is_valid_movement = movement_distance >= min_dist

                    if not is_valid_movement:
                        if VERBOSE_GRID_SEARCH:
                            print(
                                f"FAILED: Insufficient movement {movement_distance * 1000:.1f}mm (min: {min_dist * 1000:.1f}mm)"
                            )
                        is_success = False
                        break

                # Check if there are movable fingers for next step
                next_observation = observation
                next_movable_fingers = compute_movable_fingers(
                    next_observation, planner_config
                )
                if len(next_movable_fingers) == 0:
                    if VERBOSE_GRID_SEARCH:
                        print("FAILED: No valid subsequent finger modes")
                    is_success = False
                    break
                # Final collision check at success state
                has_link_collision, collision_info = check_for_distal_middle_collisions(
                    env,
                    max_allowed_penetration=planner_config.get(
                        "distal_object_penetration_tolerance"
                    ),
                )
                if has_link_collision:
                    if VERBOSE_GRID_SEARCH:
                        print("FAILED: Final state collision:")
                        for coll in collision_info:
                            print(
                                f"  {coll['finger']} {coll['link']} link: penetration={coll['penetration'] * 1000:.2f}mm"
                            )
                    is_success = False
                    break

                print(
                    f"Successfully moved {finger_to_move.name} after {info['step_counter']} steps"
                )
                break

        # If we got here, we exhausted max_num_steps without success
        if not is_success and i == planner_config["max_num_steps"] - 1:
            if VERBOSE_GRID_SEARCH:
                print(
                    f"FAILED: Max steps ({planner_config['max_num_steps']}) reached without success"
                )

        # Compute the new state
        new_state = observation_to_state(observation)

        # Apply directional validation
        target_direction = planner_config["target_rotation_direction"]
        if is_success:
            validation_threshold = planner_config.get(
                "directional_validation_threshold"
            )
            is_valid_direction = validate_rotation_direction(
                starting_state, new_state, target_direction, validation_threshold
            )
            if not is_valid_direction:
                if VERBOSE_GRID_SEARCH:
                    print(
                        f"FAILED: Wrong rotation direction (target: {target_direction})"
                    )
                is_success = False

    except Exception:
        # Failed due to stuck optimization
        # Maintain shape consistency - don't squeeze
        # False means failure
        if store_debug_trajectory:
            return (
                (
                    starting_state
                    if starting_state.ndim == 2
                    else starting_state.reshape(-1, 1)
                ),
                False,
                debug_trajectory,
            )
        return (
            starting_state
            if starting_state.ndim == 2
            else starting_state.reshape(-1, 1)
        ), False

    # Store final state in debug trajectory
    if store_debug_trajectory:
        debug_trajectory["final_state"] = new_state.copy()
        debug_trajectory["success"] = is_success
        debug_trajectory["total_steps"] = len(debug_trajectory["timesteps"])

    # Maintain shape consistency - don't squeeze
    # is_success is True for success
    if store_debug_trajectory:
        return (
            new_state if new_state.ndim == 2 else new_state.reshape(-1, 1),
            is_success,
            debug_trajectory,
        )
    return new_state if new_state.ndim == 2 else new_state.reshape(-1, 1), is_success


class ObjectSurfaceGaitingGridPlanner:
    def __init__(
        self,
        planner_config: dict,
        policy_config: dict,
        render_mode: str = None,
        enable_plotting: bool = True,
        debug_trajectory_mode: str = "best-path",
        compare_debug_trajectories: bool = False,
        use_direct_qp: bool = False,
    ):
        """Create relevant environments and policies

        Args:
            debug_trajectory_mode: When to store debug trajectories:
                - "none": Don't store any trajectories (fastest)
                - "best-path": Store only for nodes in the best path (default)
                - "all": Store for all explored nodes (slowest, for debugging)
            compare_debug_trajectories: If True, compare stored trajectories with playback during simulation
        """
        self.planner_config = planner_config
        # Override max_num_steps for faster testing
        self.policy_config = policy_config
        self.debug_trajectory_mode = debug_trajectory_mode
        self.compare_debug_trajectories = compare_debug_trajectories
        # Create the environment and the policy
        self.render_mode = render_mode
        # Initialize timing for timestamps
        self.start_time = None
        # Enable/disable automatic plotting
        self.enable_plotting = enable_plotting
        self.use_direct_qp = use_direct_qp
        self.main_policy, self.main_env = (
            finger_lift_and_drop_policy.create_finger_lift_and_drop_policy_and_env(
                config=self.policy_config,
                render_mode=self.render_mode,
                planner_config=self.planner_config,
                use_direct_qp=self.use_direct_qp,
            )
        )
        # Initialize rotation leaders cache for biasing node selection
        self.rotation_leaders_cache = []
        self.progress_leaders_cache = []
        self.rotation_update_interval = 50  # Update rotation leaders every N nodes

        # Track existing nodes for intelligent sampling
        self.existing_nodes_cache = []

        # Worker management for parallel execution
        # Use 'spawn' context to avoid GPU/OpenGL state corruption from fork
        # This creates fresh Python interpreters without inheriting MuJoCo/OpenGL state
        self._mp_ctx = mp.get_context("spawn")
        self.workers = None
        self.workers_input_queue = None
        self.workers_output_queues = None
        self.num_output_shards = 0
        self.num_workers = 0
        self.is_done = self._mp_ctx.Value("b", False)
        self.is_done_lock = self._mp_ctx.Lock()

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load a saved grid search checkpoint from disk.

        Args:
            checkpoint_path: Path to the saved pickle file

        Returns:
            Tuple of (all_nodes, best_node, planner_config)
        """
        import dill

        print(f"Loading checkpoint from: {checkpoint_path}")
        with open(checkpoint_path, "rb") as f:
            data = dill.load(f)

        all_nodes = data["all_nodes"]
        best_node = data.get("best_node")
        planner_config = data.get("planner_config", {})

        # Find best node if not explicitly saved
        if best_node is None and all_nodes:
            # Find the best node by rotation progress
            best_rotation = 0
            best_node = all_nodes[0]
            for node in all_nodes:
                rotation = compute_cumulative_rotation_progress(
                    node,
                    target_direction=planner_config["target_rotation_direction"],
                )
                if rotation > best_rotation:
                    best_rotation = rotation
                    best_node = node

        print(f"Loaded {len(all_nodes)} nodes from checkpoint")
        print(f"Best rotation so far: {data.get('best_rotation', 0):.1f}°")
        print(f"Best path depth: {len(data.get('best_path', []))}")

        return all_nodes, best_node, planner_config

    def plan(
        self,
        object_R_W_target: np.ndarray,
        target_rotation_direction: str,
        initial_state: np.ndarray = None,
        max_node_count: int = 1000,
        save_interval: int = 10,
        save_name_prefix: str = None,
        num_workers: int = 1,
        resume_from_checkpoint: str = None,
    ):
        """
        Plan a path to the desired object pose using depth-first grid search.

        Args:
            object_R_W_target: Target object rotation (not used in current implementation)
            initial_state: Starting state. If None, uses current simulation state
            max_node_count: Maximum number of nodes to explore
            save_interval: Save results every N nodes
            save_name_prefix: Prefix for saved files
            num_workers: Number of parallel workers
            target_rotation_direction: "clockwise" or "counterclockwise"
            resume_from_checkpoint: Path to checkpoint file to resume from
        """
        p_C_step_direction_grid = self._generate_step_direction_grid(
            target_rotation_direction
        )
        # Validate rotation direction
        valid_directions = ["clockwise", "counterclockwise"]
        if target_rotation_direction not in valid_directions:
            raise ValueError(
                f"Invalid target_rotation_direction: {target_rotation_direction}. "
                f"Must be one of {valid_directions}"
            )

        # Update planner config with target direction
        self.planner_config["target_rotation_direction"] = target_rotation_direction

        # Initialize timing
        self.start_time = time.time()

        print(f"Planning with target rotation direction: {target_rotation_direction}")
        print(f"Max nodes: {max_node_count}, Save interval: {save_interval}")

        # Create workers if needed
        if num_workers > 1:
            assert not self.policy_config["hardware"]["enabled"], (
                "Hardware should not be enabled with multiple workers"
            )
            self._create_workers(num_workers)

        # Handle resume from checkpoint
        if resume_from_checkpoint:
            all_nodes, best_node, saved_config = self.load_checkpoint(
                resume_from_checkpoint
            )

            # Update planner config from saved state if available
            if saved_config and "target_rotation_direction" in saved_config:
                # Override direction from checkpoint if it exists
                saved_direction = saved_config["target_rotation_direction"]
                if saved_direction != target_rotation_direction:
                    print(
                        f"Warning: Overriding target_rotation_direction from '{target_rotation_direction}' to '{saved_direction}' (from checkpoint)"
                    )
                    target_rotation_direction = saved_direction
                    self.planner_config["target_rotation_direction"] = (
                        target_rotation_direction
                    )
                    # Regenerate grid with correct direction
                    p_C_step_direction_grid = self._generate_step_direction_grid(
                        target_rotation_direction
                    )

            # Use the initial state from the root node
            root_node = all_nodes[0] if all_nodes else None
            initial_state = root_node.state if root_node else initial_state
            best_rotation = compute_cumulative_rotation_progress(
                best_node,
                target_direction=self.planner_config["target_rotation_direction"],
            )

            print(f"Resuming from checkpoint with {len(all_nodes)} existing nodes")
            print(f"Current best rotation: {best_rotation:.1f}°")
        else:
            # Get initial state if not provided
            if initial_state is None:
                observation, _ = self.main_env.reset()
                initial_state = observation_to_state(observation)

            # Initialize search
            root_node = GridNode(state=initial_state)
            all_nodes = [root_node]
            best_node = root_node
            best_rotation = 0.0

        # Initialize priority queue
        import heapq

        # Get sorting strategy from config (default to "min_tilt" for backward compatibility)
        sort_strategy = self.planner_config.get("exploration_sort_strategy")

        if resume_from_checkpoint:
            # Rebuild priority queue from unexplored nodes
            priority_queue = []

            # Find all nodes that haven't been fully explored
            for node in all_nodes:
                if not node.fully_explored:
                    # Compute priority based on strategy
                    if sort_strategy == "max_yaw":
                        # Use direction-aware rotation progress
                        target_dir = self.planner_config["target_rotation_direction"]
                        priority = -compute_cumulative_rotation_progress(
                            node, target_direction=target_dir
                        )
                    else:  # "min_tilt"
                        priority = compute_object_tilt(node)

                    heapq.heappush(
                        priority_queue, (-node.depth, priority, id(node), node)
                    )

            print(f"Rebuilt priority queue with {len(priority_queue)} unexplored nodes")
            print(f"Using exploration sort strategy: {sort_strategy}")
        else:
            # Compute initial priority value based on strategy
            if sort_strategy == "max_yaw":
                # For max yaw, use negative rotation progress for min-heap (we want maximum progress)
                target_dir = self.planner_config["target_rotation_direction"]
                initial_priority = -compute_cumulative_rotation_progress(
                    root_node, target_direction=target_dir
                )
                priority_name = "yaw progress"
                priority_display = f"{-initial_priority:.1f}°"
            else:  # "min_tilt" (default)
                # For min tilt, use positive tilt for min-heap (we want minimum tilt)
                initial_priority = compute_object_tilt(root_node)
                priority_name = "tilt"
                priority_display = f"{initial_priority:.1f}°"

            # Priority queue: (depth, priority_value, node_id, node)
            priority_queue = [
                (-root_node.depth, initial_priority, id(root_node), root_node)
            ]
            heapq.heapify(priority_queue)
            print(
                f"Starting with root node, depth={root_node.depth}, {priority_name}={priority_display}"
            )
            print(f"Using exploration sort strategy: {sort_strategy}")

        # Determine hand side from policy configuration
        hand_side = self.policy_config["hand"]["hand_orientation"]

        # Define finger order based on hand side and rotation direction
        # For right hand: clockwise = RING->MIDDLE->INDEX->THUMB, counterclockwise = INDEX->MIDDLE->RING->THUMB
        # For left hand: clockwise = RING->MIDDLE->INDEX->THUMB, counterclockwise = INDEX->MIDDLE->RING->THUMB
        if hand_side == "right":
            if target_rotation_direction == "counterclockwise":
                finger_order = [
                    FINGERS.INDEX,
                    FINGERS.MIDDLE,
                    FINGERS.RING,
                    FINGERS.THUMB,
                ]
            else:  # clockwise
                finger_order = [
                    FINGERS.RING,
                    FINGERS.MIDDLE,
                    FINGERS.INDEX,
                    FINGERS.THUMB,
                ]
        else:  # left hand
            if target_rotation_direction == "counterclockwise":
                finger_order = [
                    FINGERS.INDEX,
                    FINGERS.MIDDLE,
                    FINGERS.RING,
                    FINGERS.THUMB,
                ]
            else:  # clockwise
                finger_order = [
                    FINGERS.RING,
                    FINGERS.MIDDLE,
                    FINGERS.INDEX,
                    FINGERS.THUMB,
                ]

        print(
            f"Using finger order for {hand_side} hand, {target_rotation_direction} rotation: "
            f"{[f.name for f in finger_order]}"
        )

        # Check initially movable fingers and adjust finger order start point
        initial_observation, _ = set_simulation_to_state(
            self.main_env, self.main_policy, initial_state
        )
        initial_movable_fingers = compute_movable_fingers(
            initial_observation, self.planner_config
        )

        # Find the first movable finger in our preferred order
        starting_finger_idx = 0
        if initial_movable_fingers:
            print(
                f"Initially movable fingers: {[f.name for f in initial_movable_fingers]}"
            )
            for idx, finger in enumerate(finger_order):
                if finger in initial_movable_fingers:
                    starting_finger_idx = idx
                    print(f"Starting with {finger.name} (index {idx} in cyclic order)")
                    break

        # Statistics
        nodes_expanded = 0
        nodes_failed = 0

        # For parallel execution
        if num_workers > 1:
            pending_tasks = {}  # task_id -> task_info
            completed_nodes = {}  # node_id -> list of children
            task_counter = 0

        # Set save counter based on whether we're resuming
        if resume_from_checkpoint:
            # Calculate save counter based on current node count
            save_counter = len(all_nodes) // save_interval + 1
        else:
            save_counter = 1
        # Main search loop - best-first search by rotation progress
        while priority_queue and len(all_nodes) < max_node_count:
            if num_workers > 1:
                # Parallel execution - continuous streaming approach
                # Keep workers constantly fed with tasks from highest priority nodes
                target_pending_tasks = (
                    num_workers * 2
                )  # Buffer to avoid worker starvation
                max_tilt_degrees = self.planner_config.get("max_object_tilt_degrees")

                # Helper function to expand a node and submit its tasks
                def expand_node_and_submit_tasks(node):
                    nonlocal nodes_expanded, task_counter

                    nodes_expanded += 1
                    next_removable_finger_idx = (
                        starting_finger_idx + node.depth
                    ) % len(finger_order)
                    next_removable_finger = finger_order[next_removable_finger_idx]

                    # Set simulation to current state and check force closure
                    observation, _ = set_simulation_to_state(
                        self.main_env, self.main_policy, node.state
                    )
                    movable_fingers = compute_movable_fingers(
                        observation, self.planner_config
                    )

                    # Find candidate fingers to move
                    candidate_fingers = [
                        f for f in movable_fingers if f != node.finger_moved
                    ]

                    # Filter candidates based on finger move range constraint
                    max_finger_move_count_difference = self.planner_config.get(
                        "max_finger_move_count_difference", float("inf")
                    )
                    if max_finger_move_count_difference < float("inf"):
                        valid_candidates = []
                        for finger in candidate_fingers:
                            if check_finger_move_range(
                                node, finger, max_finger_move_count_difference
                            ):
                                valid_candidates.append(finger)
                        candidate_fingers = valid_candidates

                    if not candidate_fingers:
                        node.fully_explored = True
                        return 0  # No tasks submitted

                    node_id = id(node)
                    completed_nodes[node_id] = {
                        "node": node,
                        "pending_count": 0,
                        "children_added": False,
                    }

                    tasks_submitted = 0
                    for candidate_finger in candidate_fingers:
                        for i, direction in enumerate(p_C_step_direction_grid):
                            task_id = f"task_{task_counter}"
                            task_counter += 1
                            tasks_submitted += 1
                            completed_nodes[node_id]["pending_count"] += 1

                            pending_tasks[task_id] = {
                                "node": node,
                                "node_id": node_id,
                                "finger": candidate_finger,
                                "direction": direction,
                                "direction_idx": i,
                                "removable_finger": next_removable_finger,
                            }

                            # Submit to worker queue (blocking put)
                            try:
                                self.workers_input_queue.put(
                                    (
                                        task_id,
                                        node.state,
                                        candidate_finger,
                                        direction,
                                        next_removable_finger,
                                    ),
                                    timeout=5.0,
                                )
                            except Exception as e:
                                print(
                                    f"ERROR: Failed to submit task {task_id}: {type(e).__name__}: {e}",
                                    flush=True,
                                )
                                # Remove from pending since we failed to submit
                                del pending_tasks[task_id]
                                tasks_submitted -= 1
                                break

                    return tasks_submitted

                # Main streaming loop - continues until queue empty AND no pending tasks
                stall_count = 0
                loop_iteration = 0
                while (priority_queue or pending_tasks) and len(
                    all_nodes
                ) < max_node_count:
                    loop_iteration += 1
                    # Step 1: Submit new tasks if below target and nodes available
                    while len(pending_tasks) < target_pending_tasks and priority_queue:
                        depth, tilt, _, node = heapq.heappop(priority_queue)
                        rotation = compute_cumulative_rotation_progress(
                            node,
                            target_direction=self.planner_config[
                                "target_rotation_direction"
                            ],
                        )
                        print(
                            f"Processing node at depth {-depth}, yaw {rotation:.1f} (rotation {rotation:.1f})",
                            flush=True,
                        )
                        expand_node_and_submit_tasks(node)

                    # Step 2: Process available results from all sharded queues
                    # Use non-blocking get_nowait() for efficiency, only sleep when truly idle
                    results_processed = 0
                    any_results = True
                    while any_results:
                        any_results = False
                        for shard_idx in range(self.num_output_shards):
                            try:
                                result = self.workers_output_queues[
                                    shard_idx
                                ].get_nowait()
                                any_results = True
                            except queue.Empty:
                                continue  # Try next shard
                            except Exception as e:
                                print(
                                    f"ERROR: Unexpected exception getting result from shard {shard_idx}: {type(e).__name__}: {e}",
                                    flush=True,
                                )
                                continue

                            # Parse result
                            if len(result) == 5:
                                task_id, _, new_state, success, debug_trajectory = (
                                    result
                                )
                            else:
                                task_id, _, new_state, success = result
                                debug_trajectory = None

                            if task_id not in pending_tasks:
                                continue

                            task_info = pending_tasks[task_id]
                            node_id = task_info["node_id"]
                            results_processed += 1

                            # Decrement pending count for this node
                            if node_id in completed_nodes:
                                completed_nodes[node_id]["pending_count"] -= 1

                            if success:
                                # Create child node
                                child_node = GridNode(
                                    state=new_state,
                                    parent=task_info["node"],
                                    finger_moved=task_info["finger"],
                                    action=task_info["direction"],
                                    next_removable_finger=task_info["removable_finger"],
                                    debug_trajectory=debug_trajectory,
                                )

                                # Filter by tilt and add to queue IMMEDIATELY
                                child_tilt = compute_object_tilt(child_node)
                                if child_tilt <= max_tilt_degrees:
                                    # Compute priority
                                    if sort_strategy == "max_yaw":
                                        target_dir = self.planner_config[
                                            "target_rotation_direction"
                                        ]
                                        child_priority = (
                                            -compute_cumulative_rotation_progress(
                                                child_node, target_direction=target_dir
                                            )
                                        )
                                    else:
                                        child_priority = child_tilt

                                    # Add to priority queue immediately
                                    heapq.heappush(
                                        priority_queue,
                                        (
                                            -child_node.depth,
                                            child_priority,
                                            id(child_node),
                                            child_node,
                                        ),
                                    )
                                    all_nodes.append(child_node)

                                    # Track best node
                                    rotation = compute_cumulative_rotation_progress(
                                        child_node,
                                        target_direction=self.planner_config[
                                            "target_rotation_direction"
                                        ],
                                    )
                                    if rotation > best_rotation:
                                        best_rotation = rotation
                                        best_node = child_node
                                        yaw = compute_object_yaw(child_node)
                                        print(
                                            f"New best node found: yaw={yaw:.1f}, tilt={child_tilt:.1f}, depth={child_node.depth}",
                                            flush=True,
                                        )
                            else:
                                nodes_failed += 1

                            del pending_tasks[task_id]

                            # Mark node as fully explored when all its tasks complete
                            if (
                                node_id in completed_nodes
                                and completed_nodes[node_id]["pending_count"] == 0
                            ):
                                completed_nodes[node_id]["node"].fully_explored = True
                                del completed_nodes[node_id]

                    # Step 3: Save checkpoints periodically
                    if (
                        save_name_prefix
                        and len(all_nodes) > save_interval * save_counter
                    ):
                        save_counter += 1
                        print(f"Saving at node count: {len(all_nodes)}")
                        print(
                            f"Pending tasks: {len(pending_tasks)}, Queue size: {len(priority_queue)}"
                        )
                        self._save_intermediate_results(
                            all_nodes, best_node, save_name_prefix, len(all_nodes)
                        )

                    # Step 4: Track stalls and sleep only when idle to avoid CPU spinning
                    if results_processed == 0 and len(pending_tasks) > 0:
                        stall_count += 1
                        # Sleep briefly to avoid CPU spinning when no results available
                        time.sleep(0.01)
                    else:
                        stall_count = 0

            else:
                # Sequential execution with NEW STRATEGY - depth-first, then priority-based search
                depth, priority_value, _, current_node = heapq.heappop(priority_queue)
                rotation = compute_cumulative_rotation_progress(
                    current_node,
                    target_direction=self.planner_config["target_rotation_direction"],
                )
                tilt = compute_object_tilt(current_node)
                # Display correct metric based on strategy
                if sort_strategy == "max_yaw":
                    # priority_value contains negative yaw
                    priority_display = f"yaw {rotation:.1f}°"
                    other_display = f"tilt {tilt:.1f}°"
                else:
                    priority_display = f"tilt {tilt:.1f}°"
                    other_display = f"yaw {rotation:.1f}°"
                print(
                    f"Processing node at depth {depth}, {priority_display} ({other_display})"
                )
                nodes_expanded += 1

                # Artificially require a finger to be liftable, this ensures all fingers
                # are explored.
                next_removable_finger_idx = (
                    starting_finger_idx + current_node.depth
                ) % len(finger_order)
                next_removable_finger = finger_order[next_removable_finger_idx]

                # Set simulation to current state and check force closure
                observation, _ = set_simulation_to_state(
                    self.main_env, self.main_policy, current_node.state
                )
                movable_fingers = compute_movable_fingers(
                    observation, self.planner_config
                )

                # Find candidate fingers to move (all fingers except the liftable one)
                candidate_fingers = [
                    f for f in movable_fingers if f != current_node.finger_moved
                ]

                # Filter candidates based on finger move range constraint
                max_finger_move_count_difference = self.planner_config.get(
                    "max_finger_move_count_difference"
                )
                valid_candidates = []
                for finger in candidate_fingers:
                    if check_finger_move_range(
                        current_node, finger, max_finger_move_count_difference
                    ):
                        valid_candidates.append(finger)
                    else:
                        current_counts = current_node.finger_move_counts
                        print(
                            f"Skipping {finger.name} due to range constraint. Current counts: {[(f.name, c) for f, c in current_counts.items() if c > 0]}, max range: {max_finger_move_count_difference}"
                        )
                candidate_fingers = valid_candidates

                if not candidate_fingers:
                    print(
                        f"No candidate fingers to move at depth {current_node.depth}. "
                        f"Next liftable: {next_removable_finger.name}, "
                        f"Movable: {[f.name for f in movable_fingers]}"
                    )
                    # Mark as fully explored since we have no valid moves
                    current_node.fully_explored = True
                    continue

                # Try all candidate fingers with all directions
                successful_children = []
                total_directions_tried = 0

                # Optionally score and reorder directions based on finger spacing
                use_spacing_scoring = self.planner_config.get(
                    "use_spacing_scoring", False
                )

                for candidate_finger in candidate_fingers:
                    directions_to_try = p_C_step_direction_grid

                    # Score and reorder directions if enabled
                    if use_spacing_scoring:
                        scored_directions = []
                        for direction in p_C_step_direction_grid:
                            spacing_score = score_direction_for_spacing(
                                candidate_finger,
                                direction,
                                observation,
                                self.planner_config,
                            )
                            scored_directions.append((spacing_score, direction))

                        # Sort by score (highest first) to try better spacing directions first
                        scored_directions.sort(key=lambda x: x[0], reverse=True)
                        directions_to_try = [d for _, d in scored_directions]

                    for direction in directions_to_try:
                        total_directions_tried += 1
                        # Always store debug trajectories in memory for all nodes
                        # This ensures the best path will have trajectories available
                        # even if the best path changes during exploration
                        new_state, success, debug_trajectory = forward_dynamics_sim(
                            self.main_env,
                            self.main_policy,
                            self.planner_config,
                            current_node.state,
                            candidate_finger,
                            direction,
                            next_removable_finger,
                            store_debug_trajectory=True,
                        )

                        if success:
                            child_node = GridNode(
                                state=new_state,
                                parent=current_node,
                                finger_moved=candidate_finger,
                                action=direction,
                                next_removable_finger=next_removable_finger,
                                debug_trajectory=debug_trajectory,
                            )
                            successful_children.append(child_node)
                        else:
                            nodes_failed += 1

                # Mark node as fully explored after all directions and candidates have been tried
                expected_total_directions = len(p_C_step_direction_grid) * len(
                    candidate_fingers
                )
                if total_directions_tried == expected_total_directions:
                    current_node.fully_explored = True

                # Filter children by tilt angle and add to priority queue
                max_tilt_degrees = self.planner_config.get("max_object_tilt_degrees")
                filtered_children = []
                tilt_rejected_count = 0

                for child in successful_children:
                    child_tilt = compute_object_tilt(child)
                    if child_tilt <= max_tilt_degrees:
                        filtered_children.append(child)
                    else:
                        tilt_rejected_count += 1

                if tilt_rejected_count > 0:
                    print(
                        f"Rejected {tilt_rejected_count} nodes due to excessive tilt (>{max_tilt_degrees:.1f}°)"
                    )

                print(
                    f"Found {len(filtered_children)} valid children from {len(candidate_fingers)} candidate fingers "
                    f"(after tilt filtering)"
                )

                # Add filtered children to priority queue
                for child in filtered_children:
                    # Compute priority value based on strategy
                    if sort_strategy == "max_yaw":
                        # For max yaw, use negative rotation progress for min-heap
                        target_dir = self.planner_config["target_rotation_direction"]
                        child_priority = -compute_cumulative_rotation_progress(
                            child, target_direction=target_dir
                        )
                    else:  # "min_tilt"
                        # For min tilt, use positive tilt for min-heap
                        child_priority = compute_object_tilt(child)

                    rotation = compute_cumulative_rotation_progress(
                        child,
                        target_direction=self.planner_config[
                            "target_rotation_direction"
                        ],
                    )

                    # Use (depth, priority) for min-heap behavior
                    heapq.heappush(
                        priority_queue, (-child.depth, child_priority, id(child), child)
                    )
                    all_nodes.append(child)

                    # Track best node by rotation progress
                    if rotation > best_rotation:
                        best_rotation = rotation
                        best_node = child
                        # Display appropriate metric in log
                        yaw = compute_object_yaw(child)
                        tilt = compute_object_tilt(child)
                        print(
                            f"New best node found: yaw={yaw:.1f}°, tilt={tilt:.1f}°, depth={child.depth}"
                        )

            # Progress report
            if len(all_nodes) % 10 == 0:
                # Show top nodes in queue for debugging
                if priority_queue:
                    # Already sorted by (depth, priority)
                    top_queue_info = sorted(priority_queue[:5])
                    if sort_strategy == "max_yaw":
                        # For max yaw, convert negative values back to positive for display
                        top_depths_priorities = [
                            (d, f"{-p:.1f}°") for d, p, _, _ in top_queue_info
                        ]
                        metric_name = "yaw"
                    else:
                        top_depths_priorities = [
                            (d, f"{p:.1f}°") for d, p, _, _ in top_queue_info
                        ]
                        metric_name = "tilt"
                    print(
                        f"Nodes: {len(all_nodes)}, Queue: {len(priority_queue)}, "
                        f"Best rotation: {best_rotation:.1f}°, "
                        f"Top queue (depth, {metric_name}): {top_depths_priorities}, "
                        f"Success rate: {(len(all_nodes) - nodes_failed) / nodes_expanded:.2%}"
                    )
                else:
                    print(
                        f"Nodes: {len(all_nodes)}, Queue: empty, "
                        f"Best rotation: {best_rotation:.1f}°, "
                        f"Success rate: {(len(all_nodes) - nodes_failed) / nodes_expanded:.2%}"
                    )

        # Final report
        print("\nSearch complete!")
        print(f"Total nodes explored: {len(all_nodes)}")
        print(f"Best rotation achieved: {best_rotation:.1f}°")
        print(f"Best path length: {best_node.depth}")

        # Save final results
        if save_name_prefix:
            self._save_intermediate_results(
                all_nodes, best_node, save_name_prefix, f"final-{len(all_nodes)}"
            )

        # Terminate workers if they were created
        if self.num_workers > 1:
            self._terminate_workers()

        return all_nodes, best_node

    def _check_best_path_debug_trajectories(self, best_node):
        """Check debug trajectory availability for nodes in the best path"""
        # Collect nodes from best path
        path_nodes = []
        current = best_node
        while current is not None:
            path_nodes.append(current)
            current = current.parent

        # Reverse to go from root to leaf
        path_nodes.reverse()

        # Count how many transitions have debug trajectories
        transitions_with_debug = 0
        transitions_total = 0
        missing_transitions = []

        # Skip root node (no parent, no transition)
        for i in range(1, len(path_nodes)):
            node = path_nodes[i]

            # Only count transitions with finger moves (some transitions might not involve moves)
            if node.finger_moved is not None:
                transitions_total += 1
                if node.debug_trajectory is not None:
                    transitions_with_debug += 1
                else:
                    missing_transitions.append(i)

        # Report status
        if transitions_with_debug < transitions_total:
            print(
                f"Warning: Best path has {transitions_with_debug}/{transitions_total} debug trajectories"
            )
            if missing_transitions:
                print(
                    f"  Missing trajectories for transitions at positions: {missing_transitions}"
                )
            print(
                "  Note: These trajectories were not stored during initial exploration"
            )
            print(
                "  Consider rerunning with --debug_trajectories all to ensure all trajectories are captured"
            )
        else:
            print(f"Best path has all {transitions_total} debug trajectories available")

    def simulate_from_node_sequence(
        self,
        actions,
        local_controllers,
        expected_path_states,
        next_removable_fingers,
        no_termination=False,
        debug_trajectories=None,
    ):
        """
        Takes in the lists returned by rrt.backtrack_actions.
        If node_nominal_states is provided, resets to each node's nominal state before executing the action.
        If next_removable_fingers is provided, uses them for policy decisions.

        Args:
            actions: List of actions to execute
            local_controllers: List of controller functions
            expected_path_states: List of nominal states for each node
            next_removable_fingers: List of fingers that should be removable next
            no_termination: If True, prevents early termination during simulation (useful for playback)
        """
        # Debug print to verify flag is set
        if debug_trajectories is not None:
            debug_count = sum(1 for dt in debug_trajectories if dt is not None)
            print(
                f"DEBUG: simulate_from_node_sequence called with {debug_count} debug trajectories"
            )
            print(
                f"DEBUG: self.compare_debug_trajectories flag = {self.compare_debug_trajectories}"
            )
        print("=== Starting simulate_from_node_sequence (with state reset) ===")
        print(f"Initial state: {expected_path_states[0]}")
        assert (
            len(actions)
            == len(local_controllers)
            == len(next_removable_fingers)
            == len(expected_path_states) - 1
        )

        # Initialize starting_state to track the current state through iterations
        starting_state = expected_path_states[0]
        expected_path_states[-1]
        for idx, (action, local_controller, next_removable_finger) in enumerate(
            zip(actions, local_controllers, next_removable_fingers)
        ):
            finger_to_move = local_controller()[1]

            print(f"Moving finger: {finger_to_move}")
            print(f"Next finger to move: {next_removable_finger}")
            print(f"Action: {action}")

            # Calculate and print object rotation and tilt before action
            qpos_before = state_to_qpos(starting_state)
            object_quat_before = qpos_before.flatten()[3:7]

            # Calculate tilt angle (deviation from upright)
            # Convert quaternion to rotation matrix using scipy
            # scipy expects quaternion in xyzw order, MuJoCo uses wxyz
            quat_xyzw_before = np.array(
                [
                    object_quat_before[1],
                    object_quat_before[2],
                    object_quat_before[3],
                    object_quat_before[0],
                ]
            )
            from scipy.spatial.transform import Rotation as R

            rotation_before = R.from_quat(quat_xyzw_before)
            R_before = rotation_before.as_matrix()
            # Third column is z-axis in world frame
            z_axis_before = R_before[:, 2]
            tilt_angle_before = np.arccos(np.clip(z_axis_before[2], -1.0, 1.0))
            tilt_degrees_before = np.degrees(tilt_angle_before)

            # Calculate cumulative rotation from initial state
            # We're at node idx, about to execute action to go to node idx+1
            # Compute rotation from initial state (node 0) to current state
            if idx == 0:
                # At the initial state
                yaw_degrees_before = 0.0
            else:
                # Accumulate rotations along the expected path up to current node
                cumulative_rotation = 0.0
                for i in range(1, idx + 1):
                    prev_state = expected_path_states[i - 1]
                    curr_state = expected_path_states[i]
                    incremental_rot = compute_rotation_between_states(
                        prev_state, curr_state
                    )
                    cumulative_rotation += incremental_rot

                # Add any deviation from expected state to actual current state
                # (starting_state might differ slightly from expected_path_states[idx] due to simulation)
                deviation_rotation = compute_rotation_between_states(
                    expected_path_states[idx], starting_state
                )
                yaw_degrees_before = cumulative_rotation + deviation_rotation

            print(
                f"Object state before action - Rotation (yaw): {yaw_degrees_before:.1f}°, Tilt: {tilt_degrees_before:.1f}°"
            )
            print(f"Current state before action: {starting_state.squeeze()}")

            # # Set simulation to current starting state
            # set_simulation_to_state(
            # self.main_env, self.main_policy, starting_state, impedance_grasp_stabilization=self.policy_config.get("hardware", {}))

            # Actual run with optional debug trajectory capture
            if (
                self.compare_debug_trajectories
                and debug_trajectories
                and idx < len(debug_trajectories)
            ):
                # Run with debug trajectory capture for comparison
                simulated_state, success, current_debug_trajectory = (
                    forward_dynamics_sim(
                        self.main_env,
                        self.main_policy,
                        self.planner_config,
                        starting_state,
                        finger_to_move,
                        action,  # p_O_step_direction,
                        next_removable_finger,
                        no_termination=no_termination,  # Use provided flag for termination control
                        impedance_grasp_stabilization=self.policy_config.get(
                            "hardware", {}
                        ),
                        store_debug_trajectory=True,
                    )
                )

                # Compare trajectories
                stored_trajectory = debug_trajectories[idx]
                if stored_trajectory is not None:
                    print(
                        f"\n=== Comparing debug trajectories for transition {idx} ==="
                    )
                    self._compare_debug_trajectories(
                        stored_trajectory, current_debug_trajectory
                    )
            else:
                # Normal run without debug trajectory
                (simulated_state, success) = forward_dynamics_sim(
                    self.main_env,
                    self.main_policy,
                    self.planner_config,
                    starting_state,
                    finger_to_move,
                    action,  # p_O_step_direction,
                    next_removable_finger,
                    no_termination=no_termination,  # Use provided flag for termination control
                    impedance_grasp_stabilization=self.policy_config.get(
                        "hardware", {}
                    ),
                )
            assert success, "Simulation failed"

            # Calculate and print object rotation and tilt after action
            qpos_after = state_to_qpos(simulated_state)
            object_quat_after = qpos_after.flatten()[3:7]

            # Convert quaternion to rotation matrix using scipy
            quat_xyzw_after = np.array(
                [
                    object_quat_after[1],
                    object_quat_after[2],
                    object_quat_after[3],
                    object_quat_after[0],
                ]
            )
            rotation_after = R.from_quat(quat_xyzw_after)
            R_after = rotation_after.as_matrix()
            # Third column is z-axis in world frame
            z_axis_after = R_after[:, 2]
            tilt_angle_after = np.arccos(np.clip(z_axis_after[2], -1.0, 1.0))
            tilt_degrees_after = np.degrees(tilt_angle_after)

            # Calculate cumulative rotation from initial state
            # Use the before rotation plus the incremental change
            incremental_rotation = compute_rotation_between_states(
                starting_state, simulated_state
            )
            yaw_degrees_after = yaw_degrees_before + incremental_rotation

            print(
                f"Object state after action - Rotation (yaw): {yaw_degrees_after:.1f}°, Tilt: {tilt_degrees_after:.1f}°"
            )
            print(
                f"Rotation change: {yaw_degrees_after - yaw_degrees_before:.1f}°, Tilt change: {tilt_degrees_after - tilt_degrees_before:.1f}°"
            )
            print(f"Simulated state after action: {simulated_state.squeeze()}")

            # Compare with nominal node state if provided
            expected_state = expected_path_states[idx + 1]
            state_diff = simulated_state.squeeze() - expected_state.squeeze()
            state_diff_norm = np.linalg.norm(state_diff)
            print(f"Expected state (node {idx + 1}): {expected_state.squeeze()}")
            print(f"State difference (sim - expected): {state_diff}")
            print(f"State difference norm: {state_diff_norm}")

            # Debug: Check if this follows the odd/even pattern
            if (idx + 1) % 2 == 1:  # Target is odd node
                if state_diff_norm < 1e-10:
                    print(f"  ✓ ODD node {idx + 1}: diff=0 as expected")
                else:
                    print(
                        f"  ✗ ODD node {idx + 1}: diff={state_diff_norm:.6f} (should be 0!)"
                    )
            else:  # Target is even node
                if state_diff_norm > 1e-10:
                    print(f"  ✓ EVEN node {idx + 1}: diff>0 as expected")
                else:
                    print(f"  ✗ EVEN node {idx + 1}: diff=0 (should be >0!)")

            # Reset to the expected state for the next edge
            starting_state = expected_path_states[idx + 1]

        print("\n=== Simulation complete ===")

    def _compare_debug_trajectories(self, stored_trajectory, current_trajectory):
        """Compare stored and current debug trajectories to identify differences."""
        print("\nDebug Trajectory Comparison:")
        print("-" * 60)

        # Compare starting states
        stored_start = stored_trajectory.get("starting_state")
        current_start = current_trajectory.get("starting_state")
        if stored_start is not None and current_start is not None:
            start_diff = np.linalg.norm(stored_start - current_start)
            print(f"Starting state difference: {start_diff:.8f}")
            if start_diff > 1e-10:
                print("  WARNING: Starting states differ!")

        # Compare timesteps
        stored_timesteps = stored_trajectory.get("timesteps", [])
        current_timesteps = current_trajectory.get("timesteps", [])

        print(f"Stored timesteps: {len(stored_timesteps)}")
        print(f"Current timesteps: {len(current_timesteps)}")

        # Compare each timestep
        for i in range(min(len(stored_timesteps), len(current_timesteps))):
            stored_ts = stored_timesteps[i]
            current_ts = current_timesteps[i]

            # Compare observations before
            stored_obs_before = stored_ts.get("observation_before", {})
            current_obs_before = current_ts.get("observation_before", {})
            stored_ts.get("actions", {})
            current_ts.get("actions", {})

            # Check key observations - look for keys that contain these patterns
            patterns_to_check = stored_obs_before.keys()
            for pattern in patterns_to_check:
                matching_keys = [k for k in stored_obs_before.keys() if pattern in k]
                for key in matching_keys:
                    if key in current_obs_before:
                        # Handle tuple format (value, gradient) from stored observations
                        stored_val = stored_obs_before[key]
                        if isinstance(stored_val, tuple):
                            # Extract just the value
                            stored_val = stored_val[0]
                        stored_val = np.array(stored_val)

                        current_val = current_obs_before[key]
                        if isinstance(current_val, tuple):
                            # Extract just the value
                            current_val = current_val[0]
                        current_val = np.array(current_val)
                        diff = np.linalg.norm(stored_val - current_val)
                        if diff > 1e-8:
                            print(f"  Timestep {i}, {key} before: diff={diff:.8f}")
                            if (
                                "FingerPlaneActionTask" in key or "Sigma" in key
                            ) and diff > 1e-6:
                                # Show first few values for debugging
                                print(f"    Stored: {stored_val.flatten()[:8]}")
                                print(f"    Current: {current_val.flatten()[:8]}")

            # Compare actions
            stored_actions = stored_ts.get("actions", {})
            current_actions = current_ts.get("actions", {})
            if isinstance(stored_actions, dict) and isinstance(current_actions, dict):
                for key in stored_actions:
                    if key in current_actions and key != "w_dict":  # Skip nested dicts
                        stored_val = stored_actions[key]
                        current_val = current_actions[key]
                        # Already numpy arrays, no need to convert
                        if hasattr(stored_val, "shape") and hasattr(
                            current_val, "shape"
                        ):
                            diff = np.linalg.norm(stored_val - current_val)
                            if diff > 1e-8:
                                print(f"  Timestep {i}, action {key}: diff={diff:.8f}")
                                # Show the actual action values for debugging
                                if diff > 1e-6:
                                    print(
                                        f"    Stored action: {stored_val.flatten()[:10]}"
                                    )
                                    print(
                                        f"    Current action: {current_val.flatten()[:10]}"
                                    )

        # Compare final states
        stored_final = stored_trajectory.get("final_state")
        current_final = current_trajectory.get("final_state")
        if stored_final is not None and current_final is not None:
            final_diff = np.linalg.norm(stored_final - current_final)
            print(f"Final state difference: {final_diff:.8f}")
            if final_diff > 1e-6:
                print("  WARNING: Final states differ significantly!")

    def _generate_step_direction_grid(
        self, target_rotation_direction: str
    ) -> List[np.ndarray]:
        """Generate a grid of step directions in the object frame for consistent finger movements.

        The step directions are in the object frame, where:
        - +X is the primary tangential direction for counterclockwise rotation
        - -X is the primary tangential direction for clockwise rotation
        - Y directions provide additional angular coverage
        - Additional spacing-aware directions help maintain finger spread
        """
        grid = []

        # Get configuration parameters
        # Make a copy to avoid modifying original
        tangent_moves = self.planner_config.get("tangent_moves").copy()

        # Determine direction multiplier based on target rotation
        direction_multiplier = -1 if target_rotation_direction == "clockwise" else 1

        min_aperture_angle = self.planner_config.get("min_aperture_angle")
        max_aperture_angle = self.planner_config.get("max_aperture_angle")
        # 2*n + 1 angles will be added (plus,minus,zero)
        num_angles = self.planner_config.get("num_aperture_angles") // 2 + 1

        # Reverse to try larger moves first
        tangent_moves.reverse()

        # Generate angles
        aperture_angles = np.linspace(
            min_aperture_angle, max_aperture_angle, num_angles
        )

        # Create grid of directions
        for magnitude in tangent_moves:
            # Add pure X-direction moves (primary tangential direction)
            direction = np.array([magnitude * direction_multiplier, 0.0, 0.0])
            grid.append(direction)

        for magnitude in [tangent_moves[-1]]:
            for angle in aperture_angles:
                # Create direction in object frame
                # Using object XY as the tangent plane
                direction = np.array(
                    [
                        magnitude * direction_multiplier * np.cos(angle),
                        magnitude * np.sin(angle),
                        0.0,
                    ]
                )
                grid.append(direction)

                # Also add negative Y direction for symmetric exploration
                direction_neg_y = np.array(
                    [
                        magnitude * direction_multiplier * np.cos(angle),
                        -magnitude * np.sin(angle),
                        0.0,
                    ]
                )
                grid.append(direction_neg_y)

        # Add spacing-aware directions if enabled
        if self.planner_config.get("use_spacing_aware_directions", False):
            additional_angles = self.planner_config.get(
                "additional_spacing_angles", [-45, 45]
            )
            # Use smallest magnitude for spacing corrections
            spacing_magnitude = tangent_moves[-1]

            for angle_deg in additional_angles:
                angle_rad = np.deg2rad(angle_deg)
                # These angles are relative to the tangential direction
                # They help fingers spread out while still contributing to rotation
                direction = np.array(
                    [
                        spacing_magnitude * direction_multiplier * np.cos(angle_rad),
                        # Y component for spreading
                        spacing_magnitude * np.sin(angle_rad),
                        0.0,
                    ]
                )
                grid.append(direction)

                # Also add mirrored version
                direction_mirror = np.array(
                    [
                        spacing_magnitude * direction_multiplier * np.cos(angle_rad),
                        -spacing_magnitude * np.sin(angle_rad),
                        0.0,
                    ]
                )
                grid.append(direction_mirror)

        print(
            f"Generated grid with {len(grid)} step directions for {target_rotation_direction} rotation"
        )
        return grid

    def _create_workers(self, num_workers: int):
        """Create persistent workers with queue system."""
        # Clean up existing workers if they exist
        if self.workers is not None:
            self._terminate_workers()

        # Reset the is_done flag
        with self.is_done_lock:
            self.is_done.value = False

        # Create queues using spawn context
        # Input queue is bounded to prevent memory issues
        self.workers_input_queue = self._mp_ctx.Queue(maxsize=num_workers * 10)

        # Use sharded output queues to reduce contention
        # With 192 workers all writing to one queue, the Manager process becomes a bottleneck
        # By using multiple queues (one per shard), we distribute the load
        self._manager = self._mp_ctx.Manager()
        self.num_output_shards = min(16, max(4, num_workers // 12))  # 4-16 shards
        self.workers_output_queues = [
            self._manager.Queue() for _ in range(self.num_output_shards)
        ]
        print(
            f"Created {self.num_output_shards} output queue shards for {num_workers} workers"
        )

        # Create worker processes using spawn context
        # This ensures workers start with fresh Python interpreters without
        # inheriting any OpenGL/GPU state that could cause driver crashes
        # Each worker is assigned to an output queue shard based on its index
        self.workers = [
            self._mp_ctx.Process(
                target=_grid_worker_function,
                args=(
                    i,
                    self.workers_input_queue,
                    self.workers_output_queues[
                        i % self.num_output_shards
                    ],  # Sharded output queue
                    self.policy_config,
                    self.planner_config,
                    self.is_done,
                    self.debug_trajectory_mode,
                    self.use_direct_qp,
                ),
            )
            for i in range(num_workers)
        ]
        self.num_workers = num_workers

        # Start workers
        print(f"Starting {num_workers} grid search workers...")
        for i, p in enumerate(self.workers):
            print(f"Starting worker {i}")
            p.start()
            print(f"Worker {i} process started")

        # Give workers time to initialize
        time.sleep(1.0)

    def _terminate_workers(self):
        """Terminate all workers and clean up queues."""
        if self.workers is None:
            return

        # Signal workers to terminate
        with self.is_done_lock:
            self.is_done.value = True

        # Send poison pills to ensure workers exit
        for _ in range(self.num_workers):
            try:
                self.workers_input_queue.put(None, timeout=0.5)
            except:
                pass

        # Wait for workers to terminate
        for i, p in enumerate(self.workers):
            p.join(timeout=5.0)
            if p.is_alive():
                print(f"Warning: Worker {i} did not terminate gracefully, forcing...")
                p.terminate()
                p.join()

        # Clean up
        self.workers = None
        self.workers_input_queue = None
        self.workers_output_queues = None
        self.num_output_shards = 0
        if hasattr(self, "_manager") and self._manager is not None:
            self._manager.shutdown()
            self._manager = None
        self.num_workers = 0

    def _save_intermediate_results(
        self,
        all_nodes: List[GridNode],
        best_node: GridNode,
        save_name_prefix: str,
        iteration: Union[int, str],
    ):
        """Save intermediate search results and generate plot."""
        # Create timestamped directory structure with human-readable format
        # Use grid_plans directory relative to the SafePBDS repo root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(
            os.path.dirname(script_dir)
        )  # Go up from planning/ to safepbds/ to repo root
        grid_plans_dir = os.path.join(repo_root, "grid_plans")

        # Format timestamp as YYYY-MM-DD_HH-MM-SS
        import datetime

        readable_timestamp = datetime.datetime.fromtimestamp(self.start_time).strftime(
            "%Y-%m-%d_%H-%M-%S"
        )
        timestamp_dir = os.path.join(grid_plans_dir, readable_timestamp)

        # Create directory if it doesn't exist
        os.makedirs(timestamp_dir, exist_ok=True)

        # Save git commit hash once per run
        commit_hash_path = os.path.join(timestamp_dir, "commit_hash.txt")
        if not os.path.exists(commit_hash_path):
            try:
                import subprocess

                result = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    commit_hash = result.stdout.strip()
                    with open(commit_hash_path, "w") as f:
                        f.write(commit_hash + "\n")
            except Exception:
                pass

        # Create filename with timing like RRT planner
        elapsed_time = int(time.time() - self.start_time)

        # Add debug trajectory mode indicator to filename
        if self.debug_trajectory_mode == "none":
            debug_suffix = "_nodebug"
        elif self.debug_trajectory_mode == "best-path":
            debug_suffix = ""  # Default, no suffix needed
        else:  # "all"
            debug_suffix = "_fulldebug"

        # Calculate best rotation for filename
        best_rotation = compute_cumulative_rotation_progress(
            best_node,
            target_direction=self.planner_config["target_rotation_direction"],
        )
        best_yaw_str = f"{best_rotation:.0f}deg"

        # Add direction abbreviation to filename to avoid CW/CCW collisions in shared directories
        direction = self.planner_config["target_rotation_direction"]
        dir_str = "cw" if direction == "clockwise" else "ccw"

        if save_name_prefix is None:
            save_name = f"grid_{dir_str}_{iteration}-nodes_{best_yaw_str}_{elapsed_time}s{debug_suffix}"
        else:
            save_name = f"{save_name_prefix}_{dir_str}_grid_{iteration}-nodes_{best_yaw_str}_{elapsed_time}s{debug_suffix}"

        save_path = os.path.join(timestamp_dir, f"{save_name}.pkl")

        # Extract path from root to best node
        best_path = []
        current = best_node
        while current is not None:
            best_path.append(
                {
                    "state": current.state,
                    "finger_moved": (
                        current.finger_moved.name if current.finger_moved else None
                    ),
                    "action": current.action,
                    "depth": current.depth,
                    "next_removable_finger": (
                        current.next_removable_finger.name
                        if current.next_removable_finger
                        else None
                    ),
                }
            )
            current = current.parent
        best_path.reverse()

        # Prepare nodes for saving based on debug_trajectory_mode
        # We always keep debug trajectories in memory, but control what gets saved to disk

        # Temporarily store and clear debug trajectories based on mode
        debug_trajectory_backup = {}

        if self.debug_trajectory_mode == "none":
            # Clear all debug trajectories before saving
            for node in all_nodes:
                if node.debug_trajectory is not None:
                    debug_trajectory_backup[id(node)] = node.debug_trajectory
                    node.debug_trajectory = None

        elif self.debug_trajectory_mode == "best-path":
            # Collect nodes in best path
            best_path_nodes = set()
            current = best_node
            while current is not None:
                best_path_nodes.add(id(current))
                current = current.parent

            # Clear debug trajectories for nodes NOT in best path
            for node in all_nodes:
                if (
                    id(node) not in best_path_nodes
                    and node.debug_trajectory is not None
                ):
                    debug_trajectory_backup[id(node)] = node.debug_trajectory
                    node.debug_trajectory = None

        # else: "all" - keep all debug trajectories

        # Save data with modified nodes
        save_data = {
            "num_nodes": len(all_nodes),
            "best_rotation": best_rotation,
            "best_path": best_path,
            "all_nodes": all_nodes,  # Save nodes with selectively cleared debug trajectories
            "planner_config": self.planner_config,
            "policy_config": self.policy_config,
        }

        with open(save_path, "wb") as f:
            dill.dump(save_data, f)

        # Restore debug trajectories after saving
        for node in all_nodes:
            node_id = id(node)
            if node_id in debug_trajectory_backup:
                node.debug_trajectory = debug_trajectory_backup[node_id]

        print(f"Saved intermediate results to {save_path}")

        # Check debug trajectory availability for best path if mode is "best-path"
        if self.debug_trajectory_mode == "best-path":
            print("Checking debug trajectories for best path...")
            self._check_best_path_debug_trajectories(best_node)

        # Generate plot if enabled
        if self.enable_plotting:
            try:
                from safepbds.utils import grid_utils

                plot_path = os.path.join(timestamp_dir, f"{save_name}.png")
                grid_utils.plot_grid_planar_rotation_tree(
                    all_nodes,
                    best_node,
                    plot_path,
                    target_direction=self.planner_config["target_rotation_direction"],
                )
            except Exception as e:
                print(f"Warning: Failed to generate plot: {e}")
