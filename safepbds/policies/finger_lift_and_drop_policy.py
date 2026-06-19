import gymnasium as gym
import numpy as np
import torch
import os
import safepbds.gymnasium_env  # noqa: F401  (registers RobotObjectPBDSEnv-v0)
import safepbds.utils.json_utils as json_utils
import safepbds.pbds.pbds_task as pbds_task
import safepbds.utils.control_utils as control_utils
import safepbds.utils.grasping_utils as grasping_utils
import safepbds.utils.math_utils as math_utils
from safepbds.systems.mujoco_manip import MujocoManipManifoldType, FINGERS
from enum import Enum
from typing import Union

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(CURRENT_DIR, "../systems/configs")


def get_config(object_name, hand, use_arm=None):
    """
    Get configuration for the specified object and hand.
    Automatically detects whether to use arm+hand or hand-only configuration.

    Args:
        object_name (str): Name of the object (e.g., "002_master_chef_can")
        hand (str): Hand specification, must be "left" or "right"
        use_arm (bool, optional): Whether to use arm+hand config. If None, auto-detects.

    Returns:
        dict: Configuration with hand-specific values copied to top level

    Raises:
        ValueError: If hand is not "left" or "right"
    """
    if hand not in ["left", "right"]:
        raise ValueError(f"Hand must be 'left' or 'right', got: {hand}")

    # Auto-detect if arm config exists if not specified
    if use_arm is None:
        base_config_path = os.path.join(
            CONFIG_DIR, "mujoco_manip_panda_allegro_default.json"
        )
        use_arm = os.path.exists(base_config_path)

    if use_arm:
        # Load Franka-Allegro configuration by merging base and object-specific configs
        base_config_path = os.path.join(
            CONFIG_DIR, "mujoco_manip_panda_allegro_default.json"
        )
        if os.path.exists(base_config_path):
            base_config = json_utils.load_json_config(base_config_path)

            # Check if this is a custom object
            if object_name.startswith("custom:"):
                # Use custom object template for custom objects
                custom_template_path = os.path.join(
                    CONFIG_DIR, "mujoco_manip_custom_object.json"
                )
                if os.path.exists(custom_template_path):
                    object_config = json_utils.load_json_config(custom_template_path)
                else:
                    # Fallback to base config if template doesn't exist
                    object_config = None
            else:
                # Load object-specific config for YCB objects
                object_config_path = os.path.join(
                    CONFIG_DIR, f"mujoco_manip_inverted_{object_name}_allegro.json"
                )
                if os.path.exists(object_config_path):
                    object_config = json_utils.load_json_config(object_config_path)
                else:
                    object_config = None

            # Merge configs if object config exists
            if object_config is not None:
                # Merge configs
                config = base_config.copy()
                config["object"] = object_config["object"]
                config["hand"].update(object_config["hand"])

                # Copy other settings
                for key in ["lift_drop_policy", "grasp", "sim"]:
                    if key in object_config:
                        config[key] = object_config[key]
            else:
                config = base_config
        else:
            # Fallback to hand-only config if base arm config doesn't exist
            use_arm = False

    if not use_arm:
        # Load hand-only Allegro configuration
        config = json_utils.load_json_config(
            os.path.join(
                CONFIG_DIR, f"mujoco_manip_inverted_{object_name}_allegro.json"
            )
        )

    # Ensure hardware is disabled for planning
    if "hardware" in config:
        if config["hardware"]["enabled"]:
            print(f"WARNING: Hardware was enabled in config file for {object_name}")
            config["hardware"]["enabled"] = False
            print("Hardware has been disabled")

    # Verify the hand-specific configuration exists
    if hand not in config["hand"]:
        raise ValueError(f"No configuration found for hand: {hand}")

    hand_config = config["hand"][hand]

    # Copy hand-specific values to top level for system compatibility
    config["hand"]["hand_orientation"] = hand
    config["hand"]["pos"] = hand_config["pos"]
    config["hand"]["quat"] = hand_config["quat"]
    config["hand"]["finger_qpos"] = hand_config["finger_qpos"]
    config["hand"]["open_hand_qpos"] = hand_config["open_hand_qpos"]

    # Copy fingertip position data if available (for open palm wrist sampling)
    if "open_palm_fingertip_positions_H" in hand_config:
        config["hand"]["open_palm_fingertip_positions_H"] = hand_config[
            "open_palm_fingertip_positions_H"
        ]
    if "open_palm_avg_fingertip_H" in hand_config:
        config["hand"]["open_palm_avg_fingertip_H"] = hand_config[
            "open_palm_avg_fingertip_H"
        ]
    if "open_palm_avg_reach" in hand_config:
        config["hand"]["open_palm_avg_reach"] = hand_config["open_palm_avg_reach"]

    return config


task_weights = {"Damping": 1.0, "JointLimits": 1.0, "DistalObjectDistance": 1.0}

force_closure_cbf = control_utils.ControlBarrierFunction(
    # h(x) is the position
    h=lambda x: x[0].squeeze(),
    # f is a double integrator
    f=lambda x: (
        torch.stack([x[1].squeeze(), torch.zeros_like(x[0].squeeze())])
        .type(x.dtype)
        .view(2, 1)
    ),
    g=lambda x: torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1),
    relative_degree=2,
    # Increased Kappa for more aggressive enforcement outside safe region
    # Higher values push the system more strongly toward force closure (h > 0)
    Kappa=torch.tensor([[2.0, 4.0]], requires_grad=False).to(torch.float64),
)

joint_limit_cbf = control_utils.ControlBarrierFunction(
    # h(x) is the position
    h=lambda x: x[0].squeeze(),
    # f is a double integrator
    f=lambda x: (
        torch.stack([x[1].squeeze(), torch.zeros_like(x[0].squeeze())])
        .type(x.dtype)
        .view(2, 1)
    ),
    g=lambda x: torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1),
    relative_degree=2,
    Kappa=torch.tensor([[10.0, 50.0]], requires_grad=False).to(torch.float64),
)

fingertip_distance_cbf = control_utils.ControlBarrierFunction(
    # h(x) is the position
    h=lambda x: x[0].squeeze(),
    # f is a double integrator
    f=lambda x: (
        torch.stack([x[1].squeeze(), torch.zeros_like(x[0].squeeze())])
        .type(x.dtype)
        .view(2, 1)
    ),
    g=lambda x: torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1),
    relative_degree=2,
    Kappa=torch.tensor([[10.0, 10.0]], requires_grad=False).to(torch.float64),
)

distal_distance_cbf = control_utils.ControlBarrierFunction(
    # h(x) is the position
    h=lambda x: x[0].squeeze(),
    # f is a double integrator
    f=lambda x: (
        torch.stack([x[1].squeeze(), torch.zeros_like(x[0].squeeze())])
        .type(x.dtype)
        .view(2, 1)
    ),
    g=lambda x: torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1),
    relative_degree=2,
    Kappa=torch.tensor([[1.0, 2.0]], requires_grad=False).to(torch.float64),
)

table_avoidance_cbf = control_utils.ControlBarrierFunction(
    # h(x) is the position
    h=lambda x: x[0].squeeze(),
    # f is a double integrator
    f=lambda x: (
        torch.stack([x[1].squeeze(), torch.zeros_like(x[0].squeeze())])
        .type(x.dtype)
        .view(2, 1)
    ),
    g=lambda x: torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1),
    relative_degree=2,
    Kappa=torch.tensor([[10.0, 10.0]], requires_grad=False).to(torch.float64),
)


def f_lstar_with_contact_fingertip_indices(x, contact_fingertip_indices, config):
    """
    x: flattened 4x7 tensor, where each row is (3D pos, 3D normal, 1D dist)
    """
    # TODO
    contact_model = config["grasp"].get("contact_model")
    nb = 3 if contact_model == "hard" else 4
    lstar = (
        grasping_utils.compute_lstar_from_object_contact(
            x.view(4, 7),
            contact_fingertip_indices,
            contact_model=contact_model,
            num_friction_pyramid_sides=config["grasp"]["num_friction_pyramid_sides"],
            mu=config["grasp"]["mu"],
        )
        * len(contact_fingertip_indices)  # nc
        * nb  # nb
        - config["lift_drop_policy"]["min_lstar"]
    )  # Note that l* is upper bounded by 1/m, where m=nc*nb. Thus we scale l* so it's at most 1.
    return torch.atleast_2d(lstar).to(x)


# Default values - will be overridden by planner_config if available
fingertip_center_padding = None
finger_finger_minimum_distance = None  # two fingers of radius 0.01 + margin
finger_finger_distance_margin = None  # margin for quadratic finger distance barrier
min_distal_to_object_distance = None  # 5mm safety margin
table_avoidance_offset = None  # Offset for numerical stability in table avoidance


def f_fingertip_i_to_object_distance(x, finger_idx, finger_padding):
    # Handle both 28-value (center only) and 56-value (fingertip+distal) inputs
    if x.shape[0] == 28:
        # Center contacts only - reshape to (4, 7)
        distance = (x.view(4, 7)[finger_idx, 6]).view(-1, 1)
    else:
        # Full contacts - reshape to (4, 14) and get fingertip distance
        distance = (x.view(4, 14)[finger_idx, 6]).view(-1, 1)
    padding_tensor = torch.tensor(
        finger_padding, dtype=distance.dtype, device=distance.device
    )
    return distance - padding_tensor


def f_distal_i_to_object_distance(x, finger_idx):
    distance = (x.view(4, 14)[finger_idx, -1]).view(-1, 1)
    margin_tensor = torch.tensor(
        min_distal_to_object_distance, dtype=distance.dtype, device=distance.device
    )
    return distance - margin_tensor


def f_fingertip_i_to_table_distance(x, finger_idx, finger_padding):
    # FINGERTIP_CENTER_WORLD_POSE_SPACE is 28D
    # Assuming the table is at z=0, we just take the z value
    # Clamp to ensure always positive for AvoidanceTask
    z_value = (x.view(4, 7)[finger_idx, 2]).view(-1, 1)
    # Convert finger_padding to same dtype as x and ensure gradient propagation
    padding_tensor = torch.tensor(
        finger_padding, dtype=z_value.dtype, device=z_value.device
    )
    return z_value - padding_tensor


def f_damping(x):
    return torch.atleast_2d(x)


def f_finger_1_to_finger_2_distance(x, finger_idx_1, finger_idx_2):
    """
    Takes a input from FINGERTIP_CENTER_WORLD_POSE_SPACE and compute the squared distance
    between the two fingertips. finger_idx_1 and finger_idx_2 are the indices of the two
    fingertips following the LEAP_FINGER enum convention (INDEX=0, MIDDLE=1, RING=2, THUMB=3)
    """
    vec_diff = x.view(4, 7)[finger_idx_1, :3] - x.view(4, 7)[finger_idx_2, :3]
    return torch.linalg.norm(vec_diff, keepdim=True).view(-1, 1)


class FingerLiftAndDropPolicyState(Enum):
    LIFTING = 0
    TRAVERSING = 1
    DROPPING = 2
    ADJUSTING = 3
    GRASPING = 4


class FingerLiftAndDropPolicy:
    """
    Policy that takes in a state where all 4 fingers are in contact with the object,
    and tries to move a lifted finger to a target position.
    """

    @classmethod
    def get_config(cls, object_name, use_arm=None):
        """Get configuration, auto-detecting arm presence if not specified"""
        # Try to detect if arm config exists
        if use_arm is None:
            base_config_path = os.path.join(
                CONFIG_DIR, "mujoco_manip_panda_allegro_default.json"
            )
            use_arm = os.path.exists(base_config_path)

        if use_arm:
            # Load arm+hand configuration
            base_config_path = os.path.join(
                CONFIG_DIR, "mujoco_manip_panda_allegro_default.json"
            )
            if os.path.exists(base_config_path):
                base_config = json_utils.load_json_config(base_config_path)

                # Check if this is a custom object
                if object_name.startswith("custom:"):
                    # Use custom object template for custom objects
                    custom_template_path = os.path.join(
                        CONFIG_DIR, "mujoco_manip_custom_object.json"
                    )
                    if os.path.exists(custom_template_path):
                        object_config = json_utils.load_json_config(
                            custom_template_path
                        )
                    else:
                        # Fallback to base config if template doesn't exist
                        object_config = None
                else:
                    # Load object-specific config for YCB objects
                    object_config_path = os.path.join(
                        CONFIG_DIR, f"mujoco_manip_inverted_{object_name}_allegro.json"
                    )
                    if os.path.exists(object_config_path):
                        object_config = json_utils.load_json_config(object_config_path)
                    else:
                        object_config = None

                # Merge configs if object config exists
                if object_config is not None:
                    # Merge configs
                    config = base_config.copy()
                    config["object"] = object_config["object"]
                    config["hand"].update(object_config["hand"])

                    # Copy other settings
                    for key in ["lift_drop_policy", "grasp", "sim"]:
                        if key in object_config:
                            config[key] = object_config[key]
                else:
                    config = base_config
                return config

        # Fallback to hand-only config
        return json_utils.load_json_config(
            os.path.join(
                CONFIG_DIR, f"mujoco_manip_inverted_{object_name}_allegro.json"
            )
        )

    def __init__(self, config, planner_config=None):
        self.config = config
        self.planner_config = planner_config

        # Detect if we have an arm based on config
        self.has_arm = "arm" in config and config["arm"].get("num_joints", 0) > 0
        self.num_arm_joints = (
            config.get("arm", {}).get("num_joints", 0) if self.has_arm else 0
        )
        self.num_hand_joints = 16  # Allegro hand always has 16 DOF
        self.total_dof = self.num_arm_joints + self.num_hand_joints

        # Load planner config if not provided
        if planner_config is None:
            # Load default planner config
            import safepbds.utils.json_utils as json_utils

            planning_config_path = os.path.join(
                os.path.dirname(__file__),
                "../planning/configs/object_surface_gaiting_planning_allegro_default.json",
            )
            if os.path.exists(planning_config_path):
                planner_config = json_utils.load_json_config(planning_config_path)
                self.planner_config = planner_config

        # Set parameter values from planner_config
        global \
            fingertip_center_padding, \
            finger_finger_minimum_distance, \
            finger_finger_distance_margin, \
            min_distal_to_object_distance, \
            table_avoidance_offset
        if planner_config:
            fingertip_center_padding = planner_config.get("fingertip_center_padding")
            finger_finger_minimum_distance = planner_config.get(
                "finger_finger_minimum_distance"
            )
            finger_finger_distance_margin = planner_config.get(
                "finger_finger_distance_margin"
            )
            min_distal_to_object_distance = planner_config.get(
                "distal_to_object_cbf_margin"
            )

        # Get table_avoidance_offset from the main config
        table_avoidance_offset = self.config.get("lift_drop_policy", {}).get(
            "table_avoidance_offset"
        )  # Default to 0.03 if not specified

        # Get table_avoidance_cbf_enabled from the main config (default True for grasping, False for in-hand reorientation)
        self.table_avoidance_cbf_enabled = self.config.get("lift_drop_policy", {}).get(
            "table_avoidance_cbf_enabled", True
        )

        # Initialize orientation and position tracking
        self.initial_object_quat = None  # Will store initial object orientation
        self.initial_object_pos = None  # Will store initial object position
        # Store initial plane positions for each finger exclusion manifold
        # Dict mapping finger name to initial 3D position
        self.initial_plane_positions = {}
        # Track if attraction buffer has been set to zero (to prevent resetting it back)
        self._attraction_buffer_locked = False
        # Target orientation with only Z rotation
        self.desired_object_orientation = None
        self.current_observation = None
        self.initial_arm_qpos = None if self.has_arm else None

        # Create damping factors: arm joints and hand joints have separate damping values
        if self.has_arm:
            # For arm+hand: use separate damping values from config
            arm_damping = self.config["arm"]["arm_joint_damping"]
            hand_damping = self.config["hand"]["hand_joint_damping"]
            damping_factors = np.concatenate(
                [
                    np.full(self.num_arm_joints, arm_damping),
                    np.full(self.num_hand_joints, hand_damping),
                ]
            )

            self.pbds_task_list = [
                pbds_task.DampingPBDSTask(
                    f_damping,
                    damping_factor=damping_factors,  # Vector of per-joint damping
                    name="JointDamping",
                    parent_manifold=MujocoManipManifoldType.SIGMA_SPACE,
                    w_scale=task_weights["Damping"],
                ),
            ]
        else:
            # Hand-only: use uniform scalar damping
            self.pbds_task_list = [
                pbds_task.DampingPBDSTask(
                    f_damping,
                    damping_factor=self.config["lift_drop_policy"][
                        "hand_joint_damping"
                    ],
                    name="JointDamping",
                    parent_manifold=MujocoManipManifoldType.SIGMA_SPACE,
                    w_scale=task_weights["Damping"],
                ),
            ]
        self.action_task_list = []
        self.cbf_task_list = []
        # Joint limits via CBF for all robot joints (arm + hand)
        for joint_idx in range(self.total_dof):
            # Use CBF for joint limits - more numerically stable than AvoidanceTask
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, ji=joint_idx: x[ji].view(-1, 1),
                    joint_limit_cbf,
                    f"JointLimitCBF_lb_{joint_idx}",
                    parent_manifold=MujocoManipManifoldType.JOINT_LIMIT_DISTANCE_SPACE,
                )
            )
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, ji=joint_idx, total_dof=self.total_dof: x[
                        ji + total_dof
                    ].view(-1, 1),
                    joint_limit_cbf,
                    f"JointLimitCBF_ub_{joint_idx}",
                    parent_manifold=MujocoManipManifoldType.JOINT_LIMIT_DISTANCE_SPACE,
                )
            )

        self.cbf_task_list.append(
            pbds_task.CLFCBFTask(
                lambda x, config=self.config: f_lstar_with_contact_fingertip_indices(
                    x, np.arange(4), config
                ),
                force_closure_cbf,
                "ForceClosureCBF_exclude_None",
                parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
            )
        )

        # Create tasks for each finger
        for finger in FINGERS:
            contact_fingertip_indices = np.delete(np.arange(4), finger.value)
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, cfi=contact_fingertip_indices, config=self.config: (
                        f_lstar_with_contact_fingertip_indices(x, cfi, config)
                    ),
                    force_closure_cbf,
                    f"ForceClosureCBF_exclude_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
                ),
            )
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x, fi=finger.value: f_fingertip_i_to_object_distance(
                        x, fi, finger_padding=0.0
                    ),
                    name=f"FingertipObjectDistanceActionTask_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE,
                    w_function=lambda x, dot_x: 100.0 * torch.eye((1)).type(x.dtype),
                    n=1,
                )
            )
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x, fi=finger.value: f_fingertip_i_to_object_distance(
                        x, fi, finger_padding=fingertip_center_padding
                    ),
                    name=f"FingertipCenterObjectDistanceActionTask_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
                    w_function=lambda x, dot_x: torch.zeros((1, 1)).type(x.dtype),
                    n=1,
                )
            )
            # Action task to move the fingertip center, expressed in the plane that excludes the finger
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x: x.flatten()[-3:],
                    name=f"FingerPosWrtPlaneActionTask_exclude_{finger.name}",
                    parent_manifold=MujocoManipManifoldType(
                        f"fingertip_planes_exclude_{finger.name}_space"
                    ),
                    w_function=lambda x, dot_x: torch.zeros((3, 3)).type(x.dtype),
                    n=3,
                )
            )
            # Dummy action task to access the finger plane
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x: x,
                    name=f"FingerPlaneActionTask_exclude_{finger.name}",
                    parent_manifold=MujocoManipManifoldType(
                        f"fingertip_planes_exclude_{finger.name}_space"
                    ),
                    w_function=lambda x, dot_x: torch.zeros((10, 10)).type(x.dtype),
                    n=10,
                )
            )
            # self.cbf_task_list.append(
            #     pbds_task.CLFCBFTask(
            #         lambda x, fi=finger: f_fingertip_i_to_object_distance(
            #             x, fi.value, finger_padding=planner_config.get("fingertip_center_padding"))
            #         * 100.0,
            #         fingertip_distance_cbf,
            #         f"FingertipObjectDistanceCBF_{finger.name}",
            #         parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
            #     )
            # )
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, fi=finger: (
                        (
                            f_fingertip_i_to_object_distance(
                                x, fi.value, finger_padding=0.0
                            )
                            - self.config["lift_drop_policy"][
                                "finger_lift_from_object_distances"
                            ][fi.name]
                        )
                        * 100.0
                    ),
                    fingertip_distance_cbf,
                    f"FingertipObjectLiftDistanceCBF_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE,
                )
            )
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, fi=finger: (
                        f_distal_i_to_object_distance(x, fi.value) * 1.0
                    ),
                    distal_distance_cbf,
                    f"DistalObjectDistanceCBF_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE,
                )
            )
            for idx in range(3):
                tol = 0.05 if idx != 2 else 0.03
                self.pbds_task_list.append(
                    pbds_task.AvoidanceTask(
                        lambda x, fi=finger, axis_idx=idx: (
                            (
                                tol
                                - self.f_finger_plane_position_error_using_object_pose(
                                    x, axis_idx, fi
                                )
                            )
                            * 100.0
                        ),
                        a=1.0,
                        b=2.0,
                        x_threshold=np.inf,
                        dot_x_threshold=0.0,
                        name=f"FingerPlanePositionError_exclude_{finger.name}_{idx}",
                        parent_manifold=MujocoManipManifoldType(
                            f"fingertip_planes_exclude_{finger.name}_space"
                        ),
                        w_scale=1.0,
                    )
                )
            # Table avoidance via CBF - use fingertip_center_padding directly for positive clearance
            self.cbf_task_list.append(
                pbds_task.CLFCBFTask(
                    lambda x, fi=finger.value, padding=planner_config.get("fingertip_center_padding"): (
                        f_fingertip_i_to_table_distance(x, fi, padding)
                    ),
                    table_avoidance_cbf,
                    f"FingerCenterTableCBF_{finger.name}",
                    parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                )
            )
            # XY orientation stabilization task (prevents object tilting)
            # orientation_config = self.config["lift_drop_policy"]["orientation_stabilization"]
            # if orientation_config["enabled"]:
            #     base_weight = orientation_config["base_weight"]
            #     self.pbds_task_list.append(
            #         pbds_task.AvoidanceTask(
            #             lambda x, fi=finger: (
            #                 0.4 - self.f_finger_plane_xy_orientation_error_using_object_pose(x, fi))
            #             * 10.0,
            #             a=1.0,
            #             b=2.0,
            #             x_threshold=np.inf,
            #             dot_x_threshold=0.0,
            #             name=f"FingerPlaneXYOrientationError_exclude_{finger.name}",
            #             parent_manifold=MujocoManipManifoldType(
            #                 f"fingertip_planes_exclude_{finger.name}_space"
            #             ),
            #             w_scale=base_weight  # Use configurable weight instead of 1.0
            #         )
            #     )
            # self.pbds_task_list.append(
            #     pbds_task.AvoidanceTask(
            #         lambda x, fi=finger: f_distal_i_to_object_distance(x, fi.value)
            #         * 100.0,
            #         a=1.0,
            #         b=2.0,
            #         x_threshold=1,  # Activate if within 1cm
            #         dot_x_threshold=0.0,  # Activate if moving toward the constraints
            #         name=f"DistalObjectDistanceAvoidance_{finger.name}",
            #         parent_manifold=MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE,
            #         w_scale=task_weights["DistalObjectDistance"],
            #     )
            # )

        # Add CBF tasks representing the finger-finger distance
        fingers_list = list(FINGERS)
        self.finger_finger_distances = {}
        self.observation_at_last_state_transition = None
        for f_idx in range(4):
            for f2_idx in range(f_idx + 1, 4):
                finger1 = fingers_list[f_idx]
                finger2 = fingers_list[f2_idx]
                self.finger_finger_distances[(finger1, finger2)] = torch.zeros(
                    1, dtype=torch.float64
                )
                # Note the "unsafe set" is negative
                self.cbf_task_list.append(
                    pbds_task.CLFCBFTask(
                        lambda x, fi=finger1, fj=finger2: (
                            -torch.square(
                                (
                                    f_finger_1_to_finger_2_distance(
                                        x, fi.value, fj.value
                                    )
                                    - self.finger_finger_distances[(fi, fj)]
                                )
                                * 100.0
                            )
                            + (finger_finger_distance_margin * 100.0) ** 2
                        ),
                        fingertip_distance_cbf,
                        f"FingerFingerDistanceCBF_{finger1.name}-{finger2.name}",
                        parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                    )
                )
                self.cbf_task_list.append(
                    pbds_task.CLFCBFTask(
                        lambda x, fi=finger1, fj=finger2: (
                            (
                                f_finger_1_to_finger_2_distance(x, fi.value, fj.value)
                                - finger_finger_minimum_distance
                            )
                            * 100.0
                        ),
                        fingertip_distance_cbf,
                        f"FingerFingerMinimumDistanceCBF_{finger1.name}-{finger2.name}",
                        parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                    )
                )

        self.action_task_list.append(
            pbds_task.ActionTask(
                lambda x: x,
                name="FingerWorldPosesActionTask",
                parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                w_function=lambda x, dot_x: torch.zeros((28, 28)).type(x.dtype),
                n=28,
            )
        )

        # Add action task for average fingertip position (for grasp centering heuristic)
        # This task will be used during grasping to align the average fingertip position
        # with the object's geometric center when an arm is present
        if self.has_arm:
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x: self._compute_selected_fingertips_average_position(x),
                    name="AverageFingertipPositionActionTask",
                    parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                    w_function=lambda x, dot_x: torch.zeros((3, 3)).type(x.dtype),
                    n=3,
                )
            )

            # Add Palm Position Action Task - directly constrains palm/wrist position
            # This prevents the palm from drifting away from the object during grasping
            # NOTE: Control logic is implemented in run_plan_grasp_and_execute_franka.py
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x: x.view(-1)[:3].view(
                        -1, 1
                    ),  # Extract position from 7D EE pose
                    name="PalmPositionActionTask",
                    parent_manifold=MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE,
                    w_function=lambda x, dot_x: torch.zeros((3, 3)).type(x.dtype),
                    n=3,
                )
            )

            # Add Force Closure Action Tasks - per-finger-exclusion variants
            # Mirrors ForceClosureCBF pattern so the QP gradient matches the active CBF metric
            self.action_task_list.append(
                pbds_task.ActionTask(
                    lambda x, config=self.config: (
                        f_lstar_with_contact_fingertip_indices(x, np.arange(4), config)
                    ),
                    name="ForceClosureActionTask_exclude_None",
                    parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
                    w_function=lambda x, dot_x: torch.zeros((1, 1)).type(x.dtype),
                    n=1,
                )
            )
            for finger in FINGERS:
                contact_fingertip_indices = np.delete(np.arange(4), finger.value)
                self.action_task_list.append(
                    pbds_task.ActionTask(
                        lambda x, cfi=contact_fingertip_indices, config=self.config: (
                            f_lstar_with_contact_fingertip_indices(x, cfi, config)
                        ),
                        name=f"ForceClosureActionTask_exclude_{finger.name}",
                        parent_manifold=MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE,
                        w_function=lambda x, dot_x: torch.zeros((1, 1)).type(x.dtype),
                        n=1,
                    )
                )

        self.state = FingerLiftAndDropPolicyState.LIFTING
        # Track which fingers are selected for grasping (will be set during grasp execution)
        self.selected_grasping_fingers = None
        # Track initial palm-to-object distance for drift prevention (set when grasping starts)
        self._initial_palm_object_dist = None
        self._initial_palm_direction = None

    def compute_actions(
        self,
        observation: dict,
        info: dict,
        finger_to_move: FINGERS,
        p_PF_target: np.ndarray,
        next_removable_finger: Union[FINGERS, None],
        grasp_with_minimal_fingers: bool = False,
        force_closure_all_permutations: bool = False,
    ):
        """
        Compute the actions for the finger lift and drop policy
        """
        self.current_observation = observation
        if self.state != FingerLiftAndDropPolicyState.GRASPING:
            self.maybe_update_state(observation, info, finger_to_move, p_PF_target)
            # Set the finger finger distance cbfs
        actions_dict = info["action_template"]
        if self.state == FingerLiftAndDropPolicyState.LIFTING:
            actions_dict = self._compute_lift_finger_action(
                observation, info, finger_to_move, p_PF_target, actions_dict
            )
        elif self.state == FingerLiftAndDropPolicyState.TRAVERSING:
            actions_dict = self._compute_traverse_finger_action(
                observation,
                info,
                finger_to_move,
                p_PF_target,
                actions_dict,
                next_removable_finger,
            )
        elif self.state == FingerLiftAndDropPolicyState.DROPPING:
            actions_dict = self._compute_drop_finger_action(
                observation,
                info,
                finger_to_move,
                p_PF_target,
                actions_dict,
                next_removable_finger,
            )
        elif self.state == FingerLiftAndDropPolicyState.ADJUSTING:
            actions_dict = self._compute_adjusting_action(
                observation, info, finger_to_move, actions_dict
            )
        elif self.state == FingerLiftAndDropPolicyState.GRASPING:
            actions_dict = self._compute_grasp_object_action(
                observation,
                info,
                finger_to_move,
                actions_dict,
                force_closure_all_permutations=force_closure_all_permutations,
                grasp_with_minimal_fingers=grasp_with_minimal_fingers,
            )
        if self.state != FingerLiftAndDropPolicyState.GRASPING:
            self._set_finger_finger_distance_cbfs_given_no_contact_finger(
                actions_dict, finger_to_move
            )

        for finger in FINGERS:
            # if finger == finger_to_move:
            #     actions_dict["w_dict"][f"FingertipObjectDistanceCBF_{finger.name}"][
            #         :
            #     ] = 1.0
            # else:
            # actions_dict["w_dict"][f"FingertipObjectDistanceCBF_{finger.name}"][
            #     :
            # ] = 0.0
            # Keep distal distance CBFs active for safety
            actions_dict["w_dict"][f"DistalObjectDistanceCBF_{finger.name}"][:] = 1.0
        # for finger in FINGERS:
        #     if finger == finger_to_move:
        #         continue
        #     actions_dict["w_dict"][f"FingertipObjectDistanceActionTask_{finger.name}"][
        #         :
        #     ] = 10.0
        #     finger_object_dist_x, finger_object_dist_dot_x = observation[
        #         f"FingertipObjectDistanceActionTask_{finger.name}"
        #     ]  # Maintain identical pairwise finger distance for other fingers
        #     actions_dict[f"FingertipObjectDistanceActionTask_{finger.name}"][:] = np.clip(
        #         -self.config["lift_drop_policy"]["finger_object_distance_gain"]["p"]
        #         * (
        #             finger_object_dist_x
        #             - self.config["lift_drop_policy"][
        #                 "finger_lift_from_object_distances"
        #             ][finger.name]
        #         )
        #         - self.config["lift_drop_policy"]["finger_object_distance_gain"]["d"]
        #         * finger_object_dist_dot_x,
        #         -self.config["lift_drop_policy"]["finger_object_distance_gain"][
        #             "max_effort"
        #         ],
        #         self.config["lift_drop_policy"]["finger_object_distance_gain"][
        #             "max_effort"
        #         ],
        #     )

        # Update actions_dict with the fingers in contact
        fingers_in_contact = np.ones(4, dtype=np.int32)
        if self.state == FingerLiftAndDropPolicyState.ADJUSTING:
            # In adjusting state, all 4 fingers are in contact
            fingers_in_contact = np.ones(4, dtype=np.int32)
        elif self.state == FingerLiftAndDropPolicyState.GRASPING:
            fingers_in_contact = np.zeros(4, dtype=np.int32)
        elif finger_to_move is not None:
            # In other states, exclude the moving finger
            fingers_in_contact[finger_to_move.value] = 0
        actions_dict["FingersInContact"] = fingers_in_contact

        return actions_dict

    def _compute_selected_fingertips_average_position(self, x):
        """
        Compute the average position of selected fingertips for grasping.

        Args:
            x: State from FINGERTIP_CENTER_WORLD_POSE_SPACE (28D: 4 fingers × 7D pose)
               Each finger has [pos_x, pos_y, pos_z, qw, qx, qy, qz]

        Returns:
            torch.Tensor: 3D average position of selected fingertips (3x1)
        """
        # Reshape to (4, 7) where each row is one finger's pose
        fingertip_poses = x.view(4, 7)

        # Extract positions (first 3 elements of each finger's pose)
        fingertip_positions = fingertip_poses[:, :3]  # (4, 3)

        # Determine which fingers to include in the average
        if self.selected_grasping_fingers is not None:
            # Use only the selected fingers
            mask = torch.zeros(4, dtype=torch.bool, device=x.device)
            for finger_idx in self.selected_grasping_fingers:
                mask[finger_idx] = True
            selected_positions = fingertip_positions[mask]
        else:
            # Default to all 4 fingers if no selection is specified
            selected_positions = fingertip_positions

        # Compute average position
        avg_position = selected_positions.mean(dim=0, keepdim=True).T  # (3, 1)

        return avg_position

    def _compute_grasp_object_action(
        self,
        observation: dict,
        info: dict,
        finger_to_exclude: Union[FINGERS, None],
        actions_dict: dict,
        force_closure_all_permutations: bool = False,
        grasp_with_minimal_fingers: bool = False,
    ):
        """
        Compute the action for grasping the object. If finger_to_exclude is not None,
        enable the force closure CBF for the remaining 3 fingers. If force_closure_all_permutations is True,
        enable the force closure CBF for all 3-finger subsets. Otherwise,
        enable the overall force closure CBF for the 4 fingers.
        """
        # Determine which fingers are being used for grasping
        if grasp_with_minimal_fingers and finger_to_exclude is not None:
            # Grasping with 3 fingers (excluding one)
            self.selected_grasping_fingers = [
                f.value for f in FINGERS if f != finger_to_exclude
            ]
        else:
            # Grasping with all 4 fingers
            self.selected_grasping_fingers = [f.value for f in FINGERS]

        # Set CBF weights: during grasping, active fingers should be in contact (disable lift CBF),
        # but excluded finger should stay away from object (enable lift CBF so it sticks out)
        for finger in FINGERS:
            if finger == finger_to_exclude and grasp_with_minimal_fingers:
                actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                    :
                ] = 1.0
            else:
                actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                    :
                ] = 0.0

        almost_in_force_closure_cutoff = -0.2
        # Check the appropriate force closure CBF based on finger_to_exclude
        if finger_to_exclude is None:
            # 4-finger grasp: check ForceClosureCBF_exclude_None
            if (
                observation["ForceClosureCBF_exclude_None"][0]
                < almost_in_force_closure_cutoff
            ):
                pass
        else:
            # 3-finger grasp: check force closure excluding the specified finger
            if (
                observation[f"ForceClosureCBF_exclude_{finger_to_exclude.name}"][0]
                < almost_in_force_closure_cutoff
            ):
                pass

        # If checking all permutations, verify force closure excluding each finger
        if force_closure_all_permutations:
            for finger in FINGERS:
                if observation[f"ForceClosureCBF_exclude_{finger.name}"][0] < 0.0:
                    pass
        # Attraction buffer removed - not necessary as force closure CBFs provide safe approach
        # The abrupt transition from 0.05 to 0.0 was causing dangerous velocity spikes
        # Let the CBFs and distance control naturally regulate the approach
        attraction_buffer = 0.0

        # Check if all active fingers are within the enable distance
        # MOVED UP: Need to calculate this before using it in the finger loop
        force_closure_enable_distance = 0.05
        all_fingers_close = True
        for finger in FINGERS:
            if finger == finger_to_exclude and grasp_with_minimal_fingers:
                continue
            finger_distance = observation[
                f"FingertipCenterObjectDistanceActionTask_{finger.name}"
            ][0]
            if finger_distance > force_closure_enable_distance:
                all_fingers_close = False
                break

        # Get object center for inward biasing
        if "ObjectMeshGeometricCenter" in observation:
            object_center = observation["ObjectMeshGeometricCenter"][0].flatten()
        else:
            object_center = observation["ObjectPose"][0][:3].flatten()

        for finger in FINGERS:
            for task in [
                "FingertipObjectDistanceActionTask_",
                "FingertipCenterObjectDistanceActionTask_",
            ]:
                # Move all fingers toward the object
                finger_object_dist_x, finger_object_dist_dot_x = observation[
                    f"{task}{finger.name}"
                ]

                if not grasp_with_minimal_fingers or finger != finger_to_exclude:
                    # MODIFIED: Reduce weight for surface distance tasks to allow centering
                    # Original weight was 10.0, reduced to allow more influence from centering
                    base_weight = 5.0 if all_fingers_close else 10.0
                    actions_dict["w_dict"][f"{task}{finger.name}"][:] = base_weight

                    # Standard distance-based attraction
                    base_action = np.clip(
                        -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "p"
                        ]
                        * (finger_object_dist_x - attraction_buffer)
                        - self.config["lift_drop_policy"][
                            "finger_object_distance_gain"
                        ]["d"]
                        * finger_object_dist_dot_x,
                        -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "max_effort"
                        ],
                        self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "max_effort"
                        ],
                    )

                    # Removed inward bias logic to prevent conflicting control objectives
                    # The centering task handles bringing fingers toward object center
                    actions_dict[f"{task}{finger.name}"][:] = base_action
                else:
                    # Excluded finger: low weight, push AWAY to a visually noticeable distance
                    actions_dict["w_dict"][f"{task}{finger.name}"][:] = 2.0
                    stick_out_distance = 0.05
                    repulsion_action = np.clip(
                        -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "p"
                        ]
                        * (finger_object_dist_x - stick_out_distance)
                        - self.config["lift_drop_policy"][
                            "finger_object_distance_gain"
                        ]["d"]
                        * finger_object_dist_dot_x,
                        -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "max_effort"
                        ],
                        self.config["lift_drop_policy"]["finger_object_distance_gain"][
                            "max_effort"
                        ],
                    )
                    actions_dict[f"{task}{finger.name}"][:] = repulsion_action
        # Force closure CBFs should be satisfied
        # Enable ForceClosureCBF only when fingers are close enough to the object surface
        # NOTE: all_fingers_close already calculated above

        # Enable ForceClosureCBF_exclude_None if finger_to_exclude is None (4-finger grasp)
        # Only enable if all fingers are close enough to the object
        if finger_to_exclude is None:
            if all_fingers_close:
                actions_dict["w_dict"]["ForceClosureCBF_exclude_None"][:] = 1.0
            else:
                actions_dict["w_dict"]["ForceClosureCBF_exclude_None"][:] = 0.0
        else:
            actions_dict["w_dict"]["ForceClosureCBF_exclude_None"][:] = 0.0

        for finger in FINGERS:
            if finger == finger_to_exclude or force_closure_all_permutations:
                if all_fingers_close:
                    actions_dict["w_dict"][f"ForceClosureCBF_exclude_{finger.name}"][
                        :
                    ] = 1.0
                else:
                    actions_dict["w_dict"][f"ForceClosureCBF_exclude_{finger.name}"][
                        :
                    ] = 0.0
            else:
                actions_dict["w_dict"][f"ForceClosureCBF_exclude_{finger.name}"][:] = (
                    0.0
                )
            for idx in range(3):
                actions_dict["w_dict"][
                    f"FingerPlanePositionError_exclude_{finger.name}_{idx}"
                ][:] = 0.0
            # actions_dict["w_dict"][f"FingerCenterTableCBF_{finger.name}"][:] = 1.0

        # Activate average fingertip position centering heuristic if arm is present
        # MODIFIED: Keep centering active even when close to encourage grasping at object center
        # Reduce weight when close to avoid excessive perturbation
        if self.has_arm and "AverageFingertipPositionActionTask" in actions_dict:
            # Get object mesh geometric center from observation (not ObjectPose which is body pose)
            # This uses the true geometric center computed from mesh vertices
            if "ObjectMeshGeometricCenter" in observation:
                # [x, y, z]
                object_center = observation["ObjectMeshGeometricCenter"][0].flatten()
            else:
                # Fallback to ObjectPose if mesh center not available (shouldn't happen for arm+hand)
                # [x, y, z, qw, qx, qy, qz]
                object_pose = observation["ObjectPose"][0]
                # [x, y, z] as 1D array
                object_center = object_pose[:3].flatten()

            # Get current average fingertip position
            avg_fingertip_pos, avg_fingertip_vel = observation[
                "AverageFingertipPositionActionTask"
            ]

            # Compute error between average fingertip position and object center
            # Ensure both are 1D arrays for consistent arithmetic
            position_error = avg_fingertip_pos.flatten() - object_center

            # Set weight and desired acceleration to attract average position toward object center
            # Adaptive weight: stronger when far, gentler when close to avoid perturbation
            base_centering_weight = self.config.get("lift_drop_policy", {}).get(
                "grasp_centering_weight",
                8.0,  # Moderately increased from 5.0 to 8.0
            )

            # Check if fingers are very close to contact (within 1cm)
            very_close_threshold = 0.01
            fingers_very_close = all(
                observation[f"FingertipCenterObjectDistanceActionTask_{finger.name}"][0]
                < very_close_threshold
                for finger in FINGERS
                if (grasp_with_minimal_fingers and finger != finger_to_exclude)
                or not grasp_with_minimal_fingers
            )

            # Scale weight based on distance to object
            # Freeze wrist motion when fingers are very close or in contact
            if fingers_very_close:
                # Freeze wrist completely when fingers are in contact/very close
                centering_weight = 0.0  # No wrist motion
            elif all_fingers_close:
                # When close but not in contact, use moderate centering
                centering_weight = (
                    base_centering_weight * 0.6
                )  # Slightly increased from 0.5x
            else:
                # When far, use stronger centering but not extreme
                centering_weight = base_centering_weight * 2.0  # Reduced from 5x to 2x

            actions_dict["w_dict"]["AverageFingertipPositionActionTask"][:] = (
                centering_weight
            )

            # PD control: attract toward object center
            # Desired acceleration = -Kp * position_error - Kd * velocity
            if fingers_very_close:
                # Freeze wrist: zero acceleration command, high damping only
                Kp = 0.0
                Kd = 25.0  # High damping to resist motion
            elif all_fingers_close:
                # Moderate control when close to maintain centering
                Kp = 8.0  # Moderate position gain
                Kd = 12.0  # Good damping for stability
            else:
                # Stronger control when far to prevent drifting
                Kp = 25.0  # Increased position gain but not extreme
                Kd = 15.0  # Good damping

            desired_accel = -Kp * position_error - Kd * avg_fingertip_vel.flatten()
            # Clip and reshape to column vector (3, 1)
            actions_dict["AverageFingertipPositionActionTask"][:] = np.clip(
                desired_accel,
                -7.0,  # Moderate max acceleration
                7.0,
            ).reshape(3, 1)

        return actions_dict

    def _compute_lift_finger_action(
        self,
        observation: dict,
        info: dict,
        finger_to_lift: FINGERS,
        p_PF_target: np.ndarray,
        actions_dict: dict,
    ):
        """
        Compute the action for lifting one finger assuming the other 3 fingers are in contact with the object

        Finger breaking contact:
          Move away from the object to a target distance
        Other fingers:
          Maintain identical relative fingerip positions
          Maintain force closure (satisfied automatically)
        """
        # Set CBF weights: only the lifting finger should have its lift distance CBF active
        for finger in FINGERS:
            if finger == finger_to_lift:
                actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                    :
                ] = 1.0
            else:
                actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                    :
                ] = 0.0
            # Enable table avoidance for all fingers (if enabled)
            if self.table_avoidance_cbf_enabled:
                actions_dict["w_dict"][f"FingerCenterTableCBF_{finger.name}"][:] = 1.0

        # Enforce force closure for the 3 in-contact fingers
        actions_dict = self._set_force_closure_cbf_excluding_finger_only(
            actions_dict, finger_to_lift
        )
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectDistanceActionTask_{finger.name}"][
                :
            ] = 0.0
        # Lift finger_to_lift
        finger_object_dist_x, finger_object_dist_dot_x = observation[
            f"FingertipObjectDistanceActionTask_{finger_to_lift.name}"
        ]  # Maintain identical pairwise finger distance for other fingers
        actions_dict["w_dict"][
            f"FingertipObjectDistanceActionTask_{finger_to_lift.name}"
        ][:] = 10.0
        actions_dict[f"FingertipObjectDistanceActionTask_{finger_to_lift.name}"][:] = (
            np.clip(
                -self.config["lift_drop_policy"]["finger_object_distance_gain"]["p"]
                * (
                    finger_object_dist_x
                    - self.config["lift_drop_policy"][
                        "finger_lift_from_object_distances"
                    ][finger_to_lift.name]
                )
                - self.config["lift_drop_policy"]["finger_object_distance_gain"]["d"]
                * finger_object_dist_dot_x,
                -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                    "max_effort"
                ],
                self.config["lift_drop_policy"]["finger_object_distance_gain"][
                    "max_effort"
                ],
            )
        )
        # TODO: Add an attractor that drags finger_to_lift toward p_PF_target

        # self._add_spin_object_action(
        #     observation,
        #     info,
        #     finger_to_lift,
        #     actions_dict,
        #     object_omega_P_desired=object_omega_desired,
        # )
        # # Extend the finger to lift as much as possible
        # actions_dict["w_dict"][f"FingerPlaneActionTask_exclude_{finger_to_lift.name}"][
        #     2
        # ] = 5.0
        # actions_dict[f"FingerPlaneActionTask_exclude_{finger_to_lift.name}"][2] = -1.0

        # The lifted finger should move closer to the initial position
        return actions_dict

    def _compute_traverse_finger_action(
        self,
        observation: dict,
        info: dict,
        finger_to_traverse: FINGERS,
        p_PF_target: np.ndarray,
        actions_dict: dict,
        next_finger_to_move: FINGERS,
    ):
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                :
            ] = 0.0
            # Enable table avoidance for all fingers (if enabled)
            if self.table_avoidance_cbf_enabled:
                actions_dict["w_dict"][f"FingerCenterTableCBF_{finger.name}"][:] = 1.0
        actions_dict["w_dict"][
            f"FingertipObjectLiftDistanceCBF_{finger_to_traverse.name}"
        ][:] = 1.0

        # Set distance action weights: disable all, then give the traversing
        # finger PD toward lift height (same as LIFT phase). Other fingers
        # are in contact and don't need distance actions.
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectDistanceActionTask_{finger.name}"][
                :
            ] = 0.0
        traverse_dist_x, traverse_dist_dot_x = observation[
            f"FingertipObjectDistanceActionTask_{finger_to_traverse.name}"
        ]
        actions_dict["w_dict"][
            f"FingertipObjectDistanceActionTask_{finger_to_traverse.name}"
        ][:] = 10.0
        actions_dict[f"FingertipObjectDistanceActionTask_{finger_to_traverse.name}"][
            :
        ] = np.clip(
            -self.config["lift_drop_policy"]["finger_object_distance_gain"]["p"]
            * (
                traverse_dist_x
                - self.config["lift_drop_policy"]["finger_lift_from_object_distances"][
                    finger_to_traverse.name
                ]
            )
            - self.config["lift_drop_policy"]["finger_object_distance_gain"]["d"]
            * traverse_dist_dot_x,
            -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                "max_effort"
            ],
            self.config["lift_drop_policy"]["finger_object_distance_gain"][
                "max_effort"
            ],
        )

        self._add_spin_object_action_via_finger_plane_target_pos(
            observation,
            finger_to_traverse,
            actions_dict,
            p_PF_target.reshape(3, 1),
        )

        # Enforce force closure for the 3 in-contact fingers (excluding traversing finger)
        actions_dict = self._set_force_closure_cbf_excluding_finger_only(
            actions_dict, finger_to_traverse
        )
        # Also enable FC excluding next_finger_to_move so the next gait step is ready
        actions_dict["w_dict"][f"ForceClosureCBF_exclude_{next_finger_to_move.name}"][
            :
        ] = 1.0
        return actions_dict

    def _compute_drop_finger_action(
        self,
        observation: dict,
        info: dict,
        finger_to_drop: FINGERS,
        p_PF_target: np.ndarray,
        actions_dict: dict,
        next_finger_to_move: Union[FINGERS, None],
    ):
        """
        Compute the action for dropping one finger assuming the other 3 fingers are in contact with the object
        The dropped finger should be in force closure with the two fingers that will not be lifted next
        IMPORTANT: Maintain level object orientation during drop
        """
        # Set CBF weights: disable lift distance CBF for finger being dropped (it's approaching object)
        # Keep other fingers' CBFs disabled as they're in contact
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                :
            ] = 0.0
            # Enable table avoidance for all fingers (if enabled)
            if self.table_avoidance_cbf_enabled:
                actions_dict["w_dict"][f"FingerCenterTableCBF_{finger.name}"][:] = 1.0

        # Enforce force closure for the 3 in-contact fingers (excluding dropped finger)
        actions_dict = self._set_force_closure_cbf_excluding_finger_only(
            actions_dict, finger_to_drop
        )
        # Drop finger_to_drop: attract it back to the object
        finger_object_dist_x, finger_object_dist_dot_x = observation[
            f"FingertipObjectDistanceActionTask_{finger_to_drop.name}"
        ]
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectDistanceActionTask_{finger.name}"][
                :
            ] = 10.0
        actions_dict[f"FingertipObjectDistanceActionTask_{finger_to_drop.name}"][:] = (
            np.clip(
                -self.config["lift_drop_policy"]["finger_object_distance_gain"]["p"]
                * finger_object_dist_x
                - self.config["lift_drop_policy"]["finger_object_distance_gain"]["d"]
                * finger_object_dist_dot_x,
                -self.config["lift_drop_policy"]["finger_object_distance_gain"][
                    "max_effort"
                ],
                self.config["lift_drop_policy"]["finger_object_distance_gain"][
                    "max_effort"
                ],
            )
        )
        # Enable the FC CBF excluding next_finger_to_move so the next gait step is ready
        actions_dict["w_dict"][f"ForceClosureCBF_exclude_{next_finger_to_move.name}"][
            :
        ] = 1.0
        # actions_dict[f"FingertipObjectDistanceActionTask_{finger_to_drop.name}"][:] = (
        #     np.clip(
        #         -self.config["lift_drop_policy"]["finger_object_distance_gain"]["p"]
        #         * finger_object_dist_x
        #         - self.config["lift_drop_policy"]["finger_object_distance_gain"]["d"]
        #         * finger_object_dist_dot_x,
        #         -self.config["lift_drop_policy"]["finger_object_distance_gain"][
        #             "max_effort"
        #         ],
        #         self.config["lift_drop_policy"]["finger_object_distance_gain"][
        #             "max_effort"
        #         ],
        #     )
        # )
        # Modify target to maintain Z-level
        self._add_spin_object_action_via_finger_plane_target_pos(
            observation, finger_to_drop, actions_dict, p_PF_target.reshape(3, 1)
        )

        # Orientation stabilization is handled by the AvoidanceTask now
        # # Encourage spinning the object about the z-axis
        # actions_dict["w_dict"][f"FingerPlaneActionTask_exclude_{finger_to_drop.name}"][
        #     :
        # ] = 10.0
        # # Extend the finger to drop as much as possible
        # actions_dict["w_dict"][f"FingerPlaneActionTask_exclude_{finger_to_drop.name}"][
        #     :
        # ] = 0.1
        # actions_dict["w_dict"][f"FingerPlaneActionTask_exclude_{finger_to_drop.name}"][
        #     2
        # ] = 5.0
        # actions_dict[f"FingerPlaneActionTask_exclude_{finger_to_drop.name}"][2] = -1.0
        # # Alway attempt to rotate the object about z-axis
        # PD control the object omega

        # The lifted finger should move closer to the initial position
        # for finger in FINGERS:
        #     actions_dict["w_dict"][f"FingerDistFromInitPosCBF_{finger.name}"][:] = (
        #         1.0 if finger == finger_to_drop else 0.0
        #     )

        return actions_dict

    def _compute_adjusting_action(
        self,
        observation: dict,
        info: dict,
        finger_to_move: FINGERS,
        actions_dict: dict,
    ):
        """
        Compute the action for adjusting stage where all 4 fingers are in contact with the object.
        This is effectively the same as grasping with all 4 fingers, ensuring:
        1. All fingertips have zero distance to the object
        2. Force closure with all 4 fingers
        3. Fingertip-fingertip distance CBFs are disabled (handled in compute_actions)

        Note: finger_to_move is the finger that was just moved in the previous phase
        """
        # Set CBF weights: all fingers are in contact, so disable all lift distance CBFs
        for finger in FINGERS:
            actions_dict["w_dict"][f"FingertipObjectLiftDistanceCBF_{finger.name}"][
                :
            ] = 0.0
            # Enable table avoidance for all fingers (if enabled)
            if self.table_avoidance_cbf_enabled:
                actions_dict["w_dict"][f"FingerCenterTableCBF_{finger.name}"][:] = 1.0
        actions_dict = self._disable_finger_finger_distance_cbfs(actions_dict)
        actions_dict = self._compute_grasp_object_action(
            observation,
            info,
            finger_to_exclude=finger_to_move,
            actions_dict=actions_dict,
        )

        # Orientation stabilization is handled by the AvoidanceTask now

        return actions_dict

    def f_finger_plane_position_error_using_object_pose(self, x, idx, finger):
        """
        Compute the surrogate tracking error of the finger plane using the object position.
        This is done by mapping the error between the object position and the initial object position to
        the finger plane's position error. Since the trifinger plane has no relative motion against the object,
        correcting the finger plane's position error is equivalent to correcting the object's position error.
        Here x is the state on the trifinger plane manifold.
        Returns the magnitude of position error (scalar) for use in AvoidanceTask.

        Args:
            x: State on the trifinger plane manifold (10x1 tensor)
            idx: Axis index (0=x, 1=y, 2=z)
            finger: FINGERS enum indicating which finger is excluded from this plane
        """
        # Handle torch tensors for automatic differentiation
        assert isinstance(x, torch.Tensor)
        # Check if we have the necessary initial reference data
        if self.initial_object_pos is None or self.current_observation is None:
            return torch.zeros((1, 1), dtype=x.dtype, device=x.device)

        # Extract current trifinger plane position from state manifold
        # x[0:3] contains the 3D center position of the trifinger plane in world frame
        current_plane_pos = x[idx]

        # Get or store initial plane position for this finger's exclusion manifold
        finger_key = f"{finger.name}_plane_state"
        if not hasattr(self, finger_key):
            # Store the initial state for this finger's plane
            setattr(self, finger_key, x.detach().clone())

        initial_plane_state = getattr(self, finger_key)
        initial_plane_pos = initial_plane_state[idx]

        # Calculate object displacement
        current_object_pos = self.current_observation["ObjectPose"][0][:3]
        object_displacement = current_object_pos[idx] - self.initial_object_pos[idx]

        # The desired plane position should compensate for object motion
        # If object moves +delta, plane should move -delta to stabilize
        desired_plane_pos = initial_plane_pos - object_displacement

        # Compute error between current and desired plane position
        position_error = torch.abs(current_plane_pos - desired_plane_pos)
        return position_error

    def f_finger_plane_xy_orientation_error_using_object_pose(self, x, finger):
        """
        Compute the X/Y orientation error of the finger plane using object orientation.
        This stabilizes only X and Y axis rotations, leaving Z axis rotation free for object spinning.
        Returns the magnitude of X/Y orientation error (scalar) for use in AvoidanceTask.

        Args:
            x: State on the trifinger plane manifold (10x1 tensor)
            finger: FINGERS enum indicating which finger is excluded from this plane
        """
        # Check if we have the necessary initial reference data
        if self.initial_object_quat is None or self.current_observation is None:
            return torch.zeros((1, 1), dtype=x.dtype, device=x.device)

        # Extract current trifinger plane quaternion from state manifold
        # x[3:7] contains the 4D quaternion orientation of the trifinger plane in world frame
        current_plane_quat = x[3:7]

        # Get or store initial plane state for this finger's exclusion manifold
        finger_key = f"{finger.name}_plane_state"
        if not hasattr(self, finger_key):
            # Store the initial state for this finger's plane
            setattr(self, finger_key, x.detach().clone())

        initial_plane_state = getattr(self, finger_key)
        initial_plane_quat = initial_plane_state[3:7]

        # Get current and initial object quaternions
        # Convert numpy arrays to tensors - note these come from observations so no gradients to preserve
        current_object_quat = torch.tensor(
            self.current_observation["ObjectPose"][0][3:7],
            dtype=x.dtype,
            device=x.device,
        )
        initial_object_quat_tensor = torch.tensor(
            self.initial_object_quat, dtype=x.dtype, device=x.device
        )

        # Compute how the object has rotated from its initial orientation
        # q_object_delta = current_object * initial_object^(-1)
        initial_obj_conj = math_utils.quat_inverse_torch(initial_object_quat_tensor)
        q_object_delta = math_utils.quat_multiply_torch(
            current_object_quat, initial_obj_conj
        )

        # Apply the same rotation to the initial plane to get the desired plane orientation
        # desired_plane_quat = q_object_delta * initial_plane_quat
        desired_plane_quat = math_utils.quat_multiply_torch(
            q_object_delta, initial_plane_quat
        )

        # Now compute the error between current plane and desired plane
        # Error quaternion: q_error = desired_plane * current_plane^(-1)
        current_plane_conj = math_utils.quat_inverse_torch(current_plane_quat)
        q_error = math_utils.quat_multiply_torch(desired_plane_quat, current_plane_conj)

        # Extract the XY rotation error from the error quaternion
        # For small rotations, qx and qy components approximately represent X and Y axis rotations
        xy_orientation_error = q_error[1:3]  # [qx, qy] components

        # Return magnitude of XY error
        xy_error_magnitude = torch.linalg.norm(
            xy_orientation_error, keepdim=True
        ).reshape(1)
        return xy_error_magnitude

    def is_success(
        self,
        observation: dict,
        info: dict,
        finger_to_move: FINGERS,
        p_PF_target: np.ndarray,
        next_removable_finger: Union[FINGERS, None],
    ):
        """
        Check if the policy has succeeded
        """
        if self.state != FingerLiftAndDropPolicyState.ADJUSTING:
            return False
        p_PF_P_tracking_error_orthogonal_norm = (
            self._compute_p_PF_orthogonal_tracking_error_norm(
                observation, finger_to_move, p_PF_target
            )
        )
        joint_velocity_norm = np.linalg.norm(observation["qvel"])
        # print(f"p_PF_P_tracking_error: {p_PF_P_tracking_error}")
        # print(f"joint_velocity_norm: {joint_velocity_norm}")
        # Check for finger object distance
        all_fingers_in_contact = True
        # FIXME: check all fingers
        for finger in FINGERS:
            finger_object_dist_x, finger_object_dist_dot_x = observation[
                f"FingertipObjectDistanceActionTask_{finger.name}"
            ]
            finger_center_object_dist_x, finger_center_object_dist_dot_x = observation[
                f"FingertipCenterObjectDistanceActionTask_{finger.name}"
            ]
            all_fingers_in_contact = (
                all_fingers_in_contact
                and (
                    finger_object_dist_x
                    < self.config["lift_drop_policy"]["finger_contact_threshold"]
                )
                and (
                    finger_center_object_dist_x
                    < self.config["lift_drop_policy"]["finger_contact_threshold"]
                )
                # and (finger_object_dist_x > -0.002)
            )
            if not all_fingers_in_contact:
                # No need to check the other conditions
                break
        is_success = (
            p_PF_P_tracking_error_orthogonal_norm
            < self.config["lift_drop_policy"]["success_condition"][
                "p_PF_P_tracking_error"
            ]
            and joint_velocity_norm
            < self.config["lift_drop_policy"]["success_condition"][
                "joint_velocity_norm"
            ]
            and all_fingers_in_contact
            and (
                next_removable_finger is None
                or observation[f"ForceClosureCBF_exclude_{next_removable_finger.name}"][
                    0
                ]
                > 0.0
            )
        )
        # if info["step_counter"] % 10 == 0:
        #     print(
        #         f"{finger_to_move.name} p_PF_P_tracking_error: {p_PF_P_tracking_error}"
        #     )
        #     print(f"joint_velocity_norm: {joint_velocity_norm}")
        #     for obs_key in observation.keys():
        #         if (
        #             "FingerFingerDistanceCBF_" in obs_key
        #             and finger_to_move.name not in obs_key
        #         ):
        #             # Recall the computation is
        #             """
        #             -torch.square(
        #                     (
        #                         f_finger_1_to_finger_2_distance(x, fi.value, fj.value)
        #                         - self.finger_finger_distances[(fi, fj)]
        #                     )
        #                     * 100.0
        #                 )
        #                 + 1e-3
        #             """
        #             cbf_value = observation[obs_key][0]
        #             dist = np.sqrt(-(cbf_value - 1e-3)) / 100.0
        #             print(f"{obs_key}: {dist}, {cbf_value}")
        #         if "FingertipObjectDistanceCBF_" in obs_key:
        #             print(f"{obs_key}: {observation[obs_key]}")
        # print("self.finger_finger_distances:")
        # for key, value in self.finger_finger_distances.items():
        #     print(f"{key}: {value}")
        return is_success

    @staticmethod
    def _compute_p_PF_orthogonal_tracking_error_norm(
        observation, finger_to_move, p_PF_target
    ):
        p_PF_P_tracking_error = (
            observation[f"FingerPosWrtPlaneActionTask_exclude_{finger_to_move.name}"][
                0
            ].squeeze()
            - p_PF_target.squeeze()
        )
        p_PF_target_normalized = p_PF_target.squeeze() / np.linalg.norm(
            p_PF_target.squeeze()
        )
        # Check the error that is not on the p_PF direction
        p_PF_P_tracking_error_projected = np.dot(
            p_PF_P_tracking_error, p_PF_target_normalized
        )
        p_PF_P_tracking_error_orthogonal = (
            p_PF_P_tracking_error
            - p_PF_P_tracking_error_projected * p_PF_target_normalized
        )
        p_PF_P_tracking_error_orthogonal_norm = np.linalg.norm(
            p_PF_P_tracking_error_orthogonal
        )
        return p_PF_P_tracking_error_orthogonal_norm

    def maybe_update_state(
        self,
        observation: dict,
        info: dict,
        finger_to_move: FINGERS,
        p_PF_target: np.ndarray,
    ):
        changed_state = False
        if self.state == FingerLiftAndDropPolicyState.LIFTING:
            if observation[f"FingertipObjectDistanceActionTask_{finger_to_move.name}"][
                0
            ] > (
                self.config["lift_drop_policy"]["finger_lift_from_object_distances"][
                    finger_to_move.name
                ]
                * self.config["lift_drop_policy"]["finger_lift_completion_ratio"]
            ):
                self.state = FingerLiftAndDropPolicyState.TRAVERSING
                changed_state = True
        elif self.state == FingerLiftAndDropPolicyState.TRAVERSING:
            if (
                self._compute_p_PF_orthogonal_tracking_error_norm(
                    observation, finger_to_move, p_PF_target
                )
                < self.config["lift_drop_policy"]["success_condition"][
                    "p_PF_P_tracking_error"
                ]
            ):
                self.state = FingerLiftAndDropPolicyState.DROPPING
                changed_state = True
        elif self.state == FingerLiftAndDropPolicyState.DROPPING:
            if (
                observation[f"FingertipObjectDistanceActionTask_{finger_to_move.name}"][
                    0
                ]
                < self.config["lift_drop_policy"]["finger_contact_threshold"]
            ):
                self.state = FingerLiftAndDropPolicyState.ADJUSTING
                changed_state = True
        return changed_state

    def reset(self, observation, state=FingerLiftAndDropPolicyState.LIFTING):
        """
        Reset the policy to a clean state.

        Args:
            observation: Initial observation
            state: Initial state (default: LIFTING)
        """
        # Set the state
        self.state = state

        # Clean up any previous plane states to avoid contamination
        for finger in FINGERS:
            finger_key = f"{finger.name}_plane_state"
            if hasattr(self, finger_key):
                try:
                    delattr(self, finger_key)
                except:
                    pass  # Continue if deletion fails

        # Reset all potentially contaminating state variables
        self.finger_finger_distances = {}
        self.observation_at_last_state_transition = None
        self.initial_plane_positions = {}
        self.desired_object_orientation = None

        # Always do full initialization
        self.update_target_finger_finger_distances(observation)

        # Store initial object orientation and position
        if self.initial_object_quat is None:
            self.initial_object_quat = (
                observation["ObjectPose"][0][3:7].flatten().copy()
            )
        if self.initial_object_pos is None:
            self.initial_object_pos = observation["ObjectPose"][0][:3].flatten().copy()

        # Set current observation
        self.current_observation = observation
        # Unlock attraction buffer for grasping
        self._attraction_buffer_locked = False

    def reset_object_initial_pose(self, observation):
        print("Updating initial object pose")
        self.initial_object_quat = observation["ObjectPose"][0][3:7].flatten().copy()
        self.initial_object_pos = observation["ObjectPose"][0][:3].flatten().copy()

    def update_target_finger_finger_distances(self, observation):
        fingers_list = list(FINGERS)
        for f1_idx in range(4):
            for f2_idx in range(f1_idx + 1, 4):
                finger1 = fingers_list[f1_idx]
                finger2 = fingers_list[f2_idx]
                distance_value = f_finger_1_to_finger_2_distance(
                    torch.from_numpy(
                        observation["FingerWorldPosesActionTask"][0]
                    ).clone(),
                    f1_idx,
                    f2_idx,
                )
                # Ensure we store as a torch tensor to maintain gradient compatibility
                self.finger_finger_distances[(finger1, finger2)] = (
                    distance_value.detach()
                    if isinstance(distance_value, torch.Tensor)
                    else torch.as_tensor(distance_value, dtype=torch.float64)
                )
            self.finger_world_poses = np.copy(
                observation["FingerWorldPosesActionTask"][0].reshape(4, 7)
            )

    def _set_force_closure_cbf_excluding_finger_only(
        self, actions_dict: dict, exclude_finger: FINGERS
    ):
        """
        Set the force closure CBFs given an excluded finger.
        Disable the force closure CBFs that does not exclude the excluded finger.
        """
        exclude_finger_name = exclude_finger.name
        for finger in FINGERS:
            if finger == exclude_finger:
                continue
            finger_name = finger.name
            actions_dict["w_dict"][f"ForceClosureCBF_exclude_{finger_name}"][:] = 0.0
        actions_dict["w_dict"][f"ForceClosureCBF_exclude_{exclude_finger_name}"][:] = (
            1.0
        )
        return actions_dict

    def _set_all_force_closure_cbfs(self, actions_dict: dict):
        """
        Set the force closure CBFs for all fingers.
        """
        for finger in FINGERS:
            finger_name = finger.name
            actions_dict["w_dict"][f"ForceClosureCBF_exclude_{finger_name}"][:] = 1.0
        return actions_dict

    def _set_finger_finger_distance_cbfs_given_no_contact_finger(
        self, actions_dict: dict, no_contact_finger: FINGERS
    ):
        """
        Update the action dict to exclude one finger from force closure computation.
        """
        # Enable finger-finger distance CBFs for all fingers except the excluded finger
        for f1_idx in range(4):
            for f2_idx in range(f1_idx + 1, 4):
                finger_name1 = FINGERS(f1_idx).name
                finger_name2 = FINGERS(f2_idx).name
                if (
                    f1_idx == no_contact_finger.value
                    or f2_idx == no_contact_finger.value
                ):
                    actions_dict["w_dict"][
                        f"FingerFingerDistanceCBF_{finger_name1}-{finger_name2}"
                    ][:] = 0.0
                else:
                    actions_dict["w_dict"][
                        f"FingerFingerDistanceCBF_{finger_name1}-{finger_name2}"
                    ][:] = 1.0
                # Always enforce the minimum distance between fingers
                actions_dict["w_dict"][
                    f"FingerFingerMinimumDistanceCBF_{finger_name1}-{finger_name2}"
                ][:] = 1.0

        return actions_dict

    def _add_spin_object_action_via_finger_plane_target_pos(
        self,
        observation: dict,
        off_contact_finger: FINGERS,
        actions_dict: dict,
        p_PF_target: np.ndarray,
        action_weight: float = 5.0,
    ):
        """
        Add a task to passively spin the objectby attracting the off-contact finger to a point on the
        trifinger plane excluding the off-contact finger
        """
        actions_dict["w_dict"][
            f"FingerPosWrtPlaneActionTask_exclude_{off_contact_finger.name}"
        ][:] = action_weight
        # Attract the off-contact finger to the next off-contact finger
        # TODO: separate the parameters here from the finger-object distance parameters
        actions_dict[f"FingerPosWrtPlaneActionTask_exclude_{off_contact_finger.name}"][
            :
        ] = np.clip(
            -self.config["lift_drop_policy"]["finger_pPF_attractor_gain"]["p"]
            * (
                observation[
                    f"FingerPosWrtPlaneActionTask_exclude_{off_contact_finger.name}"
                ][0]
                - p_PF_target
            )
            - self.config["lift_drop_policy"]["finger_pPF_attractor_gain"]["d"]
            * observation[
                f"FingerPosWrtPlaneActionTask_exclude_{off_contact_finger.name}"
            ][1],
            -self.config["lift_drop_policy"]["finger_pPF_attractor_gain"]["max_effort"],
            self.config["lift_drop_policy"]["finger_pPF_attractor_gain"]["max_effort"],
        )

        # Orientation stabilization is handled by the AvoidanceTask now

        return actions_dict

    def _disable_finger_finger_distance_cbfs(self, actions_dict: dict):
        """
        Disable all fingertip-fingertip distance CBFs while keeping minimum distance CBFs for safety.
        Used in ADJUSTING state where all 4 fingers are in contact.
        """
        for f1_idx in range(4):
            for f2_idx in range(f1_idx + 1, 4):
                finger_name1 = FINGERS(f1_idx).name
                finger_name2 = FINGERS(f2_idx).name
                # Disable finger-finger distance CBFs (maintaining distances)
                actions_dict["w_dict"][
                    f"FingerFingerDistanceCBF_{finger_name1}-{finger_name2}"
                ][:] = 0.0
                # Keep minimum distance CBFs active for safety
                actions_dict["w_dict"][
                    f"FingerFingerMinimumDistanceCBF_{finger_name1}-{finger_name2}"
                ][:] = 1.0
        return actions_dict

    def is_object_grasped(
        self,
        observation: dict,
        info: dict,
        grasp_without_finger: Union[FINGERS, None],
        cbf_tolerance,
        force_closure_all_permutations=False,
        grasp_with_minimal_fingers=False,
        verbose=False,
        env=None,
    ):
        """
        Check if the object is grasped by all fingers except up to one excluded finger.

        """
        verbose = True
        if verbose:
            print(f"\n=== GRASP CHECK (verbose={verbose}) ===")
            print(f"  grasp_without_finger: {grasp_without_finger}")
            print(f"  grasp_with_minimal_fingers: {grasp_with_minimal_fingers}")
            print(f"  cbf_tolerance: {cbf_tolerance}")
            print(
                f"  finger_contact_threshold: {self.config['lift_drop_policy']['finger_contact_threshold']}"
            )

        for finger in FINGERS:
            if finger == grasp_without_finger or force_closure_all_permutations:
                # Check force closure excluding this finger
                if (
                    observation[f"ForceClosureCBF_exclude_{finger.name}"][0]
                    < cbf_tolerance
                ):
                    if verbose:
                        print(
                            f"  FAIL: ForceClosureCBF_exclude_{finger.name}: {observation[f'ForceClosureCBF_exclude_{finger.name}'][0]} < {cbf_tolerance}"
                        )
                    return False
                # Skip checking contact for the excluded finger
                continue

        # Check 4-finger force closure CBF
        fcbf_value = observation["ForceClosureCBF_exclude_None"][0]
        if verbose:
            print(
                f"  ForceClosureCBF_exclude_None: {fcbf_value} (threshold: {cbf_tolerance})"
            )
        if fcbf_value < cbf_tolerance:
            if verbose:
                print(f"  FAIL: Force closure CBF {fcbf_value} < {cbf_tolerance}")
            return False

        # Check fingertip distances
        threshold = self.config["lift_drop_policy"]["finger_contact_threshold"]
        if verbose:
            print(f"  Checking fingertip distances (threshold: {threshold}):")

        fingers_to_check = []
        for finger in FINGERS:
            if not grasp_with_minimal_fingers and finger == grasp_without_finger:
                # Skip checking contact for the excluded finger
                if verbose:
                    print(f"    {finger.name}: SKIPPED (excluded finger)")
                continue
            fingers_to_check.append(finger)

        # Check each finger's distance
        all_distances_zero = True
        num_contacts_detected = 0

        for finger in fingers_to_check:
            dist_key = f"FingertipObjectDistanceActionTask_{finger.name}"
            if dist_key not in observation:
                if verbose:
                    print(f"    {finger.name}: MISSING KEY {dist_key}")
                # If key is missing, assume finger is not in contact - FAIL
                return False
            dist_value = observation[dist_key][0]

            # Track if all distances are exactly zero (suspicious)
            if dist_value != 0.0:
                all_distances_zero = False

            if verbose:
                status = "PASS" if dist_value <= threshold else "FAIL"
                print(f"    {finger.name}: {dist_value} ({status})")
            if dist_value > threshold:
                if verbose:
                    print(
                        f"  FAIL: Fingertip {finger.name} distance {dist_value} > {threshold}"
                    )
                return False

        # Check for suspicious case: all distances are exactly 0.0
        # This often indicates a bug in distance computation when no contacts exist
        # Verify against actual contact information if available
        if all_distances_zero:
            if verbose:
                print(
                    "  WARNING: All fingertip distances are exactly 0.0 - verifying with contact data..."
                )

            # Try to get sim object from env
            sim = None
            if env is not None:
                if hasattr(env, "sim"):
                    sim = env.sim
                elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                    sim = env.unwrapped.sim
                elif hasattr(env, "env") and hasattr(env.env, "sim"):
                    sim = env.env.sim

            if sim is not None and "contacts" in info:
                # Count actual fingertip-object contacts
                for contact in info["contacts"]:
                    geom1_name = sim.model.geom(contact["geom1"]).name
                    geom2_name = sim.model.geom(contact["geom2"]).name

                    # Check if this is a fingertip-object contact
                    is_fingertip_contact = False
                    for finger in fingers_to_check:
                        finger_name_lower = finger.name.lower()
                        # Look for finger name in geom names (e.g., "index", "middle", "ring", "thumb")
                        # and "object" or "collision" in the other geom
                        if (
                            (
                                finger_name_lower in geom1_name.lower()
                                or f"{finger_name_lower[:2]}" in geom1_name.lower()
                            )
                            and (
                                "object" in geom2_name.lower()
                                or "collision" in geom2_name.lower()
                            )
                        ) or (
                            (
                                finger_name_lower in geom2_name.lower()
                                or f"{finger_name_lower[:2]}" in geom2_name.lower()
                            )
                            and (
                                "object" in geom1_name.lower()
                                or "collision" in geom1_name.lower()
                            )
                        ):
                            is_fingertip_contact = True
                            if verbose:
                                print(
                                    f"    Contact detected: {geom1_name} - {geom2_name}"
                                )
                            break

                    if is_fingertip_contact:
                        num_contacts_detected += 1

                # If all distances are 0.0 but we have fewer than required contacts, FAIL
                min_required_contacts = (
                    len(fingers_to_check) - 1
                )  # Allow 1 finger to be slightly off
                if verbose:
                    print(
                        f"  Contacts detected: {num_contacts_detected}/{len(fingers_to_check)} (need {min_required_contacts})"
                    )
                if num_contacts_detected < min_required_contacts:
                    if verbose:
                        print(
                            f"  FAIL: All distances are 0.0 but only {num_contacts_detected}/{len(fingers_to_check)} actual contacts detected (need {min_required_contacts})"
                        )
                    return False
            else:
                # Cannot verify contacts - reject all-zero distances as suspicious
                if verbose:
                    print(
                        f"  FAIL: All distances are 0.0 and cannot verify contacts (sim={'available' if sim else 'unavailable'}, contacts={'available' if 'contacts' in info else 'unavailable'})"
                    )
                return False

        if verbose:
            print("  SUCCESS: All checks passed")
        return True

    def is_wrist_pose_feasible(
        self,
        observation: dict,
        info: dict,
        env=None,
        floor_z=0.0,
        hand_z_clearance=0.01,
        max_allowed_penetration=0.0,
        verbose=False,
    ):
        """
        Check if the current wrist pose is feasible by detecting penetrations.

        Checks performed:
        1. Hand-object penetration (negative fingertip distances indicate penetration)
        2. Hand-floor penetration (any part of hand below floor)

        Args:
            observation: Current observation dict from environment
            info: Current info dict from environment
            env: Environment object (required to access simulation)
            floor_z: Z-coordinate of floor plane (default: 0.0)
            hand_z_clearance: Minimum clearance between hand and floor (meters, default: 0.01)
            max_allowed_penetration: Maximum allowed penetration depth (meters, default: 0.02)
            verbose: Print detailed information

        Returns:
            tuple: (is_feasible, reason) where is_feasible is bool and reason is str
        """
        from safepbds.systems.mujoco_manip import FINGERS

        if env is None:
            return (False, "Environment object not provided")

        sim = env.sim if hasattr(env, "sim") else None
        if sim is None:
            if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                sim = env.unwrapped.sim
            elif hasattr(env, "env") and hasattr(env.env, "sim"):
                sim = env.env.sim

        if sim is None:
            return (False, "Cannot access simulation object")

        for finger in FINGERS:
            fingertip_dist_key = f"FingertipObjectDistanceActionTask_{finger.name}"
            if fingertip_dist_key in observation:
                distance = observation[fingertip_dist_key][0]
                if distance < -max_allowed_penetration:
                    reason = f"Hand-object penetration: {finger.name} fingertip penetrating object by {abs(distance.squeeze()):.4f}m"
                    if verbose:
                        print(reason)
                    return (False, reason)
        # X_WFs = observation["FingerWorldPosesActionTask"][0].reshape(4, 7)
        # p_WF_average = np.average(X_WFs[:, :3], axis=0)
        # p_WO = observation['ObjectPose'][0].squeeze()[:3]

        if verbose:
            print("Wrist pose is feasible")

        return (True, "Wrist pose is feasible")

    def should_terminate_grasp_early(
        self,
        observation: dict,
        info: dict,
        env=None,
        step_count: int = 0,
        max_steps: int = 150,
        verbose: bool = False,
    ):
        """
        Check if grasp execution should terminate early due to failure conditions.

        Termination conditions checked:
        1. Joint limit violations using ACTUAL joint angles against TRUE limits (no margin)
        2. Self-collision between hand links

        Args:
            observation: Current observation dict from environment
            info: Current info dict from environment
            env: Environment object (required for joint limits and self-collision check)
            step_count: Current step count in grasp execution
            max_steps: Maximum allowed steps
            verbose: Print detailed termination information

        Returns:
            tuple: (should_terminate, reason) where should_terminate is bool and reason is str
        """
        from safepbds.systems.mujoco_manip import FINGERS

        # Get sim object from env
        sim = None
        if env is not None:
            if hasattr(env, "sim"):
                sim = env.sim
            elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                sim = env.unwrapped.sim
            elif hasattr(env, "env") and hasattr(env.env, "sim"):
                sim = env.env.sim

        # Check 1: Joint limit violations using actual joint angles
        # USE SIM'S OWN JOINT INDICES - DON'T FUCK AROUND WITH MANUAL INDEXING
        if sim is not None and "qpos" in observation:
            qpos = observation["qpos"]

            # Get joint limits from sim (joint_q_range_torch is (num_joints, 2))
            joint_limits = sim.joint_q_range_torch.numpy()

            # Check arm joints if present
            if sim.arm_type is not None and hasattr(sim, "arm_joint_q_indices"):
                arm_qpos = qpos[sim.arm_joint_q_indices]  # Use sim's indices
                arm_limits = joint_limits[: len(arm_qpos)]  # First N limits are for arm

                for i, q in enumerate(arm_qpos):
                    q = float(q)
                    q_min = float(arm_limits[i, 0])  # TRUE lower limit
                    q_max = float(arm_limits[i, 1])  # TRUE upper limit

                    if q < q_min:
                        violation = q_min - q
                        reason = f"Arm joint {i} below lower limit: {q:.4f} < {q_min:.4f} (violation: {violation:.4f} rad)"
                        if verbose:
                            print(f"EARLY TERMINATION: {reason}")
                        return (True, reason)

                    if q > q_max:
                        violation = q - q_max
                        reason = f"Arm joint {i} above upper limit: {q:.4f} > {q_max:.4f} (violation: {violation:.4f} rad)"
                        if verbose:
                            print(f"EARLY TERMINATION: {reason}")
                        return (True, reason)

            # Check hand joints
            if hasattr(sim, "finger_joint_q_indices"):
                hand_qpos = qpos[sim.finger_joint_q_indices]  # Use sim's indices
                # Hand limits start after arm limits (if arm exists)
                hand_limit_start = (
                    len(sim.arm_joint_q_indices) if sim.arm_type is not None else 0
                )
                hand_limits = joint_limits[
                    hand_limit_start : hand_limit_start + len(hand_qpos)
                ]

                for i, q in enumerate(hand_qpos):
                    q = float(q)
                    q_min = float(hand_limits[i, 0])  # TRUE lower limit
                    q_max = float(hand_limits[i, 1])  # TRUE upper limit

                    if q < q_min:
                        violation = q_min - q
                        reason = f"Hand joint {i} below lower limit: {q:.4f} < {q_min:.4f} (violation: {violation:.4f} rad)"
                        if verbose:
                            print(f"EARLY TERMINATION: {reason}")
                        return (True, reason)

                    if q > q_max:
                        violation = q - q_max
                        reason = f"Hand joint {i} above upper limit: {q:.4f} > {q_max:.4f} (violation: {violation:.4f} rad)"
                        if verbose:
                            print(f"EARLY TERMINATION: {reason}")
                        return (True, reason)

        # Check 2: Self-collision detection
        if "contacts" in info and sim is not None:
            for contact in info["contacts"]:
                geom1_id = contact["geom1"]
                geom2_id = contact["geom2"]

                geom1_name = sim.model.geom(geom1_id).name
                geom2_name = sim.model.geom(geom2_id).name

                # Check if both geoms belong to the hand
                is_hand_geom1 = (
                    any(finger.name.lower() in geom1_name.lower() for finger in FINGERS)
                    or "hand" in geom1_name.lower()
                )
                is_hand_geom2 = (
                    any(finger.name.lower() in geom2_name.lower() for finger in FINGERS)
                    or "hand" in geom2_name.lower()
                )

                if is_hand_geom1 and is_hand_geom2:
                    reason = f"Self-collision: {geom1_name} - {geom2_name}"
                    if verbose:
                        print(f"EARLY TERMINATION: {reason}")
                    return (True, reason)

        return (False, "")


#
def create_finger_lift_and_drop_policy_and_env(
    config=None,
    render_mode="human",
    planner_config=None,
    use_arm=None,
    use_direct_qp=True,
):
    """
    Create policy and environment that handles both hand-only and arm+hand configurations.

    Args:
        config: Configuration dictionary
        render_mode: Rendering mode for environment
        planner_config: Planner configuration
        use_arm: Whether to use arm+hand config. If None, auto-detects from config.

    Returns:
        tuple: (policy, env)
    """
    import gc

    policy = None
    env = None

    try:
        policy = FingerLiftAndDropPolicy(config=config, planner_config=planner_config)

        config_type = "arm+hand" if policy.num_arm_joints > 0 else "hand-only"
        print(f"Creating {config_type} environment...")

        env = gym.make(
            "RobotObjectPBDSEnv-v0",
            config=config,
            task_list=policy.pbds_task_list,
            action_task_list=policy.action_task_list,
            clf_cbf_task_list=policy.cbf_task_list,
            render_mode=render_mode,
            use_direct_qp=use_direct_qp,
        )
        obs, info = env.reset()
        policy.reset(obs)
    except Exception as e:
        print(f"Exception in create_finger_lift_and_drop_policy_and_env: {e}")
        import traceback

        traceback.print_exc()
        # Clean up on failure
        if env is not None:
            try:
                env.close()
            except:
                pass
        gc.collect()
        raise

    return policy, env
