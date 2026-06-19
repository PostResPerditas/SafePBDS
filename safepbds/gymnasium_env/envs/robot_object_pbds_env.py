import copy
from enum import Enum
from safepbds.systems.mujoco_manip import MujocoManip, FINGERS
from safepbds.systems.mujoco_manip_grasping import MujocoManip as MujocoManipGrasping
from safepbds.systems.mujoco_manip_grasping import FINGERS as FINGERS_GRASPING
import safepbds.utils.math_utils as math_utils
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import safepbds.pbds.pbds_task as pbds_task
import torch
import scipy.spatial.transform
from safepbds.utils import control_utils
import mujoco as mj
import safepbds.systems.mujoco_utils as mujoco_utils


class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3


# from safepbds.gymnasium_env.envs.leap_object import RobotObject


class RobotObjectPBDSEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        config,
        task_list,
        clf_cbf_task_list=[],
        action_task_list=[],
        render_mode=None,
        use_direct_qp=True,
    ):
        self.config = config
        self.use_direct_qp = use_direct_qp
        # Use MujocoManipGrasping when arm is present, MujocoManip otherwise
        if "arm" in config and config.get("arm") is not None:
            self.sim = MujocoManipGrasping(config, render_mode=render_mode)
            self.FINGERS = FINGERS_GRASPING  # Use matching enum for grasping sim
        else:
            self.sim = MujocoManip(config, render_mode=render_mode)
            self.FINGERS = FINGERS  # Use matching enum for regular sim
        self.pbds = pbds_task.PBDS(
            tasks_list=task_list,
            internal_manifold_info=self.sim.get_internal_manifold_info(),
            clf_cbf_tasks_list=clf_cbf_task_list,
            action_tasks_list=action_task_list,
        )

        # Acceleration limits for QP (only when arm is present)
        self.ddot_sigma_max = None
        self.ddot_sigma_min = None
        if self.sim.arm_type is not None:
            arm_accel_limits = None
            hand_accel_limits = None

            # Read arm acceleration limits
            if "arm" in config and "acceleration_limits" in config["arm"]:
                arm_accel_limits = np.array(config["arm"]["acceleration_limits"])

            # Read hand acceleration limits
            if "hand" in config and "acceleration_limits" in config["hand"]:
                hand_accel_limits = np.array(config["hand"]["acceleration_limits"])

            # Build full acceleration limits array if any limits are specified
            if arm_accel_limits is not None or hand_accel_limits is not None:
                hand_dof = 16  # Allegro hand
                arm_dof = 7  # Franka arm

                if arm_accel_limits is None:
                    arm_accel_limits = np.full(arm_dof, np.inf)
                if hand_accel_limits is None:
                    hand_accel_limits = np.full(hand_dof, np.inf)

                full_limits = np.concatenate([arm_accel_limits, hand_accel_limits])
                self.ddot_sigma_max = full_limits
                self.ddot_sigma_min = -full_limits

        """
        Run a dummy computation to populate the dimensions of the tasks
        """
        self.default_qpos = self.sim.data.qpos.copy()
        self.default_qvel = self.sim.data.qvel.copy()
        # For arm+hand, we need the full robot qpos, not just finger qpos
        if self.sim.arm_type is not None:
            # Get arm home position + finger qpos
            arm_qpos = torch.tensor(config["arm"]["home_qpos"], dtype=torch.float64)
            finger_qpos = torch.tensor(
                config["hand"]["finger_qpos"], dtype=torch.float64
            )
            self.default_robot_qpos = torch.cat([arm_qpos, finger_qpos]).view(-1, 1)
            self.default_finger_qpos = finger_qpos.view(-1, 1)
        else:
            # Hand-only
            self.default_finger_qpos = torch.tensor(
                config["hand"]["finger_qpos"], dtype=torch.float64
            ).view(-1, 1)
            self.default_robot_qpos = self.default_finger_qpos
        self.default_finger_qvel = torch.zeros_like(
            self.default_finger_qpos, dtype=torch.float64
        )
        # Run a dummy computation to populate the dimensions of the tasks
        sigma = self.sim.get_current_sigma()
        dot_sigma = self.sim.get_current_dot_sigma()
        try:
            # Create w_dict to disable problematic CBF constraints during initialization
            w_dict = {}
            # Disable finger-object lift distance CBFs since all fingers should be in contact initially
            for finger in self.FINGERS:
                w_dict[f"FingertipObjectLiftDistanceCBF_{finger.name}"] = np.array(
                    [0.0]
                )
                # Also disable force closure CBFs that might be violated initially
                w_dict[f"ForceClosureCBF_exclude_{finger.name}"] = np.array([0.0])

            # Suppress QP failure during initialization as we're just populating dimensions
            self.pbds.compute_ddot_sigma_via_qp(
                sigma,
                dot_sigma,
                w_dict=w_dict,
                suppress_qp_failure=True,
                ddot_sigma_max=self.ddot_sigma_max,
                ddot_sigma_min=self.ddot_sigma_min,
            )
        except Exception as e:
            print(f"Dummy qp computation failed: {e}")
            print(f"Exception type: {type(e)}")
            import traceback

            traceback.print_exc()
        self.non_action_task_space_keys = self.pbds.get_non_action_task_names_and_dims(
            sigma
        )
        self.action_space_keys = self.pbds.get_action_task_names_and_dims(sigma)
        self.observation_space_keys = dict(self.non_action_task_space_keys)
        self.observation_space_keys.update(self.action_space_keys)
        # Use actual robot DOF count (16 for hand-only, 23 for arm+hand)
        self.observation_space_keys["Sigma"] = self.sim.robot_nq
        self.observation_space = spaces.Dict(
            {
                key: spaces.Tuple(
                    [
                        spaces.Box(
                            low=-np.inf, high=np.inf, shape=(dim, 1), dtype=np.float64
                        ),
                        spaces.Box(
                            low=-np.inf, high=np.inf, shape=(dim, 1), dtype=np.float64
                        ),
                    ]
                )
                for key, dim in self.observation_space_keys.items()
            }
        )
        self.observation_space["ObjectPose"] = spaces.Tuple(
            [
                spaces.Box(low=-np.inf, high=np.inf, shape=(7, 1), dtype=np.float64),
                spaces.Box(low=-np.inf, high=np.inf, shape=(6, 1), dtype=np.float64),
            ]
        )
        # Add mesh geometric center observation space (arm+hand only)
        if hasattr(self.sim, "mesh_center_offset_B"):
            self.observation_space["ObjectMeshGeometricCenter"] = spaces.Tuple(
                [
                    spaces.Box(
                        low=-np.inf, high=np.inf, shape=(3, 1), dtype=np.float64
                    ),
                    spaces.Box(
                        low=-np.inf, high=np.inf, shape=(3, 1), dtype=np.float64
                    ),
                ]
            )
        self.observation_space["qpos"] = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.sim.model.nq, 1), dtype=np.float64
        )
        self.observation_space["qvel"] = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.sim.model.nv, 1), dtype=np.float64
        )

        # TODO(wualbert): add bounds to the action space
        self.action_space = spaces.Dict(
            {
                key: spaces.Box(
                    low=-np.inf, high=np.inf, shape=(dim, 1), dtype=np.float64
                )
                for key, dim in self.action_space_keys.items()
            }
        )
        # Add w_dict to the action space
        self.action_space["w_dict"] = spaces.Dict(
            {
                key: spaces.Box(low=0.0, high=np.inf, shape=(dim, 1), dtype=np.float64)
                # CBF doesn't have weighting
                for key, dim in self.pbds.get_all_task_names_and_dims().items()
            }
        )
        # Add fingers in contact to the action space
        self.action_space["FingersInContact"] = spaces.MultiBinary(4)
        # Add object external wrench to the action space
        self.action_space["ObjectPoseDisplacement"] = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6, 1), dtype=np.float64
        )
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.step_counter = 0
        # Template for an action input, with all weights set to -1.0 (use default task weights)
        # CBFs should NOT have weight 0 as that disables them!
        self.action_template = self.action_space.sample()
        for key in self.action_template["w_dict"]:
            if "JointLimitCBF" in key or "FingerFingerMinimumDistanceCBF" in key:
                self.action_template["w_dict"][key][:] = 1.0
            elif "CBF" in key:
                self.action_template["w_dict"][key][:] = 0.0
            else:
                self.action_template["w_dict"][key][:] = -1.0
        for key in self.action_template:
            if key != "w_dict":
                self.action_template[key][:] = np.zeros_like(self.action_template[key])
        self.object_pose_desired = None
        self.pbds_fingertip_p_Ws_desired = self.sim.get_finger_link_geom_pos_quat_WF(
            fingers=[self.FINGERS(i) for i in np.arange(4)],
            link_names=["fingertip"],
        )[:, 0, :3]
        object_pose = self.sim.get_object_center_pos_quat_WE()
        self.p_FO_Ws = np.zeros((4, 3))
        for fi in np.arange(4):
            self.p_FO_Ws[fi, :] = object_pose[:3] - np.average(
                self.pbds_fingertip_p_Ws_desired[np.delete(np.arange(4), fi), :],
                axis=0,
            )
        self.object_R_WO = scipy.spatial.transform.Rotation.from_quat(
            object_pose[3:], scalar_first=True
        ).as_matrix()
        self.fingertip_planes = None
        self.R_FO_Ws = np.tile(np.eye(3), (4, 1, 1))
        self.p_FO_Ws = np.zeros((4, 3))
        self.X_POs = np.tile(np.eye(4), (4, 1, 1))
        self.fingertip_distances = np.zeros((4, 3))

        self.attitude_controller = control_utils.SO3StabilizationController(
            Kp=np.eye(3) * self.config["grasp"]["attitude_control_pd_gain"]["k_p"],
            Kv=np.eye(3) * self.config["grasp"]["attitude_control_pd_gain"]["k_d"],
            a=np.array(self.config["grasp"]["attitude_control_pd_gain"]["a"]),
        )
        self.use_callback = self.config["sim"]["use_callback"]
        try:
            action = self.action_space.sample()
            action["FingersInContact"][:] = np.array([0, 1, 1, 1])
            self.step(action, suppress_qp_failure=True)
            # Reset the simulation
            observation, info = self.reset()
            # FIXME: Somehow the behavior is different before any reset calls.
            self.breakpoint_on_failure = self.config["sim"]["breakpoint_on_failure"]
        except Exception:
            # If initialization fails, clean up the sim before re-raising
            if hasattr(self, "sim") and self.sim is not None:
                try:
                    self.sim.close()
                except:
                    pass
            raise

    def _get_obs(self):
        # Extract the current state and run an autonomous PBDS ddot sigma computation
        # TODO
        sigma = self.sim.get_current_sigma()
        dot_sigma = self.sim.get_current_dot_sigma()
        task_x, task_dot_x = self.pbds.get_tasks_x_dot_x(
            sigma, dot_sigma, return_numpy=True
        )
        obs = {}
        for key in self.observation_space_keys:
            if key != "Sigma":
                # Use cached values if available, otherwise use zeros
                # (CBF tasks with zero weight are not in cache)
                if key in task_x and key in task_dot_x:
                    obs[key] = (task_x[key], task_dot_x[key])
                else:
                    # Provide zero values for missing tasks to satisfy observation space
                    task_dim = self.observation_space_keys[key]
                    obs[key] = (np.zeros((task_dim, 1)), np.zeros((task_dim, 1)))
        obs["Sigma"] = (sigma.detach().cpu().numpy(), dot_sigma.detach().cpu().numpy())
        obs["ObjectPose"] = (
            self.sim.get_object_center_pos_quat_WE().reshape(7, 1),
            self.sim.get_object_center_velocity_WE().reshape(6, 1),
        )
        # Add mesh geometric center for grasp centering heuristic (arm+hand only)
        if hasattr(self.sim, "mesh_center_offset_B"):
            obs["ObjectMeshGeometricCenter"] = (
                self.sim.get_object_mesh_geometric_center_pos_quat_WE()[:3].reshape(
                    3, 1
                ),
                # Velocity (same as body velocity, approximation)
                np.zeros((3, 1)),
            )
        obs["qpos"] = self.sim.data.qpos.reshape(-1, 1)
        obs["qvel"] = self.sim.data.qvel.reshape(-1, 1)
        return obs

    def _get_info(self):
        info = {"step_counter": self.step_counter}
        info["action_template"] = copy.deepcopy(self.action_template)
        return info

    def reset(self, seed=None, options=None):
        # TODO
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        mujoco_utils.copy_mjdata(self.sim.data, self.sim.default_data)
        self.sim.data.ctrl[:] = 0.0
        self.sim.data.qfrc_applied[:] = 0.0
        self.sim.data.xfrc_applied[:] = 0.0
        mujoco_utils.copy_mjdata(self.sim.contact_query_data, self.sim.default_data)
        if options is not None and "qpos" in options:
            self.sim.data.qpos[:] = options["qpos"].squeeze()
        if options is not None and "qvel" in options:
            self.sim.data.qvel[:] = options["qvel"].squeeze()
        self.sim.forward(data=self.sim.data)
        self.pbds.clear_cache()
        # Also clear the contact cache to ensure consistent contact detection
        self.sim.fingertips_object_mjcontact_cache = {}
        self.step_counter = 0
        observation = self._get_obs()
        info = self._get_info()
        if self.use_callback:
            self.sim.set_control_callback(
                self._pbds_control_callback, actions_dict=self.action_template
            )
        current_object_pose = self.sim.get_object_center_pos_quat_WE()
        self.p_FO_Ws = np.zeros((4, 3))
        for fi in np.arange(4):
            self.p_FO_Ws[fi, :] = current_object_pose[:3] - np.average(
                self.pbds_fingertip_p_Ws_desired[np.delete(np.arange(4), fi), :],
                axis=0,
            )
        # Compute the fingertip planes
        self.R_FO_Ws = np.zeros((4, 3, 3))
        self.p_FO_Ws = np.zeros((4, 3))
        object_R_WO = scipy.spatial.transform.Rotation.from_quat(
            current_object_pose[3:], scalar_first=True
        ).as_matrix()
        for fi in np.arange(4):
            Ri_WF_W = scipy.spatial.transform.Rotation.from_quat(
                observation[f"FingerPlaneActionTask_exclude_{self.FINGERS(fi).name}"][
                    0
                ][3:7].squeeze(),
                scalar_first=True,
            ).as_matrix()
            self.R_FO_Ws[fi, :, :] = Ri_WF_W.T @ object_R_WO
            self.p_FO_Ws[fi, :] = (
                current_object_pose[:3]
                - observation[f"FingerPlaneActionTask_exclude_{self.FINGERS(fi).name}"][
                    0
                ][:3].squeeze()
            )
        self.object_R_WO = scipy.spatial.transform.Rotation.from_quat(
            current_object_pose[3:], scalar_first=True
        ).as_matrix()
        for fi in np.arange(4):
            self.X_POs[fi, :, :], self.fingertip_distances[fi, :] = (
                self._compute_X_PO_and_fingertip_pairwise_distances(
                    np.delete(np.arange(4), fi)
                )
            )
        return observation, info

    def _compute_X_PO_and_fingertip_pairwise_distances(
        self,
        contact_fingertip_indices,
        trifinger_plane=None,
        fingertip_p_Ws=None,
        current_object_pose=None,
    ):
        if fingertip_p_Ws is None:
            fingertip_p_Ws = self.sim.get_finger_link_geom_pos_quat_WF(
                fingers=[self.FINGERS(i) for i in contact_fingertip_indices],
                link_names=["fingertip"],
            )[:, 0, :3]
        # compute the pairwise distances between the fingertips
        fingertip_distances = np.zeros(3)
        for i in np.arange(3):
            fingertip_distances[i] = np.linalg.norm(
                fingertip_p_Ws[i, :] - fingertip_p_Ws[i - 1, :]
            )
        # compute the average distance between the fingertips and the object
        if current_object_pose is None:
            current_object_pose = self.sim.get_object_center_pos_quat_WE()
        # # Compute the attitude error
        current_object_R_WO = scipy.spatial.transform.Rotation.from_quat(
            current_object_pose[3:], scalar_first=True
        ).as_matrix()

        if trifinger_plane is None:
            trifinger_plane = math_utils.compute_three_point_plane(
                fingertip_p_Ws[0, :],
                fingertip_p_Ws[1, :],
                fingertip_p_Ws[2, :],
                return_quat=False,
            )
        X_WP = np.eye(4)
        X_WP[:3, :3] = trifinger_plane[1]
        X_WP[:3, 3] = trifinger_plane[0]
        # Compute the object frame
        X_WO = np.eye(4)
        X_WO[:3, :3] = current_object_R_WO
        X_WO[:3, 3] = current_object_pose[:3]
        # Compute the object frame in the trifinger plane frame
        X_PO = np.linalg.inv(X_WP) @ X_WO
        return X_PO, fingertip_distances

    def step(self, action, suppress_qp_failure: bool = False):
        """
        action: dict of {task_name: task_action}, each of which is a 1D tensor of shape (dim,)
        action["w_dict"]: dict of {task_name: task_weight}, each of which is a 1D tensor of shape (dim,)
        """
        # Compute the acceleration of the agent
        self.step_counter += 1
        if self.use_callback:
            self.sim.set_control_callback(
                self._pbds_control_callback, actions_dict=action
            )
            self.sim.step(
                control_hold=self.config["sim"]["control_hold"],
                fingers_in_contact=action["FingersInContact"],
            )
        else:
            sigma = self.sim.get_current_sigma()
            dot_sigma = self.sim.get_current_dot_sigma()
            ddq_desired = (
                self.pbds.compute_ddot_sigma_via_qp(
                    sigma,
                    dot_sigma,
                    actions_dict=action,
                    w_dict=action["w_dict"],
                    suppress_qp_failure=suppress_qp_failure,
                    ddot_sigma_max=self.ddot_sigma_max,
                    ddot_sigma_min=self.ddot_sigma_min,
                    use_direct_qp=self.use_direct_qp,
                )
                .squeeze()
                .detach()
                .numpy()
            )
            all_ddq_desired = np.zeros(self.sim.model.nv)
            # Handle arm and finger joint assignments separately when arm is present
            if self.sim.arm_type is not None:
                # For arm+hand, ddq_desired should already contain all robot DOF (23)
                # The first 7 are arm joints, the next 16 are finger joints
                assert ddq_desired.shape[0] == self.sim.robot_nq
                # Correct: PBDS computed for all DOF
                all_ddq_desired[self.sim.arm_joint_qdot_indices] = ddq_desired[
                    : self.sim.arm_nq
                ]
                all_ddq_desired[self.sim.finger_joint_qdot_indices] = ddq_desired[
                    self.sim.arm_nq :
                ]
            else:
                # No arm, just assign to finger joints
                all_ddq_desired[self.sim.finger_joint_qdot_indices] = ddq_desired

            fingers_in_contact = action["FingersInContact"]
            contact_fingertip_indices = np.where(fingers_in_contact == 1)[0].tolist()
            finger_not_in_contact_index = np.delete(
                np.arange(4), contact_fingertip_indices
            ).squeeze()
            # Compute the expected object acceleration, which is 6 dimensional
            # expected_object_a_WO = self._compute_expected_object_a_WO(
            #     dot_sigma.detach().cpu().numpy(),
            #     ddq_desired,
            #     contact_fingertip_indices,
            # )
            # # Compute the obejct acceleration error from PD control
            # object_velocity_WO = self.sim.get_object_velocity_WE()
            # object_position_WO = self.sim.get_object_pos_quat_WE()[:3]
            # v_WFs = self.sim.get_finger_link_geom_vel_WF(
            #     fingers=[FINGERS(i) for i in contact_fingertip_indices],
            #     link_names=["fingertip"],
            # )[:, 0, :3]

            # trifinger_plane_velocity = np.average(
            #     v_WFs,
            #     axis=0,
            # )
            for _ in range(self.config["sim"]["control_hold"]):
                expected_object_a_WO = np.zeros(6)
                p_gain = 10.0
                d_gain = 5.0
                if (
                    len(contact_fingertip_indices) < 4
                    and len(contact_fingertip_indices) >= 3
                ):
                    # object_velocity_error = trifinger_plane_velocity - object_velocity_WO[:3]
                    fingertip_p_Ws = self.sim.get_finger_link_geom_pos_quat_WF(
                        fingers=[self.FINGERS(i) for i in contact_fingertip_indices],
                        link_names=["fingertip"],
                    )[:, 0, :3]
                    fingertip_v_Ws = self.sim.get_finger_link_geom_vel_WF(
                        fingers=[self.FINGERS(i) for i in contact_fingertip_indices],
                        link_names=["fingertip"],
                    )[:, 0, :3]

                    # current_p_FO_W = object_position_WO - np.average(fingertip_p_Ws, axis=0)
                    # object_position_error = (
                    #     self.p_FO_Ws[np.delete(np.arange(4), contact_fingertip_indices), :]
                    #     - current_p_FO_W
                    # ).squeeze()
                    current_object_pose = self.sim.get_object_center_pos_quat_WE()
                    # # Compute the attitude error
                    trifinger_plane = math_utils.compute_three_point_plane(
                        fingertip_p_Ws[0, :],
                        fingertip_p_Ws[1, :],
                        fingertip_p_Ws[2, :],
                        return_quat=False,
                    )
                    R_WP = trifinger_plane[1]

                    current_X_PO, current_fingertip_distances = (
                        self._compute_X_PO_and_fingertip_pairwise_distances(
                            contact_fingertip_indices,
                            trifinger_plane,
                            fingertip_p_Ws,
                            current_object_pose,
                        )
                    )

                    # Compare against self.X_POs and self.fingertip_distances
                    p_PO_error = (
                        self.X_POs[finger_not_in_contact_index][:3, 3]
                        - current_X_PO[:3, 3]
                    )
                    expected_object_a_WO[3:] = self.attitude_controller.compute_control(
                        current_X_PO[:3, :3],  # Current orientation
                        np.zeros((3, 1)),  # TODO: compute the target velocity
                        self.X_POs[
                            finger_not_in_contact_index, :3, :3
                        ],  # Target orientation
                    ).squeeze()
                    expected_object_a_WO[:3] = R_WP @ p_PO_error * p_gain
                    # Velocity damping
                    fingertip_v_Ws_avg = np.average(fingertip_v_Ws, axis=0)
                    expected_object_a_WO[:3] += (
                        fingertip_v_Ws_avg - self.sim.data.qvel[:3]
                    ) * d_gain
                else:
                    # Damp the object velocity
                    expected_object_a_WO = self.sim.data.qvel[:6] * -d_gain
                # Solve inverse dynamics

                self.sim.data.qacc[:6] = expected_object_a_WO.squeeze().copy()
                # Handle arm and finger joint assignments separately when arm is present
                if self.sim.arm_type is not None:
                    # Split the ddq_desired between arm and finger joints
                    self.sim.data.qacc[self.sim.arm_joint_qdot_indices] = ddq_desired[
                        : self.sim.arm_nq
                    ]
                    self.sim.data.qacc[self.sim.finger_joint_qdot_indices] = (
                        ddq_desired[self.sim.arm_nq :]
                    )
                else:
                    # No arm, just assign to finger joints
                    self.sim.data.qacc[self.sim.finger_joint_qdot_indices] = ddq_desired
                mj.mj_inverse(self.sim.model, self.sim.data)
                # Handle control based on actuator type
                # Both arm and hand use torque control, so extract torques from qfrc_inverse
                # and send them to actuators via ctrl
                if self.sim.arm_type is not None:
                    # Extract joint torques from inverse dynamics result
                    # qfrc_inverse contains: [object(6), arm(7), hand(16)]
                    # We need to send arm and hand torques to their actuators
                    arm_torques = self.sim.data.qfrc_inverse[
                        self.sim.arm_joint_qdot_indices
                    ]
                    hand_torques = self.sim.data.qfrc_inverse[
                        self.sim.finger_joint_qdot_indices
                    ]

                    # Send torques to actuators (actuators are configured with gain=1.0)
                    # Arm actuators are first (indices 0:arm_nq)
                    self.sim.data.ctrl[: self.sim.arm_nq] = arm_torques
                    # Hand actuators follow (indices arm_nq:arm_nq+16)
                    self.sim.data.ctrl[self.sim.arm_nq : self.sim.arm_nq + 16] = (
                        hand_torques
                    )

                    # Apply object forces directly (object has no actuators)
                    self.sim.data.qfrc_applied[:] = 0.0
                    self.sim.data.qfrc_applied[:6] = self.sim.data.qfrc_inverse[:6]
                else:
                    # Original behavior for hand-only: apply all forces via qfrc_applied
                    self.sim.data.qfrc_applied = self.sim.data.qfrc_inverse
                    self.sim.data.ctrl[:] = 0.0
                # self.sim.data.ctrl[:] = 0.0
                # if len(contact_fingertip_indices) >= 3:
                #     impedance_fingertip_actions = (
                #         self._compute_impedance_fingertip_actions(
                #             fingertip_p_Ws_desired, contact_fingertip_indices
                #         )
                #     )  # 16x1
                #     # print("impedance_fingertip_actions", impedance_fingertip_actions)
                #     # Override the control of fingers_in_contact with impedance control
                #     for _, finger_idx in enumerate(contact_fingertip_indices):
                #         self.sim.data.ctrl[4 * finger_idx : 4 * (finger_idx + 1)] = (
                #             impedance_fingertip_actions[
                #                 4 * finger_idx : 4 * (finger_idx + 1)
                #             ]
                #         )
                # impedance_fingertip_actions = self._compute_impedance_fingertip_actions(
                #     fingertip_p_Ws_desired, np.arange(4)
                # )  # 16x1
                # # print("impedance_fingertip_actions", impedance_fingertip_actions)
                # # Override the control of fingers_in_contact with impedance control
                # for _, finger_idx in enumerate(np.arange(4)):
                #     self.sim.data.ctrl[4 * finger_idx : 4 * (finger_idx + 1)] = (
                #         impedance_fingertip_actions[
                #             4 * finger_idx : 4 * (finger_idx + 1)
                #         ]
                #     )
                self.sim.step(
                    control_hold=1, fingers_in_contact=action["FingersInContact"]
                )
                # if len(contact_fingertip_indices) >= 3:
                #     for _, finger_idx in enumerate(contact_fingertip_indices):
                #         self.sim.data.ctrl[
                #             4 * finger_idx : 4 * (finger_idx + 1)
                #         ] -= impedance_fingertip_actions[
                #             4 * finger_idx : 4 * (finger_idx + 1)
                #         ]
        observation = self._get_obs()
        info = self._get_info()
        reward = 0  # TODO
        terminated = False
        # for finger in FINGERS:
        #     if (
        #         observation[f"FingertipObjectDistanceActionTask_{finger.name}"][0]
        #         < -0.005
        #     ):
        #         terminated = True
        #         break
        truncated = False  # TODO
        return observation, reward, terminated, truncated, info

    def _update_pbds_fingertip_p_Ws_desired(self, dot_sigma, ddq_pbds):
        """
        Given the PBDS accelerations, update the desired fingertip positions
        """
        current_fingertip_jacobians = self.sim.get_finger_link_geom_jac_pos_quat_WF(
            fingers=list(self.FINGERS),
            link_names=["fingertip"],
            wrt_quat=False,
        )[:, 0, :3]  # len(contact_fingertip_indices) x 3 x 16
        fingertip_acceleration_pbds = (
            current_fingertip_jacobians.reshape(-1, 16) @ ddq_pbds
        ).reshape(-1, 3)
        fingertip_velocity_pbds = (
            current_fingertip_jacobians.reshape(-1, 16) @ dot_sigma
        ).reshape(-1, 3)
        dt = self.sim.dt * self.config["sim"]["control_hold"]
        # Integrate
        self.pbds_fingertip_p_Ws_desired += (
            0.5 * (fingertip_acceleration_pbds * dt**2) + fingertip_velocity_pbds * dt
        )

    def get_object_surface_ray_intersections(self, center_W, directions_W):
        """
        Get the intersection points between rays and the object surface.
        The ray originates from center_W (inside the object) and points in direction_W.
        This calls mj_multiray under the hood.
        https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-multiray
        """
        return self.sim.get_object_surface_ray_intersections(center_W, directions_W)

    def render(self):
        if self.render_mode == "rgb_array":
            raise NotImplementedError

    def close(self):
        """Properly close the environment and clean up resources"""
        try:
            # Use the sim's close method which handles both visualizer and hardware
            if hasattr(self, "sim") and hasattr(self.sim, "close"):
                self.sim.close()
        except Exception:
            pass
