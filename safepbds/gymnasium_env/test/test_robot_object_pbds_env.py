import unittest
import numpy as np
import safepbds.gymnasium_env  # noqa: F401  (registers RobotObjectPBDSEnv-v0)
import safepbds.systems.mujoco_utils as mujoco_utils
import mujoco as mj
from safepbds.systems.mujoco_manip import MujocoManip
import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
import copy
import inspect

# use_arm=False keeps the whole test in the hand-only MujocoManip path: the
# policy tags its tasks with mujoco_manip.MujocoManipManifoldType, which only
# matches the manifold-info dict of the hand-only sim the env builds. (An
# arm+hand config makes the env build a MujocoManipGrasping sim whose
# manifold-info is keyed by the separate mujoco_manip_grasping enum, and the
# per-object inverted config is not standalone-loadable: hand.pos == '').
CONFIG = finger_lift_and_drop_policy.get_config(
    "002_master_chef_can", "right", use_arm=False
)

# The gym env's reset()/_get_obs hardcode action tasks named like
# FingerPlaneActionTask_exclude_{FINGER}, FingerWorldPosesActionTask, etc.
# Generic dummy ActionTasks do not satisfy that contract, so the env must be
# built from the real finger-lift policy task lists. We extend the
# is_identical_mjdata default ignore_strs with "qfrc_inverse" -- the mj_inverse
# output buffer, a transient diagnostic that is the only NON-state field that
# differs after step()+reset() -- so reset-determinism assertions stay strict
# on every actual state field.
_DEFAULT_IGNORE_STRS = inspect.signature(
    mujoco_utils.is_identical_mjdata
).parameters["ignore_strs"].default
IGNORE_STRS = tuple(_DEFAULT_IGNORE_STRS) + ("qfrc_inverse",)


class TestRobotObjectPBDSEnv(unittest.TestCase):
    """Test suite for RobotObjectPBDS environment"""

    def setUp(self):
        """Set up test fixtures before each test method"""
        # Build the env via the real finger-lift policy in the hand-only path so
        # the env's hardcoded action-task names are satisfied.
        self.policy, self.env = (
            finger_lift_and_drop_policy.create_finger_lift_and_drop_policy_and_env(
                config=CONFIG, render_mode=None
            )
        )
        self.assertIsNotNone(self.env)
        self.data_at_construction = copy.copy(self.env.env.env.sim.data)
        self.control_hold = CONFIG["sim"]["control_hold"]
        self.assertFalse(self.env.env.env.use_callback)

    def tearDown(self):
        """Clean up after each test method"""
        self.env.close()

    def test_get_obs(self):
        """Test if _get_obs returns correct format"""
        # Undo the wrapper
        obs = self.env.env.env._get_obs()
        self.assertIsNotNone(obs)

    def test_get_info(self):
        """Test if _get_info returns correct format"""
        # Undo the wrapper
        info = self.env.env.env._get_info()
        self.assertIsNotNone(info)
        # TODO

    def test_initial_state(self):
        """Test if environment initializes correctly"""
        # Check observation space
        obs, info = self.env.reset()
        self.assertIsNotNone(obs)
        self.assertIsNotNone(info)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                self.data_at_construction,
                self.env.env.env.sim.data,
                verbose_level=0,
                ignore_strs=IGNORE_STRS,
            )
        )
        # TODO

    def test_step(self):
        """Test if step function returns correct format"""
        init_obs = copy.deepcopy(self.env.reset()[0])
        action = self.env.action_space.sample()
        for key in action["w_dict"].keys():
            action["w_dict"][key][:] = 1.0
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Compare the observations, they should not be the same
        for key in ["qpos", "qvel"]:
            self.assertFalse(np.allclose(init_obs[key], obs[key]))
        # Check return types
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)

    def test_step_consistency(self):
        """Test if step function returns consistent results"""
        obs, info = self.env.reset()
        num_steps = 5
        actions = [
            info["action_template"]
        ] * num_steps  # [self.env.action_space.sample() for _ in range(5)]
        data_sequence = [copy.copy(self.env.env.env.sim.data)]
        for i in range(num_steps):
            self.env.step(actions[i])
            data_sequence.append(copy.copy(self.env.env.env.sim.data))
        self.env.reset()
        data_sequence_2 = [copy.copy(self.env.env.env.sim.data)]
        for i in range(num_steps):
            self.env.step(actions[i])
            data_sequence_2.append(copy.copy(self.env.env.env.sim.data))
        for i in range(len(data_sequence)):
            self.assertTrue(
                mujoco_utils.is_identical_mjdata(
                    data_sequence[i],
                    data_sequence_2[i],
                    verbose_level=0,
                    ignore_strs=IGNORE_STRS,
                )
            )

    def test_reset(self):
        """Test if reset function works properly"""
        # Step the env
        init_obs, init_info = copy.deepcopy(self.env.reset())
        for _ in range(5):
            action = self.env.action_space.sample()
            for key in action["w_dict"].keys():
                action["w_dict"][key][:] = 1.0
            # Drive the unwrapped env with graceful QP-failure suppression, as
            # all production callers do: random actions can momentarily make the
            # safety QP infeasible, which is handled (zero accel), not an error.
            self.env.unwrapped.step(action, suppress_qp_failure=True)
        # Reset the env
        reset_obs, reset_info = self.env.reset()
        # Compare against self.initial_obs
        # Take some random actions
        for key in init_obs.keys():
            np.testing.assert_allclose(init_obs[key][0], reset_obs[key][0])
            np.testing.assert_allclose(init_obs[key][1], reset_obs[key][1])
        for key in init_info.keys():
            # Right now the info is just step_counter and action_template
            if key == "step_counter":
                self.assertEqual(init_info[key], reset_info[key])
            elif key == "action_template":
                self.assertEqual(
                    set(init_info[key].keys()), set(reset_info[key].keys())
                )
            else:
                raise ValueError(f"Unknown key: {key}")

    def test_action_space(self):
        """Test if action space is properly defined"""
        action = self.env.action_space.sample()
        self.assertTrue(self.env.action_space.contains(action))

    def test_observation_space(self):
        """Test if observation space is properly defined"""
        obs = self.env.reset()[0]
        self.assertTrue(self.env.observation_space.contains(obs))

    def test_unwrapped_env(self):
        """Test if the behavior matches the unwrapped environment"""
        sim = MujocoManip(CONFIG, render_mode=None)
        # Get the initial state of the unwrapped env
        init_sigma_unwrapped = sim.get_current_sigma()
        init_dot_sigma_unwrapped = sim.get_current_dot_sigma()
        # Get the initial state of the wrapped env
        init_obs, init_info = self.env.reset()
        # Compare the initial states
        np.testing.assert_allclose(init_sigma_unwrapped, init_obs["Sigma"][0])
        np.testing.assert_allclose(init_dot_sigma_unwrapped, init_obs["Sigma"][1])
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                sim.data,
                self.env.env.env.sim.data,
                verbose_level=0,
                ignore_strs=IGNORE_STRS,
            )
        )
        self.assertEqual(self.env.env.env.step_counter, 0)
        self.assertEqual(sim.control_hold, self.control_hold)
        # Take some random actions. The wrapped env's step (hand-only, no
        # callback) drives the sim through an inverse-dynamics object-damping
        # loop rather than a single torque-control step, so the unwrapped sim
        # is driven through the identical computation here to track it
        # bit-for-bit. With FingersInContact all zero, the env takes the
        # no-contact branch: expected_object_a_WO = qvel[:6] * -d_gain.
        d_gain = 5.0
        for step_counter in range(5):
            action = self.env.action_space.sample()
            # clear w_dict from action so the action is not modified by the wrapped env
            action["w_dict"] = {}
            # Don't set fingers in contact, otherwise the impedance control will be applied
            action["FingersInContact"][:] = 0
            # Step the unwrapped env exactly as the wrapped env does
            ddq_desired = (
                self.env.env.env.pbds.compute_ddot_sigma_via_qp(
                    sim.get_current_sigma(),
                    sim.get_current_dot_sigma(),
                    actions_dict=action,
                    w_dict=action["w_dict"],
                    suppress_qp_failure=True,
                    ddot_sigma_max=self.env.env.env.ddot_sigma_max,
                    ddot_sigma_min=self.env.env.env.ddot_sigma_min,
                    use_direct_qp=self.env.env.env.use_direct_qp,
                )
                .squeeze()
                .detach()
                .numpy()
            )
            self.assertTrue(
                mujoco_utils.is_identical_mjdata(
                    sim.data,
                    self.env.env.env.sim.data,
                    verbose_level=0,
                    ignore_strs=IGNORE_STRS,
                )
            )
            for _ in range(self.control_hold):
                # No-contact branch: damp the object velocity.
                expected_object_a_WO = sim.data.qvel[:6] * -d_gain
                sim.data.qacc[:6] = expected_object_a_WO.squeeze().copy()
                sim.data.qacc[sim.finger_joint_qdot_indices] = ddq_desired
                mj.mj_inverse(sim.model, sim.data)
                sim.data.qfrc_applied = sim.data.qfrc_inverse
                sim.data.ctrl[:] = 0.0
                sim.step(control_hold=1, fingers_in_contact=action["FingersInContact"])
            self.assertFalse(
                mujoco_utils.is_identical_mjdata(
                    sim.data,
                    self.env.env.env.sim.data,
                    verbose_level=0,
                    ignore_strs=IGNORE_STRS,
                )
            )
            # Get the state of the unwrapped env
            sigma_unwrapped = sim.get_current_sigma()
            dot_sigma_unwrapped = sim.get_current_dot_sigma()
            # Step and get the state of the wrapped env
            obs = self.env.unwrapped.step(action, suppress_qp_failure=True)[0]
            self.assertTrue(
                mujoco_utils.is_identical_mjdata(
                    sim.data,
                    self.env.env.env.sim.data,
                    verbose_level=0,
                    ignore_strs=IGNORE_STRS,
                )
            )
            # Compare the states
            np.testing.assert_allclose(sigma_unwrapped, obs["Sigma"][0])
            np.testing.assert_allclose(dot_sigma_unwrapped, obs["Sigma"][1])


if __name__ == "__main__":
    unittest.main()
