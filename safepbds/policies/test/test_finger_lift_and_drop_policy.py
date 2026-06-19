import inspect
import unittest
import numpy as np
import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
import safepbds.systems.mujoco_utils as mujoco_utils
import copy


# Across a reset/reconstruction the only NON-state field that still differs is
# qfrc_inverse, the transient mj_inverse output buffer (a diagnostic, not part of
# the meaningful simulation state). Inherit is_identical_mjdata's own default
# ignore list (solver/island scratch arrays, incl. the island-tree mapping) so
# this stays in sync with the function, and extend it with "qfrc_inverse".
_DEFAULT_IGNORE_STRS = (
    inspect.signature(mujoco_utils.is_identical_mjdata).parameters["ignore_strs"].default
)
_IGNORE_STRS = tuple(_DEFAULT_IGNORE_STRS) + ("qfrc_inverse",)


class TestFingerLiftAndDropPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures before running any tests."""
        # use_arm=False keeps the whole test in the hand-only MujocoManip path:
        # the policy tags tasks with mujoco_manip.MujocoManipManifoldType, which
        # only matches the manifold-info dict of the hand-only sim the env builds.
        # (An arm+hand config makes the env build a MujocoManipGrasping sim whose
        # manifold-info is keyed by the separate mujoco_manip_grasping enum.)
        config = finger_lift_and_drop_policy.get_config(
            "002_master_chef_can", "right", use_arm=False
        )
        # TODO: enable command line arguments for headless mode
        render_mode = None
        cls.policy, cls.env = (
            finger_lift_and_drop_policy.create_finger_lift_and_drop_policy_and_env(
                config=config, render_mode=render_mode
            )
        )
        np.random.seed(0)
        cls.data_at_construction = copy.copy(cls.env.env.env.sim.data)

    def test_reset(self):
        """Test that the policy resets the environment."""
        observation, info = self.env.reset()
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                self.env.env.env.sim.data,
                self.data_at_construction,
                verbose_level=0,
                ignore_strs=_IGNORE_STRS,
            )
        )
        # Sample random actions
        action_sample = self.env.action_space.sample()
        for _ in range(10):
            observation, info, terminated, truncated, info = (
                self.env.unwrapped.step(action_sample, suppress_qp_failure=True)
            )
        final_data = copy.copy(self.env.env.env.sim.data)
        self.assertFalse(
            mujoco_utils.is_identical_mjdata(
                final_data,
                self.data_at_construction,
                verbose_level=0,
                ignore_strs=_IGNORE_STRS,
            )
        )
        self.env.reset()
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                self.env.env.env.sim.data,
                self.data_at_construction,
                verbose_level=0,
                ignore_strs=_IGNORE_STRS,
            )
        )


if __name__ == "__main__":
    # TODO: figure out how to run this test with arguments and mjpython
    # For now run with
    # mjpython safepbds/policies/test/test_finger_lift_and_drop_policy.py --headless
    unittest.main()
