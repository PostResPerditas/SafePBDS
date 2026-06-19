"""Pytest configuration for the SafePBDS test suite.

The MuJoCo / Gymnasium tests load objects from the ``external/YCB_sim`` git
submodule. When it is absent -- e.g. in CI, which installs only
``requirements.txt`` and does not check out submodules, or in a clone made
without ``--recurse-submodules`` -- those tests cannot run.

We skip collecting them in that case so the lightweight unit tests (math, PBDS
task tree, utilities) still run and the suite stays green. With the submodule
present, nothing is ignored and every test runs. ``test_pbds_task.py`` is mixed
(mostly lightweight) and guards only its MujocoManip class internally.
"""

from safepbds.utils.sim_stack import YCB_SUBMODULE_AVAILABLE

# Test modules whose setup loads objects from the YCB_sim submodule.
_YCB_SUBMODULE_MODULES = [
    "safepbds/systems/test/test_mujoco_manip.py",
    "safepbds/systems/test/test_mujoco_manip_arm.py",
    "safepbds/gymnasium_env/test/test_robot_object_pbds_env.py",
    "safepbds/policies/test/test_finger_lift_and_drop_policy.py",
    "safepbds/scripts/test_grid_search_planner.py",
]

collect_ignore = [] if YCB_SUBMODULE_AVAILABLE else list(_YCB_SUBMODULE_MODULES)
