"""Detect whether the YCB_sim object assets are available for the MuJoCo tests.

The MuJoCo / Gymnasium tests load object meshes and specs from the
``external/YCB_sim`` git submodule. CI installs only ``requirements.txt`` and
does not check out submodules, and a clone made without ``--recurse-submodules``
won't have it either. ``conftest.py`` uses ``YCB_SUBMODULE_AVAILABLE`` to skip
collecting those tests in that case (and ``test_pbds_task`` skips its MujocoManip
class) rather than failing at setup. When the submodule is present, everything
runs. (All other dependencies these tests need -- MuJoCo, torch, etc. -- are in
``requirements.txt``.)
"""

import os

# safepbds/utils/sim_stack.py -> safepbds/utils -> safepbds -> repo root
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

YCB_SUBMODULE_AVAILABLE = os.path.exists(
    os.path.join(_REPO_ROOT, "external", "YCB_sim", "ycb_objects.xml")
)

YCB_SUBMODULE_REASON = (
    "requires the external/YCB_sim git submodule "
    "(git submodule update --init external/YCB_sim)"
)
