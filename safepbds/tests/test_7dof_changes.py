"""
Tests for the 7-DOF arm branch changes:

1. Error scaling helper (_scaled_r3_attractor_f)
2. MuJoCoCollisionCBF safety margin
3. EE reference frame (flange_site on panda-link7)
4. InternalNodeTask.compute_Xi tensordot strategy
5. CBF pole tuning (obs_poles)
"""

import pytest
import torch
import numpy as np
import mujoco as mj

DTYPE = torch.float64


# ============================================================================
# 1. Error scaling helper
# ============================================================================


class TestErrorScaling:
    """Tests for the position error scaling approach in the experiment script."""

    def test_scaled_r3_attractor_f_output(self):
        """Scaled f should return scale * base_f."""
        from safepbds.utils.panda_utils import make_r3_attractor_f

        goal = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        base_f = make_r3_attractor_f(goal, dtype=DTYPE)

        scale = 10.0

        def scaled_f(x):
            return scale * base_f(x)

        pos = torch.tensor([1.01, 0.0, 0.0], dtype=DTYPE)  # 1cm away
        base_val = base_f(pos)
        scaled_val = scaled_f(pos)

        assert abs(base_val.item() - 0.01) < 1e-6
        assert abs(scaled_val.item() - 0.10) < 1e-6

    def test_scaled_f_autograd_jacobian(self):
        """Scaled f must be differentiable through autograd."""
        from safepbds.utils.panda_utils import make_r3_attractor_f

        goal = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        base_f = make_r3_attractor_f(goal, dtype=DTYPE)
        scale = 10.0

        def scaled_f(x):
            return scale * base_f(x)

        pos = torch.tensor([1.05, 0.02, -0.01], dtype=DTYPE, requires_grad=True)
        val = scaled_f(pos)
        val.backward()
        assert pos.grad is not None
        assert pos.grad.shape == (3,)
        # Gradient should be scale * base_gradient
        pos2 = pos.detach().clone().requires_grad_(True)
        base_val = base_f(pos2)
        base_val.backward()
        np.testing.assert_allclose(
            pos.grad.numpy(), scale * pos2.grad.numpy(), atol=1e-10
        )

    def test_scaled_f_in_attractor_task(self):
        """An AttractorPBDSTask with scaled f should compute scaled grad_Phi."""
        from safepbds.pbds.pbds_task import AttractorPBDSTask
        from safepbds.utils.panda_utils import make_r3_attractor_f

        goal = torch.tensor([0.5, 0.0, 0.0], dtype=DTYPE)
        scale = 10.0
        base_f = make_r3_attractor_f(goal, dtype=DTYPE)

        def scaled_f(x):
            return scale * base_f(x)

        task = AttractorPBDSTask(
            f=scaled_f,
            name="ScaledPosAttractor",
            parent_manifold="test",
            w_scale=10.0,
        )

        pos = torch.tensor([0.51, 0.0, 0.0], dtype=DTYPE)
        x = task.compute_f(pos)
        grad_phi = task.compute_grad_Phi(x)
        # grad_Phi = 2*x, where x = scale * ||pos - goal|| = 10 * 0.01 = 0.1
        assert abs(x.item() - 0.1) < 1e-6
        assert abs(grad_phi.item() - 0.2) < 1e-6

    def test_update_f_replaces_function(self):
        """update_f should replace the task's f and produce different output."""
        from safepbds.pbds.pbds_task import AttractorPBDSTask
        from safepbds.utils.panda_utils import make_r3_attractor_f

        goal = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        base_f = make_r3_attractor_f(goal, dtype=DTYPE)
        scale = 10.0

        def scaled_f(x):
            return scale * base_f(x)

        task = AttractorPBDSTask(
            f=base_f,
            name="Pos",
            parent_manifold="test",
            w_scale=10.0,
        )

        pos = torch.tensor([1.01, 0.0, 0.0], dtype=DTYPE)
        val_before = task.compute_f(pos).item()
        task.update_f(scaled_f)
        task.clear_cache()
        val_after = task.compute_f(pos).item()

        assert abs(val_before - 0.01) < 1e-6
        assert abs(val_after - 0.10) < 1e-6


# ============================================================================
# 2. MuJoCoCollisionCBF safety margin
# ============================================================================


class TestCollisionCBFSafetyMargin:
    """Tests for the safety_margin parameter on MuJoCoCollisionCBF."""

    @pytest.fixture
    def system(self):
        from safepbds.systems.mujoco_panda_pose import MuJoCoPandaPose

        sys = MuJoCoPandaPose(
            dt=0.002,
            dtype=DTYPE,
            safety_body_names=["panda-link4", "panda-link5", "panda-link6"],
        )
        sys.reset(keyframe="home")
        return sys

    def test_safety_margin_reduces_h(self, system):
        """h_per_geom with safety_margin should be smaller than without."""
        from safepbds.utils.panda_utils import MuJoCoCollisionCBF

        # Place obstacle far enough to have positive h
        system.set_obstacle(np.array([0.5, 0.5, 0.5]), 0.05)
        q = system.data.qpos[: system.nq].copy()

        cbf_no_margin = MuJoCoCollisionCBF(
            system,
            poles=np.array([4.0, 8.0]),
            safety_margin=0.0,
        )
        cbf_with_margin = MuJoCoCollisionCBF(
            system,
            poles=np.array([4.0, 8.0]),
            safety_margin=0.02,
        )

        h_no = cbf_no_margin.h_per_geom(q)
        h_with = cbf_with_margin.h_per_geom(q)

        assert np.all(h_with < h_no)
        np.testing.assert_allclose(h_no - h_with, 0.02, atol=1e-10)

    def test_safety_margin_default(self, system):
        """Default safety margin should be 0.01."""
        from safepbds.utils.panda_utils import MuJoCoCollisionCBF

        system.set_obstacle(np.array([1.0, 1.0, 1.0]), 0.05)
        cbf = MuJoCoCollisionCBF(system, poles=np.array([4.0, 8.0]))
        assert cbf.safety_margin == 0.01


# ============================================================================
# 3. EE reference frame (flange_site)
# ============================================================================


class TestFlangeSiteReference:
    """Tests that EE tracking uses flange_site on panda-link7."""

    @pytest.fixture
    def system(self):
        from safepbds.systems.mujoco_panda_pose import MuJoCoPandaPose

        sys = MuJoCoPandaPose(dt=0.002, dtype=DTYPE)
        sys.reset(keyframe="home")
        return sys

    def test_ee_body_is_link7(self, system):
        """ee_body_id should correspond to panda-link7."""
        body_name = mj.mj_id2name(system.model, mj.mjtObj.mjOBJ_BODY, system.ee_body_id)
        assert body_name == "panda-link7"

    def test_ee_site_is_flange(self, system):
        """ee_site_id should correspond to flange_site."""
        site_name = mj.mj_id2name(system.model, mj.mjtObj.mjOBJ_SITE, system.ee_site_id)
        assert site_name == "flange_site"

    def test_flange_position_matches_link7_plus_offset(self, system):
        """flange_site should be at panda-link7 body + (0, 0, 0.107) offset."""
        link7_pos = system.data.xpos[system.ee_body_id].copy()
        link7_rot = system.data.xmat[system.ee_body_id].reshape(3, 3)
        flange_pos = system.data.site_xpos[system.ee_site_id].copy()

        # flange_site pos="0 0 0.107" in link7 local frame
        expected = link7_pos + link7_rot @ np.array([0.0, 0.0, 0.107])
        np.testing.assert_allclose(flange_pos, expected, atol=1e-6)

    def test_ee_orientation_is_link7(self, system):
        """EE orientation should match panda-link7 rotation matrix."""
        from scipy.spatial.transform import Rotation as R

        q = system.get_ee_orientation_quat().numpy()  # wxyz
        R_from_q = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        R_link7 = system.data.xmat[system.ee_body_id].reshape(3, 3)
        np.testing.assert_allclose(R_from_q, R_link7, atol=1e-6)


# ============================================================================
# 4. InternalNodeTask.compute_Xi tensordot strategy
# ============================================================================


class TestComputeXiStrategies:
    """Test that all three Xi computation strategies produce identical results."""

    def _make_test_data(self, n, m):
        """Create test Gamma, Jf, dot_sigma of given dimensions."""
        torch.manual_seed(42)
        Gamma = torch.randn(n, n, n, dtype=DTYPE)
        # Make Gamma symmetric in last two indices (valid Christoffel symbols)
        Gamma = 0.5 * (Gamma + Gamma.transpose(1, 2))
        Jf = torch.randn(n, m, dtype=DTYPE)
        dot_sigma = torch.randn(m, dtype=DTYPE)
        return Gamma, Jf, dot_sigma

    def _xi_reference(self, Gamma, Jf, dot_sigma):
        """Reference (brute-force loop) implementation of Xi."""
        n = Gamma.shape[0]
        m = Jf.shape[1]
        Xi = torch.zeros(n, m, dtype=DTYPE)
        for k in range(n):
            for j in range(m):
                for l in range(n):
                    for h in range(n):
                        for r in range(dot_sigma.shape[0]):
                            Xi[k, j] += (
                                Jf[l, j] * Gamma[k, l, h] * Jf[h, r] * dot_sigma[r]
                            )
        return Xi

    def _xi_einsum(self, Gamma, Jf, dot_sigma):
        """Strategy 2: einsum."""
        temp1 = torch.einsum("klh,hr,r->kl", Gamma, Jf, dot_sigma)
        return torch.einsum("lj,kl->kj", Jf, temp1)

    def _xi_tensordot(self, Gamma, Jf, dot_sigma):
        """Strategy 3: tensordot (the fixed version)."""
        return torch.tensordot(Gamma, Jf @ dot_sigma.flatten(), dims=([2], [0])) @ Jf

    @pytest.mark.parametrize("n,m", [(2, 3), (3, 7), (4, 8), (6, 10)])
    def test_all_strategies_match(self, n, m):
        """All Xi strategies must produce the same result."""
        Gamma, Jf, dot_sigma = self._make_test_data(n, m)
        Xi_ref = self._xi_reference(Gamma, Jf, dot_sigma)
        Xi_einsum = self._xi_einsum(Gamma, Jf, dot_sigma)
        Xi_tensordot = self._xi_tensordot(Gamma, Jf, dot_sigma)

        torch.testing.assert_close(Xi_einsum, Xi_ref, atol=1e-10, rtol=1e-8)
        torch.testing.assert_close(Xi_tensordot, Xi_ref, atol=1e-10, rtol=1e-8)

    def test_large_dimension_tensordot(self):
        """Stress test tensordot at dimensions that trigger strategy 3."""
        n, m = 20, 30
        Gamma, Jf, dot_sigma = self._make_test_data(n, m)
        Xi_ref = self._xi_einsum(Gamma, Jf, dot_sigma)
        Xi_tensordot = self._xi_tensordot(Gamma, Jf, dot_sigma)
        torch.testing.assert_close(Xi_tensordot, Xi_ref, atol=1e-8, rtol=1e-6)


# ============================================================================
# 5. CBF pole values used in create_*_tasks
# ============================================================================


class TestObstacleCBFPoles:
    """Verify obstacle CBF poles are [8.0, 12.0] in task constructors."""

    @pytest.fixture
    def system(self):
        from safepbds.systems.mujoco_panda_pose import MuJoCoPandaPose

        sys = MuJoCoPandaPose(
            dt=0.002,
            dtype=DTYPE,
            safety_body_names=["panda-link4", "panda-link5", "panda-link6"],
        )
        sys.reset(keyframe="home")
        return sys

    def test_pose_tasks_obstacle_poles(self, system):
        """create_pose_tasks should use [8.0, 12.0] obstacle poles."""
        from safepbds.utils.panda_utils import create_pose_tasks

        goal_pos = torch.tensor([0.4, 0.0, 0.5], dtype=DTYPE)
        goal_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        obs_pos = torch.tensor([0.5, 0.5, 0.5], dtype=DTYPE)

        _, cbf_tasks, _ = create_pose_tasks(
            system=system,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            obstacle_pos=obs_pos,
            obstacle_radius=0.05,
        )

        # Find the collision CBF task
        collision_cbf = None
        for task in cbf_tasks:
            if "Collision" in task.name or "Obstacle" in task.name:
                collision_cbf = task
                break

        assert collision_cbf is not None
        cbf_fn = collision_cbf.control_fn
        assert abs(cbf_fn.kappa1 - 8.0) < 1e-10
        assert abs(cbf_fn.kappa2 - 12.0) < 1e-10

    def test_s3_tasks_obstacle_poles(self, system):
        """create_s3_tasks should use [8.0, 12.0] obstacle poles."""
        from safepbds.utils.panda_utils import create_s3_tasks

        goal_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        obs_pos = torch.tensor([0.5, 0.5, 0.5], dtype=DTYPE)

        _, cbf_tasks, _ = create_s3_tasks(
            system=system,
            goal_quat=goal_quat,
            obstacle_pos=obs_pos,
            obstacle_radius=0.05,
        )

        collision_cbf = None
        for task in cbf_tasks:
            if "Collision" in task.name or "Obstacle" in task.name:
                collision_cbf = task
                break

        assert collision_cbf is not None
        cbf_fn = collision_cbf.control_fn
        assert abs(cbf_fn.kappa1 - 8.0) < 1e-10
        assert abs(cbf_fn.kappa2 - 12.0) < 1e-10
