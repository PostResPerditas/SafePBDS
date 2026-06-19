"""
Unit tests for the MuJoCo Panda Pose system.

Tests cover:
- Quaternion FK correctness (matches rotation matrix)
- Quaternion Jacobian correctness (analytical vs finite-difference)
- World-frame vs body-frame angular velocity convention
- Position FK and Jacobian
- Joint limit extraction
- Manifold info structure and consistency
"""

import pytest
import torch
import numpy as np
import mujoco as mj

from safepbds.systems.mujoco_panda_pose import (
    MuJoCoPandaPose,
    PandaPoseManifoldType,
    joint_limit_manifold_type,
)
from safepbds.utils.math_utils import mat_to_quat, compute_Jw_q, compute_Jw_q_world


DTYPE = torch.float64


@pytest.fixture
def system():
    sys = MuJoCoPandaPose(dt=0.002, dtype=DTYPE)
    sys.reset(keyframe="home")
    return sys


class TestQuaternionFK:
    """Tests for EE orientation quaternion forward kinematics."""

    def test_unit_norm(self, system):
        q = system.get_ee_orientation_quat()
        assert abs(torch.norm(q).item() - 1.0) < 1e-12

    def test_matches_rotation_matrix(self, system):
        """Quaternion should represent the same rotation as the MuJoCo rotation matrix."""
        q = system.get_ee_orientation_quat().numpy()
        R_ee = system.data.xmat[system.ee_body_id].reshape(3, 3)

        # Convert quaternion back to rotation matrix
        from scipy.spatial.transform import Rotation as R

        # scipy uses xyzw
        rot = R.from_quat([q[1], q[2], q[3], q[0]])
        R_from_q = rot.as_matrix()

        np.testing.assert_allclose(R_from_q, R_ee, atol=1e-6)

    def test_varies_with_joints(self, system):
        """Changing joint angles should change the quaternion."""
        q1 = system.get_ee_orientation_quat()
        system.data.qpos[0] += 0.5
        mj.mj_forward(system.model, system.data)
        q2 = system.get_ee_orientation_quat()
        assert torch.norm(q1 - q2).item() > 1e-3

    @pytest.mark.parametrize("keyframe", ["home", "pointing_up", "pointing_forward"])
    def test_all_keyframes(self, keyframe):
        system = MuJoCoPandaPose(dt=0.002, dtype=DTYPE)
        system.reset(keyframe=keyframe)
        q = system.get_ee_orientation_quat()
        assert abs(torch.norm(q).item() - 1.0) < 1e-12


class TestQuaternionJacobian:
    """Tests for the quaternion orientation Jacobian."""

    def test_shape(self, system):
        J = system.get_ee_orientation_jacobian()
        assert J.shape == (4, 7)

    def test_matches_finite_difference(self, system):
        """Analytical Jacobian must match central finite differences."""
        J_analytic = system.get_ee_orientation_jacobian()
        J_fd = self._finite_diff_quat_jacobian(system)
        np.testing.assert_allclose(J_analytic, J_fd, atol=1e-5)

    @pytest.mark.parametrize("keyframe", ["home", "pointing_up", "pointing_forward"])
    def test_matches_fd_all_keyframes(self, keyframe):
        system = MuJoCoPandaPose(dt=0.002, dtype=DTYPE)
        system.reset(keyframe=keyframe)
        J_analytic = system.get_ee_orientation_jacobian()
        J_fd = self._finite_diff_quat_jacobian(system)
        np.testing.assert_allclose(J_analytic, J_fd, atol=1e-5)

    def test_matches_fd_random_configs(self):
        """Test at several random (but valid) joint configurations."""
        system = MuJoCoPandaPose(dt=0.002, dtype=DTYPE)
        q_min, q_max = system.get_joint_limits()
        rng = np.random.RandomState(42)
        for _ in range(5):
            qpos = q_min + (q_max - q_min) * rng.rand(7)
            system.reset(qpos=qpos)
            J_analytic = system.get_ee_orientation_jacobian()
            J_fd = self._finite_diff_quat_jacobian(system)
            np.testing.assert_allclose(
                J_analytic, J_fd, atol=1e-5, err_msg=f"Mismatch at qpos={qpos}"
            )

    def test_world_vs_body_frame_convention(self, system):
        """
        Verify that _compute_Jw_q_world (world-frame omega) differs from
        compute_Jw_q (body-frame omega) and that only the world-frame
        version matches finite differences when composed with jacr.
        """
        q = system.get_ee_orientation_quat().numpy()

        jacp = np.zeros((3, system.model.nv))
        jacr = np.zeros((3, system.model.nv))
        mj.mj_jacSite(system.model, system.data, jacp, jacr, system.ee_site_id)
        jacr7 = jacr[:, :7]

        J_world = compute_Jw_q_world(q) @ jacr7
        J_body = compute_Jw_q(q) @ jacr7

        J_fd = self._finite_diff_quat_jacobian(system)

        err_world = np.max(np.abs(J_world - J_fd))
        err_body = np.max(np.abs(J_body - J_fd))

        assert err_world < 1e-5, f"World-frame Jacobian error too large: {err_world}"
        assert err_body > 0.1, (
            f"Body-frame Jacobian unexpectedly matches FD (err={err_body}). "
            "If this passes, the world/body distinction may not matter at this config."
        )

    def test_Jw_q_world_formula(self):
        """Verify world-frame J_w2q implements qdot = 0.5 * [0, omega] * q."""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        q = q / np.linalg.norm(q)
        omega = np.array([0.1, 0.2, 0.3])

        # Via matrix
        J = compute_Jw_q_world(q)
        qdot_matrix = J @ omega

        # Via explicit quaternion left-multiplication: [0, omega] * q
        p = np.array([0.0, omega[0], omega[1], omega[2]])
        # Hamilton product p * q
        w1, x1, y1, z1 = p
        w2, x2, y2, z2 = q
        pq = np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
        qdot_explicit = 0.5 * pq

        np.testing.assert_allclose(qdot_matrix, qdot_explicit, atol=1e-12)

    @staticmethod
    def _finite_diff_quat_jacobian(system, eps=1e-6):
        """Compute quaternion Jacobian via central finite differences."""
        q_base = system.get_ee_orientation_quat().numpy()
        sigma_base = system.data.qpos[: system.nq].copy()
        J = np.zeros((4, system.nq))

        for k in range(system.nq):
            system.data.qpos[: system.nq] = sigma_base
            system.data.qpos[k] += eps
            mj.mj_forward(system.model, system.data)
            R_p = system.data.xmat[system.ee_body_id].reshape(3, 3)
            q_p = mat_to_quat(R_p, order="wxyz")
            q_p = q_p / np.linalg.norm(q_p)

            system.data.qpos[: system.nq] = sigma_base
            system.data.qpos[k] -= eps
            mj.mj_forward(system.model, system.data)
            R_m = system.data.xmat[system.ee_body_id].reshape(3, 3)
            q_m = mat_to_quat(R_m, order="wxyz")
            q_m = q_m / np.linalg.norm(q_m)

            if np.dot(q_p, q_base) < 0:
                q_p = -q_p
            if np.dot(q_m, q_base) < 0:
                q_m = -q_m

            J[:, k] = (q_p - q_m) / (2 * eps)

        system.data.qpos[: system.nq] = sigma_base
        mj.mj_forward(system.model, system.data)
        return J


class TestPositionFK:
    """Tests for EE position forward kinematics and Jacobian."""

    def test_position_shape(self, system):
        p = system.get_ee_position()
        assert p.shape == (3,)

    def test_position_jacobian_shape(self, system):
        J = system.get_ee_position_jacobian()
        assert J.shape == (3, 7)

    def test_position_jacobian_fd(self, system):
        """Position Jacobian should match finite differences.

        Uses site position (same as get_ee_position_jacobian which calls
        mj_jacSite) rather than body COM position.
        """
        J_analytic = system.get_ee_position_jacobian()
        sigma_base = system.data.qpos[:7].copy()
        eps = 1e-6
        J_fd = np.zeros((3, 7))

        for k in range(7):
            system.data.qpos[:7] = sigma_base
            system.data.qpos[k] += eps
            mj.mj_forward(system.model, system.data)
            p_plus = system.data.site_xpos[system.ee_site_id].copy()

            system.data.qpos[:7] = sigma_base
            system.data.qpos[k] -= eps
            mj.mj_forward(system.model, system.data)
            p_minus = system.data.site_xpos[system.ee_site_id].copy()

            J_fd[:, k] = (p_plus - p_minus) / (2 * eps)

        system.data.qpos[:7] = sigma_base
        mj.mj_forward(system.model, system.data)

        np.testing.assert_allclose(J_analytic, J_fd, atol=1e-4)


class TestJointLimits:
    """Tests for joint limit extraction."""

    def test_limits_shape(self, system):
        q_min, q_max = system.get_joint_limits()
        assert q_min.shape == (7,)
        assert q_max.shape == (7,)

    def test_lower_less_than_upper(self, system):
        q_min, q_max = system.get_joint_limits()
        assert np.all(q_min < q_max)

    def test_home_within_limits(self, system):
        q_min, q_max = system.get_joint_limits()
        sigma = system.get_sigma().numpy()
        assert np.all(sigma >= q_min) and np.all(sigma <= q_max)


class TestManifoldInfo:
    """Tests for the PBDS manifold info structure."""

    def test_has_all_required_manifolds(self, system):
        info = system.get_internal_manifold_info()
        assert PandaPoseManifoldType.SIGMA_SPACE in info
        assert PandaPoseManifoldType.S3_ORIENTATION_SPACE in info
        assert PandaPoseManifoldType.R3_EE_POSITION_SPACE in info
        assert PandaPoseManifoldType.R7_JOINT_SPACE in info
        for k in range(7):
            assert joint_limit_manifold_type(k) in info

    def test_sigma_is_root(self, system):
        info = system.get_internal_manifold_info()
        assert info[PandaPoseManifoldType.SIGMA_SPACE]["parent_manifold"] is None

    def test_all_children_have_sigma_parent(self, system):
        info = system.get_internal_manifold_info()
        for key, val in info.items():
            if key != PandaPoseManifoldType.SIGMA_SPACE:
                assert val["parent_manifold"] == PandaPoseManifoldType.SIGMA_SPACE

    def test_orientation_f_matches_direct(self, system):
        sigma_np = system.get_sigma().numpy()
        info = system.get_internal_manifold_info()
        q_direct = system.get_ee_orientation_quat().numpy()
        q_via_info = info[PandaPoseManifoldType.S3_ORIENTATION_SPACE]["f"](
            sigma_np
        ).flatten()
        np.testing.assert_allclose(q_direct, q_via_info, atol=1e-10)

    def test_orientation_Jf_matches_direct(self, system):
        sigma_np = system.get_sigma().numpy()
        info = system.get_internal_manifold_info()
        J_direct = system.get_ee_orientation_jacobian()
        J_via_info = info[PandaPoseManifoldType.S3_ORIENTATION_SPACE]["Jf"](sigma_np)
        np.testing.assert_allclose(J_direct, J_via_info, atol=1e-10)

    def test_position_f_matches_direct(self, system):
        sigma_np = system.get_sigma().numpy()
        info = system.get_internal_manifold_info()
        p_direct = system.get_ee_position().numpy()
        p_via_info = info[PandaPoseManifoldType.R3_EE_POSITION_SPACE]["f"](
            sigma_np
        ).flatten()
        np.testing.assert_allclose(p_direct, p_via_info, atol=1e-10)

    def test_joint_limit_projection(self, system):
        sigma_np = system.get_sigma().numpy()
        info = system.get_internal_manifold_info()
        for k in range(7):
            key = joint_limit_manifold_type(k)
            val = info[key]["f"](sigma_np).flatten()
            assert abs(val[0] - sigma_np[k]) < 1e-12
            J = info[key]["Jf"](sigma_np)
            assert J.shape == (1, 7)
            expected_J = np.zeros((1, 7))
            expected_J[0, k] = 1.0
            np.testing.assert_allclose(J, expected_J, atol=1e-12)

    def test_f_does_not_mutate_state(self, system):
        """Calling f through manifold info should not change the system state."""
        sigma_before = system.get_sigma().numpy().copy()
        vel_before = system.get_sigma_dot().numpy().copy()
        info = system.get_internal_manifold_info()

        # Call all f and Jf functions
        sigma_np = sigma_before.copy()
        for key in info:
            info[key]["f"](sigma_np)
            info[key]["Jf"](sigma_np)

        sigma_after = system.get_sigma().numpy()
        vel_after = system.get_sigma_dot().numpy()
        np.testing.assert_allclose(sigma_before, sigma_after, atol=1e-12)
        np.testing.assert_allclose(vel_before, vel_after, atol=1e-12)
