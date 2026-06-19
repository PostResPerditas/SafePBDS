"""
Unit tests for shared Panda arm experiment utilities.

Tests cover:
- Double-integrator dynamics (shape, structure)
- Joint limit ECBF task construction and barrier correctness
- Workspace obstacle ECBF task construction
- S^2 pointing ECBF task construction
- Pointing attractor task
- Damping task
"""

import pytest
import torch

from safepbds.utils.panda_utils import (
    make_double_integrator_dynamics,
    make_joint_limit_ecbf_task,
    make_workspace_obstacle_ecbf_task,
    make_s2_pointing_ecbf_task,
    create_pointing_attractor_task,
    create_damping_task,
)

DTYPE = torch.float64


class TestDoubleIntegratorDynamics:
    """Tests for make_double_integrator_dynamics."""

    @pytest.mark.parametrize("n", [1, 2, 3, 7])
    def test_f_shape(self, n):
        f, g = make_double_integrator_dynamics(n, DTYPE)
        state = torch.zeros(2 * n, dtype=DTYPE)
        result = f(state)
        assert result.shape == (2 * n, 1)

    @pytest.mark.parametrize("n", [1, 2, 3, 7])
    def test_g_shape(self, n):
        f, g = make_double_integrator_dynamics(n, DTYPE)
        state = torch.zeros(2 * n, dtype=DTYPE)
        result = g(state)
        assert result.shape == (2 * n, n)

    def test_f_structure(self):
        """f should pass velocity through and zero acceleration."""
        f, _ = make_double_integrator_dynamics(3, DTYPE)
        state = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=DTYPE)
        result = f(state).flatten()
        # First 3 elements should be velocity (state[3:6])
        torch.testing.assert_close(result[:3], state[3:6])
        # Last 3 should be zero
        torch.testing.assert_close(result[3:], torch.zeros(3, dtype=DTYPE))

    def test_g_structure(self):
        """g should have identity in lower block, zeros in upper."""
        _, g = make_double_integrator_dynamics(2, DTYPE)
        result = g(torch.zeros(4, dtype=DTYPE))
        expected = torch.tensor(
            [
                [0, 0],
                [0, 0],
                [1, 0],
                [0, 1],
            ],
            dtype=DTYPE,
        )
        torch.testing.assert_close(result, expected)


class TestJointLimitECBF:
    """Tests for make_joint_limit_ecbf_task."""

    def test_creates_task(self):
        task = make_joint_limit_ecbf_task(
            k=0,
            q_min=-2.0,
            q_max=2.0,
            parent_manifold="test_sigma",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
        )
        assert task.name == "JointLimit_0"
        assert task.parent_manifold == "test_sigma"

    def test_barrier_positive_inside_limits(self):
        """Barrier h should be positive when joint is inside limits."""
        task = make_joint_limit_ecbf_task(
            k=0,
            q_min=-2.0,
            q_max=2.0,
            parent_manifold="test",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
            margin=0.05,
        )
        # State for CBF: [q_k, v_k]
        state = torch.tensor([0.0, 0.0], dtype=DTYPE)
        h_val = task.control_fn.h(state)
        # h = (0 - (-2+0.05)) * (2-0.05 - 0) = 1.95 * 1.95 > 0
        assert h_val.item() > 0

    def test_barrier_negative_outside_limits(self):
        """Barrier h should be negative when joint is outside limits."""
        task = make_joint_limit_ecbf_task(
            k=0,
            q_min=-2.0,
            q_max=2.0,
            parent_manifold="test",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
            margin=0.05,
        )
        state = torch.tensor([2.5, 0.0], dtype=DTYPE)  # Beyond upper limit
        h_val = task.control_fn.h(state)
        assert h_val.item() < 0

    def test_f_projects_correct_joint(self):
        """Task f should extract the k-th joint coordinate."""
        for k in range(7):
            task = make_joint_limit_ecbf_task(
                k=k,
                q_min=-2.0,
                q_max=2.0,
                parent_manifold="test",
                poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
            )
            sigma = torch.arange(7, dtype=DTYPE)
            result = task.compute_f(sigma)
            assert result.item() == float(k)


class TestWorkspaceObstacleECBF:
    """Tests for make_workspace_obstacle_ecbf_task."""

    def test_creates_task(self):
        task = make_workspace_obstacle_ecbf_task(
            obstacle_pos=torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE),
            obstacle_radius=0.5,
            parent_manifold="test_body",
            name="Obstacle_link4",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
        )
        assert task.name == "Obstacle_link4"

    def test_barrier_positive_outside_obstacle(self):
        task = make_workspace_obstacle_ecbf_task(
            obstacle_pos=torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE),
            obstacle_radius=0.5,
            parent_manifold="test",
            name="test",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
        )
        # Point at origin, obstacle at (1,0,0) with r=0.5 -> distance=1 > 0.5
        state = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        h_val = task.control_fn.h(state)
        assert h_val.item() > 0  # 1.0 - 0.5 = 0.5

    def test_barrier_negative_inside_obstacle(self):
        task = make_workspace_obstacle_ecbf_task(
            obstacle_pos=torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE),
            obstacle_radius=1.0,
            parent_manifold="test",
            name="test",
            poles=torch.tensor([4.0, 4.0], dtype=DTYPE),
        )
        # Point at (0.1,0,0), obstacle at origin with r=1.0 -> distance=0.1 < 1.0
        state = torch.tensor([0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        h_val = task.control_fn.h(state)
        assert h_val.item() < 0  # 0.1 - 1.0 = -0.9


class TestS2PointingECBF:
    """Tests for make_s2_pointing_ecbf_task."""

    def test_creates_task(self):
        def h(state):
            return torch.norm(state[:3]) - 0.5

        task = make_s2_pointing_ecbf_task(
            h,
            parent_manifold="test_s2",
            name="TestCBF",
            kappa=torch.tensor([2.0, 4.0], dtype=DTYPE),
        )
        assert task.name == "TestCBF"
        assert task.parent_manifold == "test_s2"


class TestPointingAttractorTask:
    """Tests for create_pointing_attractor_task."""

    def test_creates_task(self):
        goal = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
        task = create_pointing_attractor_task(goal, "test_manifold", w_scale=5.0)
        assert task.name == "PointingAttractor"
        assert task.w_scale == 5.0

    def test_f_output_shape(self):
        goal = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        task = create_pointing_attractor_task(goal, "test")
        result = task.compute_f(torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE))
        # f returns ||p/||p|| - goal|| which is (3,1) or similar
        assert result.numel() == 3

    def test_f_zero_at_goal(self):
        goal = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
        task = create_pointing_attractor_task(goal, "test")
        result = task.compute_f(torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE))
        assert torch.norm(result).item() < 1e-10


class TestDampingTask:
    """Tests for create_damping_task."""

    def test_creates_task(self):
        task = create_damping_task(
            "test_manifold", "MyDamp", w_scale=3.0, damping_factor=5.0
        )
        assert task.name == "MyDamp"
        assert task.w_scale == 3.0
        assert task.damping_factor == 5.0

    def test_f_is_identity(self):
        task = create_damping_task("test", "Damp")
        sigma = torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE)
        result = task.compute_f(sigma)
        torch.testing.assert_close(result, sigma)
