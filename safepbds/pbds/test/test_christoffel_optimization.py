"""
Tests for the Christoffel symbol optimization in PBDSTask.

Verifies that:
- Tasks with identity metric (_has_identity_metric=True) return zero Christoffel
  symbols without invoking autograd
- The vectorized _construct_Gamma matches the loop-based reference implementation
- AttractorPBDSTask and DampingPBDSTask have _has_identity_metric set
"""

import pytest
import torch
import time

from safepbds.pbds.pbds_task import (
    PBDSTask,
    AttractorPBDSTask,
    DampingPBDSTask,
)


DTYPE = torch.float64


class TestIdentityMetricFastPath:
    """Tests for the _has_identity_metric fast path."""

    def test_attractor_has_flag(self):
        task = AttractorPBDSTask(
            f=lambda x: x.flatten(),
            name="test",
            parent_manifold="test",
            w_scale=1.0,
        )
        assert task._has_identity_metric is True

    def test_damping_has_flag(self):
        task = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="test",
            parent_manifold="test",
            w_scale=1.0,
            damping_factor=4.0,
        )
        assert task._has_identity_metric is True

    def test_attractor_christoffel_is_zero(self):
        task = AttractorPBDSTask(
            f=lambda x: x.flatten(),
            name="test",
            parent_manifold="test",
            w_scale=1.0,
        )
        x = torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE)
        Gamma = task.compute_christoffel_symbol(x)
        assert Gamma.shape == (3, 3, 3)
        torch.testing.assert_close(Gamma, torch.zeros(3, 3, 3, dtype=DTYPE))

    def test_damping_christoffel_is_zero(self):
        task = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="test",
            parent_manifold="test",
            w_scale=1.0,
            damping_factor=4.0,
        )
        x = torch.tensor([0.5, -0.3], dtype=DTYPE)
        Gamma = task.compute_christoffel_symbol(x)
        assert Gamma.shape == (2, 2, 2)
        torch.testing.assert_close(Gamma, torch.zeros(2, 2, 2, dtype=DTYPE))

    def test_identity_metric_sets_n(self):
        """compute_christoffel_symbol should set self.n even on the fast path."""
        task = AttractorPBDSTask(
            f=lambda x: x.flatten(),
            name="test",
            parent_manifold="test",
            w_scale=1.0,
        )
        assert task.n is None
        task.compute_christoffel_symbol(torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE))
        assert task.n == 3

    def test_fast_path_is_faster(self):
        """The identity metric path should be significantly faster than autograd."""
        task_fast = AttractorPBDSTask(
            f=lambda x: x.flatten(),
            name="fast",
            parent_manifold="test",
            w_scale=1.0,
        )

        # Custom task with non-identity metric to force autograd path
        class NonIdentityTask(PBDSTask):
            def __init__(self):
                super().__init__(
                    f=lambda x: x.flatten(),
                    name="slow",
                    parent_manifold="test",
                    w_scale=1.0,
                )

            def compute_g(self, x):
                # Non-trivial conformal metric
                r2 = torch.dot(x.flatten(), x.flatten())
                lam = 2.0 / (1.0 + r2)
                return (lam**2) * torch.eye(x.shape[0], dtype=x.dtype)

            def compute_g_inv(self, x):
                r2 = torch.dot(x.flatten(), x.flatten())
                lam = 2.0 / (1.0 + r2)
                return (1.0 / lam**2) * torch.eye(x.shape[0], dtype=x.dtype)

            def compute_F_D(self, x, dot_x):
                return torch.zeros_like(x).view(-1, 1)

            def compute_w(self, x, dot_x):
                return torch.eye(x.shape[0], dtype=x.dtype)

            def compute_grad_Phi(self, x):
                return torch.zeros_like(x).view(-1, 1)

        task_slow = NonIdentityTask()

        x = torch.tensor([0.5, -0.3, 0.2], dtype=DTYPE)

        # Warm up
        task_fast.compute_christoffel_symbol(x)
        task_slow.compute_christoffel_symbol(x)
        task_slow.christoffel_symbol_value_cache.clear()

        # Time fast path
        t0 = time.perf_counter()
        for _ in range(100):
            task_fast.compute_christoffel_symbol(x)
        t_fast = time.perf_counter() - t0

        # Time slow path (clear cache each time to force recomputation)
        t0 = time.perf_counter()
        for _ in range(100):
            task_slow.christoffel_symbol_value_cache.clear()
            task_slow.compute_christoffel_symbol(x)
        t_slow = time.perf_counter() - t0

        # Fast path should be at least 10x faster
        assert t_fast < t_slow / 10, (
            f"Fast path ({t_fast:.4f}s) not 10x faster than slow path ({t_slow:.4f}s)"
        )


class TestVectorizedConstructGamma:
    """Tests for the vectorized _construct_Gamma implementation."""

    @staticmethod
    def _reference_construct_gamma(Jg, g_inv):
        """Reference loop-based implementation for correctness verification."""
        n = Jg.shape[0]
        Gamma = torch.zeros((n, n, n), dtype=Jg.dtype)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    for l in range(n):
                        Gamma[k, i, j] += (
                            0.5
                            * g_inv[k, l]
                            * (Jg[l, i, j] + Jg[l, j, i] - Jg[i, j, l])
                        )
        return Gamma

    @pytest.mark.parametrize("n", [2, 3, 4, 7])
    def test_matches_reference(self, n):
        """Vectorized result must match the loop-based reference."""
        torch.manual_seed(42)
        # Random symmetric-ish Jg (doesn't need to be physically meaningful)
        Jg = torch.randn(n, n, n, dtype=DTYPE)
        g_inv = torch.eye(n, dtype=DTYPE) + 0.1 * torch.randn(n, n, dtype=DTYPE)
        # Make g_inv symmetric
        g_inv = 0.5 * (g_inv + g_inv.T)

        Gamma_ref = self._reference_construct_gamma(Jg, g_inv)
        Gamma_vec = PBDSTask._construct_Gamma(Jg, g_inv)

        torch.testing.assert_close(Gamma_vec, Gamma_ref, atol=1e-10, rtol=1e-10)

    def test_zero_Jg_gives_zero_Gamma(self):
        """Zero Jacobian of metric should give zero Christoffel symbols."""
        n = 3
        Jg = torch.zeros(n, n, n, dtype=DTYPE)
        g_inv = torch.eye(n, dtype=DTYPE)
        Gamma = PBDSTask._construct_Gamma(Jg, g_inv)
        torch.testing.assert_close(Gamma, torch.zeros(n, n, n, dtype=DTYPE))

    def test_symmetry_in_lower_indices(self):
        """Gamma^k_{ij} should equal Gamma^k_{ji} (torsion-free connection)."""
        n = 3
        torch.manual_seed(123)
        Jg = torch.randn(n, n, n, dtype=DTYPE)
        # Make Jg symmetric in first two indices (metric is symmetric)
        Jg = 0.5 * (Jg + Jg.permute(1, 0, 2))
        g_inv = torch.eye(n, dtype=DTYPE)

        Gamma = PBDSTask._construct_Gamma(Jg, g_inv)
        for k in range(n):
            torch.testing.assert_close(Gamma[k], Gamma[k].T, atol=1e-10, rtol=0)

    def test_s2_conformal_metric(self):
        """Verify against known S^2 Christoffel symbols for conformal metric."""
        from safepbds.systems.sphere_double_integrator import (
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        )

        y = torch.tensor([0.4, -0.7], dtype=DTYPE)

        # Compute via autograd Jacobian of metric + _construct_Gamma
        g_inv_val = torch.linalg.inv(s2_metric_tensor_torch(y))
        Jg = torch.autograd.functional.jacobian(
            s2_metric_tensor_torch, y, vectorize=True
        ).view(2, 2, 2)
        Gamma_vectorized = PBDSTask._construct_Gamma(Jg, g_inv_val)

        # Known answer from sphere_double_integrator
        Gamma_known = s2_christoffel_torch(y)

        torch.testing.assert_close(Gamma_vectorized, Gamma_known, atol=1e-8, rtol=1e-8)
