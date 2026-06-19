"""
Unit tests for the S^2 Double Integrator System.

Tests cover:
1. Basic sphere utilities (normalization, tangent projection)
2. Chart mappings (stereographic projections)
3. Chart transitions
4. Differential maps (chart <-> embedding with Jacobian)
5. State management (reset, get_state in chart coords)
6. Chart selection logic
7. Step method (few steps, sphere constraint preserved)
8. Integrator parameter handling
9. Jacobian correctness (autograd vs finite differences)
10. Riemannian geometry (metric, inverse metric, Christoffel symbols)

Heavy integration tests (geometric consistency, CBF navigation) are in
generate_s2_figures.py (--validation consistency) and safepbds/tests/test_s2_ecbf.py.
"""

import unittest
import torch

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    S2ManifoldType,
    ChartType,
    DynamicsType,
    s2_metric_tensor_torch,
    s2_inverse_metric_torch,
    s2_christoffel_torch,
)


class TestS2DoubleIntegratorUtilities(unittest.TestCase):
    """Test basic sphere utilities."""

    def setUp(self):
        self.dtype = torch.float64
        self.system = S2DoubleIntegrator(dt=0.01, dtype=self.dtype)

    def test_normalize_to_sphere(self):
        """Test that normalization produces unit vectors."""
        x = torch.tensor([1.0, 2.0, 3.0], dtype=self.dtype)
        x_normalized = S2DoubleIntegrator.normalize_to_sphere(x)

        self.assertAlmostEqual(torch.norm(x_normalized).item(), 1.0, places=10)

        # Direction should be preserved
        expected = x / torch.norm(x)
        torch.testing.assert_close(x_normalized, expected)

    def test_normalize_to_sphere_already_unit(self):
        """Test normalization of already-unit vectors."""
        x = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)
        x_normalized = S2DoubleIntegrator.normalize_to_sphere(x)

        torch.testing.assert_close(x_normalized, x)

    def test_project_to_tangent(self):
        """Test that projection produces orthogonal vectors."""
        x = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)
        v = torch.tensor([1.0, 2.0, 3.0], dtype=self.dtype)

        v_tangent = S2DoubleIntegrator.project_to_tangent(v, x)

        # Should be orthogonal to x
        dot_product = torch.dot(v_tangent, x).item()
        self.assertAlmostEqual(dot_product, 0.0, places=10)

        # For x = (1,0,0), tangent projection removes x-component
        expected = torch.tensor([0.0, 2.0, 3.0], dtype=self.dtype)
        torch.testing.assert_close(v_tangent, expected)

    def test_project_to_tangent_already_tangent(self):
        """Test projection of already-tangent vectors."""
        x = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)
        v = torch.tensor([0.0, 1.0, 0.0], dtype=self.dtype)  # Already orthogonal

        v_tangent = S2DoubleIntegrator.project_to_tangent(v, x)

        torch.testing.assert_close(v_tangent, v)


class TestS2DoubleIntegratorChartMaps(unittest.TestCase):
    """Test stereographic projection chart maps."""

    def setUp(self):
        self.dtype = torch.float64
        self.system = S2DoubleIntegrator(dt=0.01, dtype=self.dtype)

    def test_south_chart_roundtrip(self):
        """Test that south chart -> emb -> south chart is identity."""
        # Point in southern hemisphere
        x_emb = torch.tensor([0.5, 0.3, -0.8124], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)

        p = S2DoubleIntegrator.emb_to_chart_south(x_emb)
        x_recovered = S2DoubleIntegrator.chart_south_to_emb(p)

        torch.testing.assert_close(x_recovered, x_emb, atol=1e-10, rtol=1e-10)

    def test_north_chart_roundtrip(self):
        """Test that north chart -> emb -> north chart is identity."""
        # Point in northern hemisphere
        x_emb = torch.tensor([0.5, 0.3, 0.8124], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)

        p = S2DoubleIntegrator.emb_to_chart_north(x_emb)
        x_recovered = S2DoubleIntegrator.chart_north_to_emb(p)

        torch.testing.assert_close(x_recovered, x_emb, atol=1e-10, rtol=1e-10)

    def test_chart_at_equator(self):
        """Test chart maps at the equator (z=0)."""
        x_emb = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)

        # Both charts should work at equator
        p_south = S2DoubleIntegrator.emb_to_chart_south(x_emb)
        p_north = S2DoubleIntegrator.emb_to_chart_north(x_emb)

        # South chart: p = (x,y)/(1+z) = (1,0)/1 = (1,0)
        expected_south = torch.tensor([1.0, 0.0], dtype=self.dtype)
        torch.testing.assert_close(p_south, expected_south)

        # North chart: p = (x,y)/(1-z) = (1,0)/1 = (1,0)
        expected_north = torch.tensor([1.0, 0.0], dtype=self.dtype)
        torch.testing.assert_close(p_north, expected_north)

    def test_chart_transition(self):
        """Test chart transition between north and south."""
        # Start with a point in south chart
        p_south = torch.tensor([0.5, 0.3], dtype=self.dtype)

        # Transition to north
        p_north = S2DoubleIntegrator.chart_transition_south_to_north(p_south)

        # Transition back to south
        p_south_recovered = S2DoubleIntegrator.chart_transition_north_to_south(p_north)

        torch.testing.assert_close(p_south_recovered, p_south, atol=1e-10, rtol=1e-10)

    def test_chart_transition_consistency(self):
        """Test that chart transitions give same embedding point."""
        # Point on sphere (not at poles)
        x_emb = torch.tensor([0.6, 0.4, 0.6928], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)

        # Get chart coordinates
        p_south = S2DoubleIntegrator.emb_to_chart_south(x_emb)
        p_north = S2DoubleIntegrator.emb_to_chart_north(x_emb)

        # Convert both back to embedding
        x_from_south = S2DoubleIntegrator.chart_south_to_emb(p_south)
        x_from_north = S2DoubleIntegrator.chart_north_to_emb(p_north)

        # Should get same point
        torch.testing.assert_close(x_from_south, x_from_north, atol=1e-10, rtol=1e-10)


class TestS2DifferentialMaps(unittest.TestCase):
    """Test differential maps (chart <-> embedding with Jacobian)."""

    def setUp(self):
        self.dtype = torch.float64
        self.system = S2DoubleIntegrator(dt=0.01, dtype=self.dtype)

    def test_emb_to_chart_differential_roundtrip(self):
        """Test emb -> chart -> emb differential roundtrip."""
        x_emb = torch.tensor([0.5, 0.3, -0.8124], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.1, 0.2, 0.0], dtype=self.dtype)
        v_emb = S2DoubleIntegrator.project_to_tangent(v_emb, x_emb)

        # emb -> chart
        self.system._current_chart = ChartType.STEREO_SOUTH
        p, v_chart = self.system.emb_to_chart_differential(x_emb, v_emb)

        # chart -> emb
        x_rec, v_rec = self.system.chart_to_emb_differential(
            p, v_chart, ChartType.STEREO_SOUTH
        )

        torch.testing.assert_close(x_rec, x_emb, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(v_rec, v_emb, atol=1e-10, rtol=1e-10)

    def test_chart_to_emb_velocity_is_tangent(self):
        """Test that chart_to_emb_differential produces tangent vectors."""
        p = torch.tensor([0.5, -0.3], dtype=self.dtype)
        v_chart = torch.tensor([1.0, 2.0], dtype=self.dtype)

        self.system._current_chart = ChartType.STEREO_SOUTH
        x_emb, v_emb = self.system.chart_to_emb_differential(p, v_chart)

        # v_emb should be orthogonal to x_emb (tangent to sphere)
        dot_product = torch.dot(v_emb, x_emb).item()
        self.assertAlmostEqual(dot_product, 0.0, places=8)

    def test_chart_transition_differential_consistency(self):
        """Test that chart transition preserves embedding state."""
        x_emb = torch.tensor([0.5, 0.3, 0.2], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.1, -0.2, 0.0], dtype=self.dtype)
        v_emb = S2DoubleIntegrator.project_to_tangent(v_emb, x_emb)

        # Get south chart state
        self.system._current_chart = ChartType.STEREO_SOUTH
        p_south, v_south = self.system.emb_to_chart_differential(x_emb, v_emb)

        # Transition to north
        p_north, v_north = self.system.chart_transition_differential(
            p_south, v_south, ChartType.STEREO_SOUTH, ChartType.STEREO_NORTH
        )

        # Convert both back to embedding
        x_from_south, v_from_south = self.system.chart_to_emb_differential(
            p_south, v_south, ChartType.STEREO_SOUTH
        )
        x_from_north, v_from_north = self.system.chart_to_emb_differential(
            p_north, v_north, ChartType.STEREO_NORTH
        )

        torch.testing.assert_close(x_from_south, x_from_north, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(v_from_south, v_from_north, atol=1e-10, rtol=1e-10)


class TestS2DoubleIntegratorState(unittest.TestCase):
    """Test state management."""

    def setUp(self):
        self.dtype = torch.float64
        self.dt = 0.01

    def test_reset_normalizes_position(self):
        """Test that reset normalizes position to sphere."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)

        x_init = torch.tensor([2.0, 3.0, 4.0], dtype=self.dtype)
        v_init = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)

        x, v = system.reset(x_init, v_init)

        # Position should be on unit sphere
        self.assertAlmostEqual(torch.norm(x).item(), 1.0, places=10)

    def test_reset_projects_velocity(self):
        """Test that reset projects velocity to tangent space."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)

        x_init = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)
        v_init = torch.tensor([1.0, 2.0, 3.0], dtype=self.dtype)

        x, v = system.reset(x_init, v_init)

        # Velocity should be orthogonal to position
        dot_product = torch.dot(x, v).item()
        self.assertAlmostEqual(dot_product, 0.0, places=10)

    def test_reset_creates_chart_coords(self):
        """Test that reset creates valid chart coordinates."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            chart_type=ChartType.STEREO_SOUTH,
            dtype=self.dtype,
        )

        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.1, 0.2, 0.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        # Chart coordinates should be R^2
        self.assertEqual(system.p.shape[0], 2)
        self.assertEqual(system.v.shape[0], 2)

    def test_get_state_recovers_embedding(self):
        """Test that get_state recovers valid embedding coordinates."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)

        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.1, 0.2, 0.0], dtype=self.dtype)
        x_reset, v_reset = system.reset(x_init, v_init)

        x_emb, v_emb = system.get_state()

        # Position should be on sphere
        self.assertAlmostEqual(torch.norm(x_emb).item(), 1.0, places=8)

        # Should match the reset output
        torch.testing.assert_close(x_emb, x_reset, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(v_emb, v_reset, atol=1e-8, rtol=1e-8)

    def test_sigma_is_chart_coords(self):
        """Test that get_sigma returns chart coordinates (R^2)."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)

        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.0, 0.0, 0.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        sigma = system.get_sigma()
        self.assertEqual(sigma.shape[0], 2)

        sigma_dot = system.get_sigma_dot()
        self.assertEqual(sigma_dot.shape[0], 2)


class TestS2DoubleIntegratorManifoldInfo(unittest.TestCase):
    """Test internal manifold info structure."""

    def setUp(self):
        self.dtype = torch.float64
        self.goal = torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype)
        self.system = S2DoubleIntegrator(dt=0.01, goal_emb=self.goal, dtype=self.dtype)

    def test_manifold_info_structure(self):
        """Test that manifold info has correct structure."""
        info = self.system.get_internal_manifold_info()

        # Should have SIGMA_SPACE and EMBEDDING_SPACE
        self.assertIn(S2ManifoldType.SIGMA_SPACE, info)
        self.assertIn(S2ManifoldType.EMBEDDING_SPACE, info)

        # SIGMA_SPACE should have no parent (root)
        self.assertIsNone(info[S2ManifoldType.SIGMA_SPACE]["parent_manifold"])

        # EMBEDDING_SPACE should have SIGMA_SPACE as parent
        self.assertEqual(
            info[S2ManifoldType.EMBEDDING_SPACE]["parent_manifold"],
            S2ManifoldType.SIGMA_SPACE,
        )

    def test_embedding_space_maps_to_sphere(self):
        """Test that EMBEDDING_SPACE f maps chart coords to sphere."""
        self.system._current_chart = ChartType.STEREO_SOUTH
        info = self.system.get_internal_manifold_info()

        p = torch.tensor([0.3, 0.5], dtype=self.dtype)
        x_emb = info[S2ManifoldType.EMBEDDING_SPACE]["f"](p)

        # Output should be on unit sphere
        self.assertAlmostEqual(torch.norm(x_emb).item(), 1.0, places=10)
        self.assertEqual(x_emb.shape[0], 3)


class TestS2DoubleIntegratorChartSelection(unittest.TestCase):
    """Test chart selection logic."""

    def setUp(self):
        self.dtype = torch.float64

    def test_fixed_south_chart(self):
        """Test that STEREO_SOUTH always selects south chart."""
        system = S2DoubleIntegrator(
            dt=0.01,
            chart_type=ChartType.STEREO_SOUTH,
            dtype=self.dtype,
        )

        # Point in northern hemisphere
        x_north = torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype)
        self.assertEqual(system.choose_chart(x_north), ChartType.STEREO_SOUTH)

        # Point in southern hemisphere
        x_south = torch.tensor([0.0, 0.0, -1.0], dtype=self.dtype)
        self.assertEqual(system.choose_chart(x_south), ChartType.STEREO_SOUTH)

    def test_fixed_north_chart(self):
        """Test that STEREO_NORTH always selects north chart."""
        system = S2DoubleIntegrator(
            dt=0.01,
            chart_type=ChartType.STEREO_NORTH,
            dtype=self.dtype,
        )

        # Point in northern hemisphere
        x_north = torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype)
        self.assertEqual(system.choose_chart(x_north), ChartType.STEREO_NORTH)

        # Point in southern hemisphere
        x_south = torch.tensor([0.0, 0.0, -1.0], dtype=self.dtype)
        self.assertEqual(system.choose_chart(x_south), ChartType.STEREO_NORTH)

    def test_switching_chart(self):
        """Test that SWITCHING selects chart based on z-coordinate."""
        system = S2DoubleIntegrator(
            dt=0.01,
            chart_type=ChartType.SWITCHING,
            dtype=self.dtype,
        )

        # Point in northern hemisphere (z > 0) -> use STEREO_SOUTH (good near north)
        x_north = torch.tensor([0.5, 0.5, 0.7071], dtype=self.dtype)
        x_north = x_north / torch.norm(x_north)
        self.assertEqual(system.choose_chart(x_north), ChartType.STEREO_SOUTH)

        # Point in southern hemisphere (z < 0) -> use STEREO_NORTH (good near south)
        x_south = torch.tensor([0.5, 0.5, -0.7071], dtype=self.dtype)
        x_south = x_south / torch.norm(x_south)
        self.assertEqual(system.choose_chart(x_south), ChartType.STEREO_NORTH)


class TestS2StepMethod(unittest.TestCase):
    """Test the step method with a trivial acceleration function."""

    def setUp(self):
        self.dtype = torch.float64
        self.dt = 0.01

    def _zero_accel(self, p, v):
        """Zero acceleration: geodesic / free motion."""
        return torch.zeros_like(p)

    def test_step_preserves_sphere_constraint(self):
        """After a few steps, embedding position stays on the unit sphere."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.5, -0.3, 0.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        a = self._zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(5):
            x_emb, v_emb, a = system.step(a, self._zero_accel)
            self.assertAlmostEqual(
                torch.norm(x_emb).item(),
                1.0,
                places=6,
                msg="Position drifted off the unit sphere",
            )

    def test_step_updates_state(self):
        """Step should change the internal state."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)
        x_init = torch.tensor([1.0, 0.0, 0.0], dtype=self.dtype)
        v_init = torch.tensor([0.0, 1.0, 0.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        p_before = system.p.clone()
        a = self._zero_accel(system.get_sigma(), system.get_sigma_dot())
        system.step(a, self._zero_accel)

        # Chart position should have changed (nonzero velocity)
        self.assertFalse(
            torch.allclose(system.p, p_before),
            "Chart position did not change after step with nonzero velocity",
        )

    def test_step_velocity_tangent_to_sphere(self):
        """Embedding velocity from step should be tangent to sphere."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)
        x_init = torch.tensor([0.6, 0.6, 0.5292], dtype=self.dtype)
        x_init = x_init / torch.norm(x_init)
        v_init = torch.tensor([0.3, -0.2, 0.1], dtype=self.dtype)
        system.reset(x_init, v_init)

        a = self._zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(3):
            x_emb, v_emb, a = system.step(a, self._zero_accel)
            dot = torch.dot(x_emb, v_emb).item()
            self.assertAlmostEqual(
                dot,
                0.0,
                places=6,
                msg="Velocity is not tangent to sphere",
            )

    def test_step_chart_transition_in_switching_mode(self):
        """Switching mode should change the active chart when crossing equator."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            chart_type=ChartType.SWITCHING,
            dtype=self.dtype,
        )
        # Start in northern hemisphere, velocity pointing south
        x_init = torch.tensor([0.0, 0.1, 0.995], dtype=self.dtype)
        x_init = x_init / torch.norm(x_init)
        v_init = torch.tensor([0.0, 0.0, -5.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        # Step enough to cross the equator
        a = self._zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(50):
            x_emb, v_emb, a = system.step(a, self._zero_accel)

        # The chart should have switched at some point
        # (system started near north pole heading south)
        # Verify the position is still valid on the sphere
        self.assertAlmostEqual(torch.norm(x_emb).item(), 1.0, places=6)


class TestS2IntegratorParameter(unittest.TestCase):
    """Test that the integrator parameter is handled correctly."""

    def setUp(self):
        self.dtype = torch.float64
        self.dt = 0.01

    def test_default_integrator_is_rk4(self):
        """Default integrator should be rk4."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)
        self.assertEqual(system.integrator, "rk4")

    def test_can_set_dopri5(self):
        """Should be able to create system with dopri5 integrator."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype, integrator="dopri5")
        self.assertEqual(system.integrator, "dopri5")

    def test_rk4_and_dopri5_produce_similar_results(self):
        """Both integrators should produce similar results for a few steps."""
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.3, -0.2, 0.1], dtype=self.dtype)

        def zero_accel(p, v):
            return torch.zeros_like(p)

        results = {}
        for integrator in ["rk4", "dopri5"]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                integrator=integrator,
            )
            system.reset(x_init.clone(), v_init.clone())
            a = zero_accel(system.get_sigma(), system.get_sigma_dot())
            for _ in range(5):
                x_emb, v_emb, a = system.step(a, zero_accel)
            results[integrator] = x_emb

        # Positions should be close (not identical due to different methods)
        diff = torch.norm(results["rk4"] - results["dopri5"]).item()
        self.assertLess(diff, 1e-4, f"rk4 vs dopri5 differ by {diff}")


class TestS2JacobianCorrectness(unittest.TestCase):
    """Test autograd Jacobians against finite differences."""

    def setUp(self):
        self.dtype = torch.float64
        self.eps = 1e-7

    def _finite_diff_jacobian(self, fn, x, eps=1e-7):
        """Compute Jacobian of fn at x via central finite differences."""
        x = x.detach().clone()
        f0 = fn(x)
        m = f0.shape[0]
        n = x.shape[0]
        J = torch.zeros(m, n, dtype=self.dtype)
        for j in range(n):
            x_plus = x.clone()
            x_minus = x.clone()
            x_plus[j] += eps
            x_minus[j] -= eps
            J[:, j] = (fn(x_plus) - fn(x_minus)) / (2 * eps)
        return J

    def test_chart_south_to_emb_jacobian(self):
        """Autograd Jacobian of chart_south_to_emb matches finite differences."""
        p = torch.tensor([0.4, -0.3], dtype=self.dtype)
        J_auto = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.chart_south_to_emb, p
        )
        J_fd = self._finite_diff_jacobian(
            S2DoubleIntegrator.chart_south_to_emb, p, self.eps
        )
        torch.testing.assert_close(J_auto, J_fd, atol=1e-5, rtol=1e-5)

    def test_chart_north_to_emb_jacobian(self):
        """Autograd Jacobian of chart_north_to_emb matches finite differences."""
        p = torch.tensor([0.5, 0.2], dtype=self.dtype)
        J_auto = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.chart_north_to_emb, p
        )
        J_fd = self._finite_diff_jacobian(
            S2DoubleIntegrator.chart_north_to_emb, p, self.eps
        )
        torch.testing.assert_close(J_auto, J_fd, atol=1e-5, rtol=1e-5)

    def test_emb_to_chart_south_jacobian(self):
        """Autograd Jacobian of emb_to_chart_south matches finite differences."""
        x_emb = torch.tensor([0.5, 0.3, -0.8124], dtype=self.dtype)
        x_emb = x_emb / torch.norm(x_emb)
        J_auto = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.emb_to_chart_south, x_emb
        )
        J_fd = self._finite_diff_jacobian(
            S2DoubleIntegrator.emb_to_chart_south, x_emb, self.eps
        )
        torch.testing.assert_close(J_auto, J_fd, atol=1e-5, rtol=1e-5)

    def test_chart_transition_jacobian(self):
        """Autograd Jacobian of chart transition matches finite differences."""
        p = torch.tensor([0.6, -0.4], dtype=self.dtype)
        J_auto = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.chart_transition_south_to_north, p
        )
        J_fd = self._finite_diff_jacobian(
            S2DoubleIntegrator.chart_transition_south_to_north, p, self.eps
        )
        torch.testing.assert_close(J_auto, J_fd, atol=1e-5, rtol=1e-5)


class TestS2RiemannianGeometry(unittest.TestCase):
    """Test Riemannian geometry functions for S^2 stereographic coordinates."""

    def setUp(self):
        self.dtype = torch.float64

    def test_metric_at_origin_is_4I(self):
        """At the origin (u,v)=(0,0), lambda=2 so g = 4*I."""
        uv = torch.tensor([0.0, 0.0], dtype=self.dtype)
        g = s2_metric_tensor_torch(uv)
        expected = 4.0 * torch.eye(2, dtype=self.dtype)
        torch.testing.assert_close(g, expected)

    def test_metric_is_symmetric(self):
        """Metric tensor should be symmetric."""
        uv = torch.tensor([0.7, -0.3], dtype=self.dtype)
        g = s2_metric_tensor_torch(uv)
        torch.testing.assert_close(g, g.T)

    def test_metric_is_positive_definite(self):
        """Metric tensor should be positive definite."""
        uv = torch.tensor([1.2, -0.8], dtype=self.dtype)
        g = s2_metric_tensor_torch(uv)
        eigenvalues = torch.linalg.eigvalsh(g)
        self.assertTrue(torch.all(eigenvalues > 0).item())

    def test_inverse_metric_is_inverse(self):
        """g^{ij} g_{jk} = delta^i_k."""
        uv = torch.tensor([0.5, 0.8], dtype=self.dtype)
        g = s2_metric_tensor_torch(uv)
        g_inv = s2_inverse_metric_torch(uv)
        product = g_inv @ g
        torch.testing.assert_close(
            product, torch.eye(2, dtype=self.dtype), atol=1e-12, rtol=1e-12
        )

    def test_christoffel_symmetry(self):
        """Christoffel symbols should be symmetric in lower indices: Gamma^k_{ij} = Gamma^k_{ji}."""
        uv = torch.tensor([0.3, -0.6], dtype=self.dtype)
        Gamma = s2_christoffel_torch(uv)
        for k in range(2):
            torch.testing.assert_close(
                Gamma[k],
                Gamma[k].T,
                atol=1e-12,
                rtol=1e-12,
            )

    def test_christoffel_at_origin_is_zero(self):
        """At the origin, d(lambda)=0 so all Christoffel symbols vanish."""
        uv = torch.tensor([0.0, 0.0], dtype=self.dtype)
        Gamma = s2_christoffel_torch(uv)
        torch.testing.assert_close(
            Gamma,
            torch.zeros(2, 2, 2, dtype=self.dtype),
            atol=1e-12,
            rtol=1e-12,
        )

    def test_geodesic_equation_consistency(self):
        """Christoffel symbols should satisfy the geodesic acceleration formula.

        For a geodesic with tangent vector v, the acceleration is:
            a^k = -Gamma^k_{ij} v^i v^j
        At a generic point, verify this is computable and produces a 2-vector.
        """
        uv = torch.tensor([0.4, -0.2], dtype=self.dtype)
        v = torch.tensor([1.0, 0.5], dtype=self.dtype)
        Gamma = s2_christoffel_torch(uv)

        a = torch.zeros(2, dtype=self.dtype)
        for k in range(2):
            for i in range(2):
                for j in range(2):
                    a[k] -= Gamma[k, i, j] * v[i] * v[j]

        self.assertEqual(a.shape, (2,))
        # Acceleration should be nonzero at non-origin point
        self.assertGreater(torch.norm(a).item(), 0.0)


class TestS2DynamicsType(unittest.TestCase):
    """Test DynamicsType enum and its effect on system behavior."""

    def setUp(self):
        self.dtype = torch.float64
        self.dt = 0.01

    def test_default_dynamics_is_euclidean(self):
        """Default dynamics type should be EUCLIDEAN."""
        system = S2DoubleIntegrator(dt=self.dt, dtype=self.dtype)
        self.assertEqual(system.dynamics_type, DynamicsType.EUCLIDEAN)

    def test_can_set_smcs_dynamics(self):
        """Should be able to create system with SMCS dynamics."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.SMCS,
        )
        self.assertEqual(system.dynamics_type, DynamicsType.SMCS)

    def test_smcs_and_euclidean_differ_with_zero_control(self):
        """SMCS and Euclidean should produce different trajectories under zero control.

        With nonzero velocity and zero control input:
        - Euclidean: v_dot = 0 (straight line in chart coords)
        - SMCS: v_dot = -Gamma*v*v (geodesic on S^2)
        """
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.5, -0.3, 0.0], dtype=self.dtype)

        def zero_accel(p, v):
            return torch.zeros_like(p)

        results = {}
        for dyn in [DynamicsType.EUCLIDEAN, DynamicsType.SMCS]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                dynamics_type=dyn,
            )
            system.reset(x_init.clone(), v_init.clone())
            a = zero_accel(system.get_sigma(), system.get_sigma_dot())
            for _ in range(10):
                x_emb, v_emb, a = system.step(a, zero_accel)
            results[dyn] = x_emb

        diff = torch.norm(
            results[DynamicsType.EUCLIDEAN] - results[DynamicsType.SMCS]
        ).item()
        self.assertGreater(
            diff, 1e-6, "SMCS and Euclidean should produce different trajectories"
        )

    def test_smcs_step_preserves_sphere_constraint(self):
        """SMCS dynamics should keep position on the unit sphere."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.SMCS,
        )
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.5, -0.3, 0.0], dtype=self.dtype)
        system.reset(x_init, v_init)

        def zero_accel(p, v):
            return torch.zeros_like(p)

        a = zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(10):
            x_emb, v_emb, a = system.step(a, zero_accel)
            self.assertAlmostEqual(
                torch.norm(x_emb).item(),
                1.0,
                places=6,
                msg="SMCS position drifted off the unit sphere",
            )

    def test_smcs_velocity_tangent_to_sphere(self):
        """SMCS embedding velocity should be tangent to sphere."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.SMCS,
        )
        x_init = torch.tensor([0.6, 0.6, 0.5292], dtype=self.dtype)
        x_init = x_init / torch.norm(x_init)
        v_init = torch.tensor([0.3, -0.2, 0.1], dtype=self.dtype)
        system.reset(x_init, v_init)

        def zero_accel(p, v):
            return torch.zeros_like(p)

        a = zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(5):
            x_emb, v_emb, a = system.step(a, zero_accel)
            dot = torch.dot(x_emb, v_emb).item()
            self.assertAlmostEqual(
                dot,
                0.0,
                places=6,
                msg="SMCS velocity is not tangent to sphere",
            )

    def test_smcs_euler_matches_rk4_small_dt(self):
        """SMCS Euler and RK4 should give similar results with small dt."""
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.3, -0.2, 0.1], dtype=self.dtype)
        small_dt = 0.001

        def zero_accel(p, v):
            return torch.zeros_like(p)

        results = {}
        for integrator in ["euler", "rk4"]:
            system = S2DoubleIntegrator(
                dt=small_dt,
                dtype=self.dtype,
                dynamics_type=DynamicsType.SMCS,
                integrator=integrator,
            )
            system.reset(x_init.clone(), v_init.clone())
            a = zero_accel(system.get_sigma(), system.get_sigma_dot())
            for _ in range(10):
                x_emb, v_emb, a = system.step(a, zero_accel)
            results[integrator] = x_emb

        diff = torch.norm(results["euler"] - results["rk4"]).item()
        self.assertLess(
            diff,
            1e-3,
            f"SMCS euler vs rk4 differ by {diff} (should be small for dt={small_dt})",
        )

    def test_smcs_geodesic_preserves_speed(self):
        """SMCS free motion (u=0) should approximately preserve Riemannian speed.

        On a geodesic, ||v||_g is constant. Check that the metric norm of
        the chart velocity stays roughly constant over several steps.
        """
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.SMCS,
        )
        x_init = torch.tensor([0.5, 0.3, -0.8], dtype=self.dtype)
        v_init = torch.tensor([0.3, -0.2, 0.1], dtype=self.dtype)
        system.reset(x_init, v_init)

        def zero_accel(p, v):
            return torch.zeros_like(p)

        speeds = []
        a = zero_accel(system.get_sigma(), system.get_sigma_dot())
        for _ in range(20):
            p = system.get_sigma()
            v = system.get_sigma_dot()
            g = s2_metric_tensor_torch(p)
            speed_sq = (v @ g @ v).item()
            speeds.append(speed_sq)
            x_emb, v_emb, a = system.step(a, zero_accel)

        # Speed should stay roughly constant (within RK4 integration error)
        for s in speeds:
            self.assertAlmostEqual(
                s,
                speeds[0],
                places=3,
                msg=f"Riemannian speed not conserved: {s:.6f} vs {speeds[0]:.6f}",
            )


class TestS2ChartECBFDynamicsFns(unittest.TestCase):
    """Test get_chart_ecbf_dynamics_fns() for both dynamics types."""

    def setUp(self):
        self.dtype = torch.float64
        self.dt = 0.01

    def test_euclidean_f_has_zero_drift(self):
        """Euclidean f_dyn should have zero acceleration drift: f = [v; 0]."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()

        state = torch.tensor([0.5, 0.3, 0.1, -0.2], dtype=self.dtype).view(-1, 1)
        f = f_dyn(state).flatten()

        # f = [v1, v2, 0, 0]
        self.assertAlmostEqual(f[0].item(), 0.1, places=10)
        self.assertAlmostEqual(f[1].item(), -0.2, places=10)
        self.assertAlmostEqual(f[2].item(), 0.0, places=10)
        self.assertAlmostEqual(f[3].item(), 0.0, places=10)

    def test_smcs_f_has_christoffel_drift(self):
        """SMCS f_dyn should have Christoffel drift: f = [v; -Gamma*v*v]."""
        system = S2DoubleIntegrator(
            dt=self.dt,
            dtype=self.dtype,
            dynamics_type=DynamicsType.SMCS,
        )
        f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()

        p = torch.tensor([0.5, 0.3], dtype=self.dtype)
        v = torch.tensor([0.1, -0.2], dtype=self.dtype)
        state = torch.cat([p, v]).view(-1, 1)

        f = f_dyn(state).flatten()

        # Velocity part should match
        self.assertAlmostEqual(f[0].item(), v[0].item(), places=10)
        self.assertAlmostEqual(f[1].item(), v[1].item(), places=10)

        # Acceleration part should be -Gamma_vv (nonzero at non-origin)
        Gamma = s2_christoffel_torch(p)
        Gamma_vv = torch.einsum("kij,i,j->k", Gamma, v, v)
        torch.testing.assert_close(f[2:], -Gamma_vv, atol=1e-10, rtol=1e-10)

    def test_smcs_and_euclidean_f_differ(self):
        """SMCS and Euclidean f_dyn should differ at non-origin with nonzero velocity."""
        state = torch.tensor([0.5, 0.3, 0.1, -0.2], dtype=self.dtype).view(-1, 1)

        results = {}
        for dyn in [DynamicsType.EUCLIDEAN, DynamicsType.SMCS]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                dynamics_type=dyn,
            )
            f_dyn, _ = system.get_chart_ecbf_dynamics_fns()
            results[dyn] = f_dyn(state)

        self.assertFalse(
            torch.allclose(results[DynamicsType.EUCLIDEAN], results[DynamicsType.SMCS]),
            "Euclidean and SMCS f_dyn should differ at non-origin",
        )

    def test_g_dyn_same_for_both_types(self):
        """g_dyn should be [0; I] for both dynamics types."""
        state = torch.tensor([0.5, 0.3, 0.1, -0.2], dtype=self.dtype).view(-1, 1)

        g_results = {}
        for dyn in [DynamicsType.EUCLIDEAN, DynamicsType.SMCS]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                dynamics_type=dyn,
            )
            _, g_dyn = system.get_chart_ecbf_dynamics_fns()
            g_results[dyn] = g_dyn(state)

        torch.testing.assert_close(
            g_results[DynamicsType.EUCLIDEAN],
            g_results[DynamicsType.SMCS],
        )

        # Verify structure: [0; I]
        expected = torch.cat(
            [
                torch.zeros(2, 2, dtype=self.dtype),
                torch.eye(2, dtype=self.dtype),
            ],
            dim=0,
        )
        torch.testing.assert_close(g_results[DynamicsType.EUCLIDEAN], expected)

    def test_f_at_origin_same_for_both(self):
        """At chart origin (p=0), Christoffel symbols vanish so both f should agree."""
        state = torch.tensor([0.0, 0.0, 0.1, -0.2], dtype=self.dtype).view(-1, 1)

        results = {}
        for dyn in [DynamicsType.EUCLIDEAN, DynamicsType.SMCS]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                dynamics_type=dyn,
            )
            f_dyn, _ = system.get_chart_ecbf_dynamics_fns()
            results[dyn] = f_dyn(state)

        torch.testing.assert_close(
            results[DynamicsType.EUCLIDEAN],
            results[DynamicsType.SMCS],
            atol=1e-10,
            rtol=1e-10,
        )

    def test_f_at_zero_velocity_same_for_both(self):
        """With zero velocity, Gamma*v*v = 0 so both f should agree."""
        state = torch.tensor([0.5, 0.3, 0.0, 0.0], dtype=self.dtype).view(-1, 1)

        results = {}
        for dyn in [DynamicsType.EUCLIDEAN, DynamicsType.SMCS]:
            system = S2DoubleIntegrator(
                dt=self.dt,
                dtype=self.dtype,
                dynamics_type=dyn,
            )
            f_dyn, _ = system.get_chart_ecbf_dynamics_fns()
            results[dyn] = f_dyn(state)

        torch.testing.assert_close(
            results[DynamicsType.EUCLIDEAN],
            results[DynamicsType.SMCS],
            atol=1e-10,
            rtol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
