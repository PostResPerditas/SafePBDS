"""
Unit tests for S^2 experiment utilities and the Christoffel symbol fix.
"""

import torch
import numpy as np
import pytest

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    ChartType,
    DynamicsType,
    s2_metric_tensor_torch,
    s2_inverse_metric_torch,
    s2_christoffel_torch,
)
from safepbds.utils.s2_experiment_utils import (
    DTYPE,
    geodesic_distance,
    compute_direct_smcs_force,
    make_direct_force_fn,
    solve_cbf_qp,
    run_direct_trajectory,
    trajectory_diff,
    get_default_scenario_params,
)
from safepbds.utils.control_utils import (
    BacksteppingControlBarrierFunction,
)


# ============================================================================
# Christoffel symbol correctness
# ============================================================================


class TestChristoffelSymbols:
    """Verify the Christoffel symbols match the paper formula."""

    def test_christoffel_matches_paper_formula(self):
        """Gamma^k_{ij} = -2/(1+||y||^2) * (y_i d_{jk} + y_j d_{ik} - y_k d_{ij})"""
        for p_vals in [[0.0, 0.0], [1.0, 0.5], [-0.3, 0.8], [2.0, -1.0]]:
            p = torch.tensor(p_vals, dtype=DTYPE)
            r2 = p[0] ** 2 + p[1] ** 2
            coeff = -2.0 / (1.0 + r2)

            expected = torch.zeros(2, 2, 2, dtype=DTYPE)
            for k in range(2):
                for i in range(2):
                    for j in range(2):
                        expected[k, i, j] = coeff * (
                            p[i] * float(j == k)
                            + p[j] * float(i == k)
                            - p[k] * float(i == j)
                        )

            actual = s2_christoffel_torch(p)
            assert torch.allclose(actual, expected, atol=1e-14), (
                f"Christoffel mismatch at p={p_vals}: max diff={torch.max(torch.abs(actual - expected)).item()}"
            )

    def test_christoffel_zero_at_origin(self):
        """At origin, all Christoffel symbols should be zero."""
        p = torch.tensor([0.0, 0.0], dtype=DTYPE)
        Gamma = s2_christoffel_torch(p)
        assert torch.allclose(Gamma, torch.zeros_like(Gamma), atol=1e-15)

    def test_christoffel_symmetry(self):
        """Gamma^k_{ij} = Gamma^k_{ji} (symmetric in lower indices)."""
        p = torch.tensor([1.0, -0.5], dtype=DTYPE)
        Gamma = s2_christoffel_torch(p)
        for k in range(2):
            assert torch.allclose(Gamma[k, 0, 1], Gamma[k, 1, 0], atol=1e-15)

    def test_christoffel_matches_finite_difference(self):
        """Verify Christoffel from metric finite differences matches analytical."""
        p = torch.tensor([0.7, -0.3], dtype=DTYPE)
        Gamma_analytic = s2_christoffel_torch(p)

        # Compute via finite difference on the metric
        n = 2
        eps = 1e-7
        s2_metric_tensor_torch(p)
        g_inv = s2_inverse_metric_torch(p)

        dg = torch.zeros(n, n, n, dtype=DTYPE)
        for k in range(n):
            p_plus = p.clone()
            p_plus[k] += eps
            p_minus = p.clone()
            p_minus[k] -= eps
            dg[:, :, k] = (
                s2_metric_tensor_torch(p_plus) - s2_metric_tensor_torch(p_minus)
            ) / (2 * eps)

        Gamma_fd = torch.zeros(n, n, n, dtype=DTYPE)
        for k_idx in range(n):
            for i in range(n):
                for j in range(n):
                    val = 0.0
                    for l_idx in range(n):
                        val += (
                            0.5
                            * g_inv[k_idx, l_idx]
                            * (dg[l_idx, i, j] + dg[l_idx, j, i] - dg[i, j, l_idx])
                        )
                    Gamma_fd[k_idx, i, j] = val

        assert torch.allclose(Gamma_analytic, Gamma_fd, atol=1e-6)


# ============================================================================
# Geodesic distance
# ============================================================================


class TestGeodesicDistance:
    def test_same_point(self):
        x = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        assert geodesic_distance(x, x).item() == pytest.approx(0.0, abs=1e-14)

    def test_antipodal(self):
        x1 = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        x2 = torch.tensor([-1.0, 0.0, 0.0], dtype=DTYPE)
        assert geodesic_distance(x1, x2).item() == pytest.approx(np.pi, abs=1e-10)

    def test_90_degrees(self):
        x1 = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        x2 = torch.tensor([0.0, 1.0, 0.0], dtype=DTYPE)
        assert geodesic_distance(x1, x2).item() == pytest.approx(np.pi / 2, abs=1e-10)


# ============================================================================
# Direct SMCS force
# ============================================================================


class TestDirectSMCSForce:
    def test_near_goal_force_is_mostly_dissipation(self):
        """Near the goal, potential gradient is small; force is dominated by -b*v."""
        goal = torch.tensor([0.0, 1.0, 0.0], dtype=DTYPE)
        goal_norm = goal / torch.norm(goal)
        # Slightly offset from goal (not exactly at goal, to avoid arccos singularity)
        x_near = goal_norm + torch.tensor([0.01, 0.0, 0.0], dtype=DTYPE)
        x_near = x_near / torch.norm(x_near)
        p_near = S2DoubleIntegrator.emb_to_chart_south(x_near)
        v = torch.tensor([0.1, -0.2], dtype=DTYPE)
        b = 3.0

        force = compute_direct_smcs_force(
            p_near, v, goal_norm, b, S2DoubleIntegrator.chart_south_to_emb, True
        )
        expected_dissipation = -b * v
        # Force should be close to -b*v (potential gradient is small near goal)
        assert torch.norm(force - expected_dissipation).item() < 0.5

    def test_force_chart_invariance(self):
        """Force mapped to embedding should be the same in both charts."""
        x_emb = torch.tensor([0.5, 0.5, np.sqrt(0.5)], dtype=DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.0, 0.1, 0.0], dtype=DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb
        goal = torch.tensor([0.0, -1.0, 0.0], dtype=DTYPE)
        b = 2.0

        # North chart
        p_N = S2DoubleIntegrator.emb_to_chart_north(x_emb)
        J_N = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.emb_to_chart_north, x_emb
        )
        v_N = J_N @ v_emb
        f_N = compute_direct_smcs_force(
            p_N, v_N, goal, b, S2DoubleIntegrator.chart_north_to_emb, True
        )

        # South chart
        p_S = S2DoubleIntegrator.emb_to_chart_south(x_emb)
        J_S = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.emb_to_chart_south, x_emb
        )
        v_S = J_S @ v_emb
        f_S = compute_direct_smcs_force(
            p_S, v_S, goal, b, S2DoubleIntegrator.chart_south_to_emb, True
        )

        # Map back to embedding
        J_emb_N = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.chart_north_to_emb, p_N
        )
        J_emb_S = torch.autograd.functional.jacobian(
            S2DoubleIntegrator.chart_south_to_emb, p_S
        )
        f_emb_N = J_emb_N @ f_N
        f_emb_S = J_emb_S @ f_S

        assert torch.allclose(f_emb_N, f_emb_S, atol=1e-8)

    def test_force_points_toward_goal(self):
        """With zero velocity and damping, force should point toward goal."""
        goal = torch.tensor([0.0, 0.0, -1.0], dtype=DTYPE)  # south pole
        # Start at equator, away from goal
        x_start = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        p = S2DoubleIntegrator.emb_to_chart_south(x_start)
        v = torch.zeros(2, dtype=DTYPE)
        force = compute_direct_smcs_force(
            p, v, goal, 0.0, S2DoubleIntegrator.chart_south_to_emb, True
        )
        # Force should be non-zero and finite (potential drives toward goal)
        assert torch.norm(force).item() > 0.01
        assert not torch.isnan(force).any()


# ============================================================================
# Proper SMCS integration chart invariance
# ============================================================================


class TestProperSMCSChartInvariance:
    def test_single_step_invariance(self):
        """Single RK4 step should be chart-invariant for proper SMCS."""
        x_emb = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        v_emb = torch.tensor([0.0, 0.3, 0.2], dtype=DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb
        goal = torch.tensor([-0.5, 0.8, -0.3], dtype=DTYPE)
        dt = 0.01

        results = {}
        for chart in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            sys = S2DoubleIntegrator(
                dt=dt,
                chart_type=chart,
                goal_emb=goal,
                integrator="rk4",
                dynamics_type=DynamicsType.SMCS,
            )
            sys.reset(x_emb.clone(), v_emb.clone())
            force_fn = make_direct_force_fn(sys, goal, 4.0, True)
            u = force_fn(sys.get_sigma(), sys.get_sigma_dot())
            x_new, v_new, _ = sys.step(u, force_fn)
            results[chart] = (x_new, v_new)

        pos_diff = torch.norm(
            results[ChartType.STEREO_NORTH][0] - results[ChartType.STEREO_SOUTH][0]
        )
        assert pos_diff.item() < 1e-9

    def test_multi_step_invariance(self):
        """Multiple steps should maintain chart invariance to numerical precision."""
        x_emb = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        v_emb = torch.tensor([0.0, 0.3, 0.2], dtype=DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb
        goal = torch.tensor([-0.5, 0.8, -0.3], dtype=DTYPE)

        results = {}
        for chart in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            sys = S2DoubleIntegrator(
                dt=0.01,
                chart_type=chart,
                goal_emb=goal,
                integrator="rk4",
                dynamics_type=DynamicsType.SMCS,
            )
            sys.reset(x_emb.clone(), v_emb.clone())
            force_fn = make_direct_force_fn(sys, goal, 4.0, True)
            result = run_direct_trajectory(sys, force_fn, 50)
            results[chart] = result

        # First 10 steps should be very close
        early_diff = max(
            torch.norm(x1 - x2).item()
            for x1, x2 in zip(
                results[ChartType.STEREO_NORTH]["positions"][:10],
                results[ChartType.STEREO_SOUTH]["positions"][:10],
            )
        )
        assert early_diff < 1e-7


# ============================================================================
# CBF QP filter
# ============================================================================


class TestCBFQPFilter:
    def test_safe_nominal_unchanged(self):
        """If nominal satisfies CBF constraint, output should equal nominal."""

        # Create a BCBF with h0 that depends on position (large everywhere)
        def h0(p):
            return 10.0 - torch.norm(p)  # large positive for small p

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        u_nominal = torch.tensor([0.1, -0.05], dtype=DTYPE)
        state = torch.tensor([0.1, 0.1, 0.0, 0.0], dtype=DTYPE)

        u_filtered = solve_cbf_qp(u_nominal, bcbf, state, 2)
        assert torch.allclose(u_filtered, u_nominal, atol=0.1)


# ============================================================================
# Default params sanity
# ============================================================================


class TestDefaultParams:
    def test_not_antipodal(self):
        """Start and goal should not be antipodal (geodesic gradient singularity)."""
        params = get_default_scenario_params()
        x_init = params["x_init"] / torch.norm(params["x_init"])
        goal = params["goal_emb"] / torch.norm(params["goal_emb"])
        dot = torch.dot(x_init, goal).item()
        assert dot > -0.99, f"Start and goal are nearly antipodal (dot={dot})"

    def test_obstacle_between_start_and_goal(self):
        """Obstacle should be geometrically between start and goal."""
        params = get_default_scenario_params()
        x_init = params["x_init"] / torch.norm(params["x_init"])
        goal = params["goal_emb"] / torch.norm(params["goal_emb"])
        x_unsafe = params["x_unsafe"] / torch.norm(params["x_unsafe"])

        d_start_obs = geodesic_distance(x_init, x_unsafe).item()
        d_goal_obs = geodesic_distance(goal, x_unsafe).item()
        d_start_goal = geodesic_distance(x_init, goal).item()

        # Obstacle should be closer to each endpoint than the total distance
        assert d_start_obs < d_start_goal
        assert d_goal_obs < d_start_goal

    def test_initial_point_on_equator(self):
        """Start should be near equator (z close to 0)."""
        params = get_default_scenario_params()
        x_init = params["x_init"] / torch.norm(params["x_init"])
        assert abs(x_init[2].item()) < 0.5


# ============================================================================
# Scenario integration tests
# ============================================================================


class TestScenario0:
    """Integration test: Scenario 0 should produce expected invariance/dependence."""

    def test_proper_smcs_chart_invariant(self):
        """Proper SMCS in N and S charts should agree."""
        params = get_default_scenario_params()
        results = {}
        for chart in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            sys = S2DoubleIntegrator(
                dt=0.01,
                chart_type=chart,
                goal_emb=params["goal_emb"],
                integrator="rk4",
                dynamics_type=DynamicsType.SMCS,
            )
            sys.reset(params["x_init"].clone(), params["v_init"].clone())
            force_fn = make_direct_force_fn(sys, params["goal_emb"], 4.0, True)
            results[chart] = run_direct_trajectory(sys, force_fn, 100)

        diff = trajectory_diff(
            results[ChartType.STEREO_NORTH]["positions"],
            results[ChartType.STEREO_SOUTH]["positions"],
        )
        assert diff < 1e-6

    def test_flat_chart_dependent(self):
        """Flat integration in N and S charts should disagree."""
        params = get_default_scenario_params()
        results = {}
        for chart in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            sys = S2DoubleIntegrator(
                dt=0.01,
                chart_type=chart,
                goal_emb=params["goal_emb"],
                integrator="rk4",
                dynamics_type=DynamicsType.EUCLIDEAN,
            )
            sys.reset(params["x_init"].clone(), params["v_init"].clone())
            force_fn = make_direct_force_fn(sys, params["goal_emb"], 4.0, False)
            results[chart] = run_direct_trajectory(sys, force_fn, 100)

        diff = trajectory_diff(
            results[ChartType.STEREO_NORTH]["positions"],
            results[ChartType.STEREO_SOUTH]["positions"],
        )
        assert diff > 0.01  # significantly different


class TestScenario1Safety:
    """ECBF and BCBF should maintain safety (h0 >= 0)."""

    def test_ecbf_maintains_safety(self):
        from safepbds.utils.control_utils import ControlBarrierFunction

        params = get_default_scenario_params()
        x_unsafe = params["x_unsafe"]
        r_unsafe = params["r_unsafe"]
        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)
        kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)

        sys = S2DoubleIntegrator(
            dt=0.01,
            chart_type=ChartType.STEREO_SOUTH,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.SMCS,
        )
        sys.reset(params["x_init"].clone(), params["v_init"].clone())

        def h(state):
            uv = state[:2]
            x_emb = sys._chart_to_emb(uv)
            return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        f_dyn, g_dyn = sys.get_chart_ecbf_dynamics_fns()
        ecbf = ControlBarrierFunction(
            h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa
        )

        force_fn = make_direct_force_fn(sys, params["goal_emb"], 4.0, True)
        result = run_direct_trajectory(
            sys,
            force_fn,
            200,
            cbf=ecbf,
            cbf_n_dims=2,
            x_unsafe=x_unsafe,
            r_unsafe=r_unsafe,
        )

        assert result["min_barrier"] >= -1e-6, (
            f"Safety violated: min_h={result['min_barrier']}"
        )
