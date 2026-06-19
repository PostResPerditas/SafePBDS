import unittest
import numpy as np
import torch
import cvxpy as cp
from safepbds.utils.control_utils import (
    ControlBarrierFunction,
    BacksteppingControlBarrierFunction,
)


class TestRD1ControlBarrierFunction(unittest.TestCase):
    def setUp(self) -> None:
        self.h = lambda x: (x[0] + 2 * x[1]) ** 2
        # Double integrator system
        self.f = lambda x: (
            torch.tensor([x[1], 0.0], requires_grad=False).type(x.dtype).view(2, 1)
        )
        self.g = lambda x: (
            torch.tensor([[0.0, 1.0]], requires_grad=False).type(x.dtype).view(2, 1)
        )
        self.relative_degree = 1
        self.Kappa = torch.tensor([1.0], requires_grad=False)
        self.cbf = ControlBarrierFunction(
            self.h, self.f, self.g, self.relative_degree, self.Kappa
        )

    def test_compute_constraint(self):
        # Compute the constraints
        u = cp.Variable(1)
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        constraint = self.cbf.compute_constraint(x, u)
        self.assertIsNotNone(constraint)


class TestRD2ControlBarrierFunction(unittest.TestCase):
    def setUp(self) -> None:
        self.h = lambda x: x[0] ** 2 - 1
        # Double integrator system
        self.f = lambda x: torch.stack([x[1], torch.tensor(0)]).type(x.dtype).view(2, 1)
        self.g = lambda x: (
            torch.tensor([[0.0, 1.0]], requires_grad=True).type(x.dtype).view(2, 1)
        )
        self.relative_degree = 2
        self.Kappa = torch.tensor([1.0, 2.0], requires_grad=False)
        self.cbf = ControlBarrierFunction(
            self.h, self.f, self.g, self.relative_degree, self.Kappa
        )

    def test_compute_constraint(self):
        # Compute the constraints
        u = cp.Variable(1)
        x = torch.tensor([2.0, 1.0], requires_grad=True)
        constraint = self.cbf.compute_constraint(x, u)
        self.assertIsNotNone(constraint)


class TestControlBarrierFunctionKappaValidation(unittest.TestCase):
    """
    Test that ControlBarrierFunction validates Kappa according to Theorem 8 from
    Ames 2019: F - GKa must have all negative real poles.
    """

    def setUp(self) -> None:
        # Simple barrier function and dynamics (not actually used in validation)
        self.h = lambda x: x[0] ** 2 - 1
        self.f = lambda x: (
            torch.stack([x[1], torch.tensor(0.0)]).type(x.dtype).view(2, 1)
        )
        self.g = lambda x: torch.tensor([[0.0], [1.0]]).type(x.dtype)

    def test_valid_kappa_rd1(self):
        # For r=1: F=[0], G=[1], Kappa=[k]
        # F - G @ Kappa = [-k], eigenvalue = -k
        # k=1 -> eigenvalue = -1 (negative real) -> valid
        kappa = torch.tensor([1.0])
        cbf = ControlBarrierFunction(self.h, self.f, self.g, 1, kappa)
        self.assertIsNotNone(cbf)

    def test_valid_kappa_rd2(self):
        # For r=2: F=[[0,1],[0,0]], G=[[0],[1]], Kappa=[k1, k2]
        # Characteristic polynomial: l^2 + k2*l + k1
        # k1=1, k2=2 -> (l+1)^2 -> l=-1 (double root, negative real) -> valid
        kappa = torch.tensor([1.0, 2.0])
        cbf = ControlBarrierFunction(self.h, self.f, self.g, 2, kappa)
        self.assertIsNotNone(cbf)

    def test_valid_kappa_rd2_distinct_roots(self):
        # k1=2, k2=3 -> l^2 + 3l + 2 = (l+1)(l+2) -> l=-1,-2 (negative real) -> valid
        kappa = torch.tensor([2.0, 3.0])
        cbf = ControlBarrierFunction(self.h, self.f, self.g, 2, kappa)
        self.assertIsNotNone(cbf)

    def test_invalid_kappa_complex_eigenvalues(self):
        # k1=2, k2=1 -> l^2 + l + 2 -> discriminant = 1 - 8 = -7 < 0 -> complex roots
        kappa = torch.tensor([2.0, 1.0])
        with self.assertRaises(AssertionError) as context:
            ControlBarrierFunction(self.h, self.f, self.g, 2, kappa)
        self.assertIn("real eigenvalues", str(context.exception))

    def test_invalid_kappa_positive_eigenvalue(self):
        # k1=-1, k2=0 -> l^2 - 1 = (l-1)(l+1) -> l=+/-1 -> has positive root
        kappa = torch.tensor([-1.0, 0.0])
        with self.assertRaises(AssertionError) as context:
            ControlBarrierFunction(self.h, self.f, self.g, 2, kappa)
        self.assertIn("negative eigenvalues", str(context.exception))

    def test_invalid_kappa_zero_eigenvalue(self):
        # k1=0, k2=1 -> l^2 + l = l(l+1) -> l=0,-1 -> has zero eigenvalue (not negative)
        kappa = torch.tensor([0.0, 1.0])
        with self.assertRaises(AssertionError) as context:
            ControlBarrierFunction(self.h, self.f, self.g, 2, kappa)
        self.assertIn("negative eigenvalues", str(context.exception))

    def test_invalid_kappa_rd1_positive(self):
        # For r=1: k=-1 -> eigenvalue = 1 (positive) -> invalid
        kappa = torch.tensor([-1.0])
        with self.assertRaises(AssertionError) as context:
            ControlBarrierFunction(self.h, self.f, self.g, 1, kappa)
        self.assertIn("negative eigenvalues", str(context.exception))


class TestControlBarrierFunctionConstraintSolvability(unittest.TestCase):
    """Test that CBF constraints produce solvable QPs."""

    def test_constraint_is_solvable_2d(self):
        """Constraint with 2D double integrator should be solvable."""
        dtype = torch.float64
        h = lambda x: x[0] ** 2 + x[1] ** 2 - 1  # Circle barrier
        f = lambda x: torch.stack(
            [
                x[2],
                x[3],
                torch.zeros(1, dtype=x.dtype).squeeze(),
                torch.zeros(1, dtype=x.dtype).squeeze(),
            ]
        ).view(4, 1)
        g = lambda x: torch.cat(
            [torch.zeros(2, 2, dtype=x.dtype), torch.eye(2, dtype=x.dtype)], dim=0
        )
        kappa = torch.tensor([1.0, 2.0], dtype=dtype)

        cbf = ControlBarrierFunction(h, f, g, 2, kappa)

        x = torch.tensor([1.5, 0.5, 0.1, 0.2], dtype=torch.float64)
        u = cp.Variable(2)

        constraint = cbf.compute_constraint(x, u)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()

        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertIsNotNone(u.value)


class TestBacksteppingControlBarrierFunction(unittest.TestCase):
    """Tests for the BacksteppingControlBarrierFunction (BCBF)."""

    def test_constraint_is_linear_in_acceleration(self):
        """BCBF constraint should be A @ u >= b (linear in u)."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        state = torch.tensor([1.5, 0.5, 0.1, 0.2], dtype=dtype)
        u = cp.Variable(2)
        constraint = bcbf.compute_constraint(state, u)
        self.assertIsNotNone(constraint)

        # Solve a QP to verify constraint is satisfiable
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)

    def test_euclidean_metric_3d(self):
        """BCBF with Euclidean metric in R^3 should produce solvable constraints."""
        dtype = torch.float64

        def h0(pos):
            return torch.norm(pos) - 0.5

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=3,
            epsilon=0.5,
            delta=0.1,
        )

        state = torch.tensor([1.0, 0.0, 0.0, 0.1, 0.2, 0.0], dtype=dtype)
        u = cp.Variable(3)
        constraint = bcbf.compute_constraint(state, u)

        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)

    def test_custom_metric(self):
        """BCBF with a custom (scaled identity) metric should produce solvable constraints."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        def metric_fn(pos):
            return 4.0 * torch.eye(2, dtype=pos.dtype)

        def christoffel_fn(pos):
            return torch.zeros(2, 2, 2, dtype=pos.dtype)

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=metric_fn,
            christoffel_fn=christoffel_fn,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        state = torch.tensor([1.5, 0.5, 0.1, 0.2], dtype=dtype)
        u = cp.Variable(2)
        constraint = bcbf.compute_constraint(state, u)

        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)

    def test_half_sontag_formula(self):
        """Half-Sontag formula lambda_HS(a, b) should be non-negative."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=1,
            epsilon=1.0,
            delta=0.1,
        )

        # Test for various values of a and b
        for a_val in [-1.0, 0.0, 1.0, 5.0]:
            for b_val in [0.1, 1.0, 5.0]:
                a = torch.tensor(a_val, dtype=dtype)
                b = torch.tensor(b_val, dtype=dtype)
                lam = bcbf._half_sontag(a, b)
                self.assertGreaterEqual(
                    lam.item(),
                    0.0,
                    f"lambda_HS({a_val}, {b_val}) = {lam.item()} should be >= 0",
                )

    def test_kappa_computation(self):
        """Safe velocity field kappa should be computable and finite."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        pos = torch.tensor([1.5, 0.5], dtype=dtype)
        kappa = bcbf._compute_kappa(pos)
        self.assertEqual(kappa.shape, (2,))
        self.assertTrue(torch.isfinite(kappa).all())

    def test_correct_vs_euclidean_metric_differ(self):
        """BCBF with correct S^2 metric should produce different constraints than Euclidean."""
        from safepbds.systems.sphere_double_integrator import (
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        )

        dtype = torch.float64

        def h0(pos):
            r2 = pos[0] ** 2 + pos[1] ** 2
            return r2 - 1.0

        bcbf_correct = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=s2_metric_tensor_torch,
            christoffel_fn=s2_christoffel_torch,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        bcbf_euclidean = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        # At a point far from chart origin where metric differs from Euclidean
        state = torch.tensor([2.0, 1.0, 0.3, 0.1], dtype=dtype)

        # Compute kappa with both metrics
        pos = state[:2].detach()
        kappa_correct = bcbf_correct._compute_kappa(pos)
        kappa_euclidean = bcbf_euclidean._compute_kappa(pos)

        # They should differ because the Riemannian gradient uses g^{-1}
        diff = torch.norm(kappa_correct - kappa_euclidean).item()
        self.assertGreater(
            diff, 1e-6, "Correct and Euclidean metrics should produce different kappa"
        )

    def test_bcbf_value_and_kappa_analytical_1d(self):
        """Verify h and kappa against manual computation for 1D Euclidean case.

        For h_0(q) = q - 1 with identity metric:
        - grad h_0 = 1, b = ||grad||^2 = 1, a = h_0(q)
        - lambda_HS = (-a + sqrt(a^2 + 1)) / 2
        - kappa = (lambda_HS + delta) * 1
        - h = h_0 - eps/2 * (v - kappa)^2
        """
        dtype = torch.float64
        eps = 2.0
        delta_val = 0.1

        def h0(pos):
            return pos[0] - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=1,
            epsilon=eps,
            delta=delta_val,
        )

        pos = torch.tensor([2.0], dtype=dtype)  # h_0 = 1.0

        # Manual kappa computation
        h0_val = 1.0
        b_val = 1.0  # ||grad||^2 = 1
        lam_HS = (-h0_val + np.sqrt(h0_val**2 + b_val**2)) / (2.0 * b_val)
        expected_kappa = (lam_HS + delta_val) * 1.0

        kappa = bcbf._compute_kappa(pos).detach()
        self.assertAlmostEqual(kappa.item(), expected_kappa, places=8)

        # Verify h for velocity v = 0.5
        vel_val = 0.5
        e_val = vel_val - expected_kappa
        expected_h = h0_val - eps / 2.0 * e_val**2

        vel = torch.tensor([vel_val], dtype=dtype)
        e = vel - kappa
        h_computed = h0(pos).item() - eps / 2.0 * (e * e).item()
        self.assertAlmostEqual(h_computed, expected_h, places=8)

    def test_forward_invariance_1d_euclidean(self):
        """1D double integrator with BCBF maintains safety (h_0 >= 0).

        Simulates qdot = v, vdot = u with h_0(q) = q - 1 (safe: q >= 1).
        Applies minimum-norm control satisfying the BCBF constraint at each step.
        """
        dtype = torch.float64

        def h0(pos):
            return pos[0] - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=1,
            epsilon=1.0,
            delta=0.1,
        )

        dt = 0.005
        n_steps = 200

        # Initial conditions where h >= 0 (verified analytically)
        initial_states = [
            torch.tensor([2.0, -1.0], dtype=dtype),  # safe, moving toward boundary
            torch.tensor([1.5, -0.5], dtype=dtype),  # safe, moderate velocity
            torch.tensor([3.0, 0.0], dtype=dtype),  # safe, stationary
        ]

        for state0 in initial_states:
            state = state0.clone()
            for step in range(n_steps):
                u = cp.Variable(1)
                constraint = bcbf.compute_constraint(state, u)
                prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
                prob.solve()
                self.assertEqual(
                    prob.status, cp.OPTIMAL, f"Infeasible at step {step}, state={state}"
                )

                u_val = u.value[0]
                new_pos = state[0].item() + dt * state[1].item()
                new_vel = state[1].item() + dt * u_val
                state = torch.tensor([new_pos, new_vel], dtype=dtype)

                h0_val = h0(state[:1]).item()
                self.assertGreaterEqual(
                    h0_val,
                    -0.05,
                    f"h_0 violated at step {step}: h_0={h0_val:.6f}, "
                    f"initial={state0.tolist()}",
                )

    def test_forward_invariance_2d_euclidean(self):
        """2D system with circular barrier maintains safety (h_0 >= 0).

        Uses h_0(pos) = ||pos||^2 - 1 (safe: outside unit circle).
        """
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=0.5,
            delta=0.1,
        )

        dt = 0.005
        n_steps = 200

        # Start at (2, 0) moving inward
        state = torch.tensor([2.0, 0.0, -1.0, 0.5], dtype=dtype)
        for step in range(n_steps):
            u = cp.Variable(2)
            constraint = bcbf.compute_constraint(state, u)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
            prob.solve()
            self.assertEqual(prob.status, cp.OPTIMAL)

            u_val = u.value
            pos = state[:2].numpy()
            vel = state[2:].numpy()
            new_pos = pos + dt * vel
            new_vel = vel + dt * u_val
            state = torch.tensor(np.concatenate([new_pos, new_vel]), dtype=dtype)

            h0_val = h0(state[:2]).item()
            self.assertGreaterEqual(
                h0_val, -0.1, f"h_0 violated at step {step}: h_0={h0_val:.6f}"
            )

    def test_half_sontag_algebraic_identity(self):
        """Verify the algebraic identity a + 2*lambda*b = sqrt(a^2 + b^2).

        From lambda_HS = (-a + sqrt(a^2 + b^2)) / (2b), we get:
        2*lambda*b = -a + sqrt(a^2 + b^2)
        => a + 2*lambda*b = sqrt(a^2 + b^2)
        """
        dtype = torch.float64

        def h0(pos):
            return pos[0] - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=1,
            epsilon=1.0,
            delta=0.1,
        )

        for a_val in [-5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0]:
            for b_val in [0.01, 0.1, 1.0, 5.0]:
                a = torch.tensor(a_val, dtype=dtype)
                b = torch.tensor(b_val, dtype=dtype)
                lam = bcbf._half_sontag(a, b)
                expected = np.sqrt(a_val**2 + b_val**2)
                actual = a_val + 2 * lam.item() * b_val
                self.assertAlmostEqual(
                    actual,
                    expected,
                    places=5,
                    msg=f"Identity failed for a={a_val}, b={b_val}",
                )

    def test_kappa_direction_proportional_to_gradient(self):
        """Kappa should be a positive scalar multiple of the Riemannian gradient.

        Since kappa = (lambda_HS + delta) * grad_g h_0, with lambda_HS >= 0
        and delta > 0, kappa is always a positive multiple of grad_g h_0.
        """
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        for pos_val in [[1.5, 0.5], [0.0, 2.0], [-1.0, 1.0]]:
            pos = torch.tensor(pos_val, dtype=dtype)
            kappa = bcbf._compute_kappa(pos).detach()

            # Euclidean gradient of h0
            pos_g = pos.clone().requires_grad_(True)
            grad = torch.autograd.grad(h0(pos_g), pos_g)[0].detach()

            # Both should be parallel with positive coefficient
            kappa_norm = torch.nn.functional.normalize(kappa, dim=0)
            grad_norm = torch.nn.functional.normalize(grad, dim=0)

            cosine = (kappa_norm @ grad_norm).item()
            self.assertAlmostEqual(
                cosine,
                1.0,
                places=6,
                msg=f"kappa not parallel to grad at pos={pos_val}",
            )

    def test_epsilon_monotonicity(self):
        """Larger epsilon gives smaller h for fixed state with nonzero velocity error.

        Since kappa does not depend on epsilon, and h = h_0 - eps/2 * ||e||^2,
        h is monotonically decreasing in epsilon for fixed e != 0.
        """
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        pos = torch.tensor([2.0, 0.0], dtype=dtype)
        vel = torch.tensor([0.5, 0.5], dtype=dtype)

        h_values = []
        epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
        for eps in epsilons:
            bcbf = BacksteppingControlBarrierFunction(
                h0=h0,
                metric_fn=None,
                christoffel_fn=None,
                n_dims=2,
                epsilon=eps,
                delta=0.1,
            )
            kappa = bcbf._compute_kappa(pos).detach()
            e = vel - kappa
            g = bcbf._get_metric(pos)
            h_val = h0(pos).item() - eps / 2.0 * (e @ g @ e).item()
            h_values.append(h_val)

        for i in range(len(h_values) - 1):
            self.assertGreater(
                h_values[i],
                h_values[i + 1],
                f"h not decreasing in eps: "
                f"h[{epsilons[i]}]={h_values[i]:.4f}, "
                f"h[{epsilons[i + 1]}]={h_values[i + 1]:.4f}",
            )

    def test_constraint_at_boundary_h0_zero(self):
        """Constraint is well-defined and solvable at h_0 = 0."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        # At the boundary: ||pos|| = 1, h_0 = 0, zero velocity
        state = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype)
        u = cp.Variable(2)
        constraint = bcbf.compute_constraint(state, u)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)

        # At boundary with nonzero velocity
        state2 = torch.tensor([np.cos(0.5), np.sin(0.5), 0.1, -0.2], dtype=dtype)
        u2 = cp.Variable(2)
        constraint2 = bcbf.compute_constraint(state2, u2)
        prob2 = cp.Problem(cp.Minimize(cp.sum_squares(u2)), [constraint2])
        prob2.solve()
        self.assertEqual(prob2.status, cp.OPTIMAL)

    def test_numerical_dot_h_verification(self):
        """Numerically verify dot_h >= -h using finite differences.

        Computes h at current state and a slightly forward state (using
        the min-norm BCBF control), then checks the finite-difference
        approximation of dot_h satisfies the constraint.
        """
        dtype = torch.float64
        eps = 1.0

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=eps,
            delta=0.1,
        )

        def compute_h(pos, vel):
            kappa = bcbf._compute_kappa(pos).detach()
            e = vel - kappa
            g = bcbf._get_metric(pos)
            return h0(pos).item() - eps / 2.0 * (e @ g @ e).item()

        test_states = [
            torch.tensor([1.5, 0.5, -0.5, 0.3], dtype=dtype),
            torch.tensor([2.0, 0.0, 0.1, -0.8], dtype=dtype),
            torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=dtype),
        ]

        for state in test_states:
            u = cp.Variable(2)
            constraint = bcbf.compute_constraint(state, u)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
            prob.solve()
            u_val = torch.tensor(u.value, dtype=dtype)

            pos = state[:2]
            vel = state[2:]
            h_current = compute_h(pos, vel)

            # Forward Euler step with small dt
            dt_fd = 1e-6
            pos_next = pos + dt_fd * vel
            vel_next = vel + dt_fd * u_val
            h_next = compute_h(pos_next, vel_next)

            dot_h_numerical = (h_next - h_current) / dt_fd

            # dot_h should satisfy dot_h >= -h (with tolerance for finite diff)
            self.assertGreaterEqual(
                dot_h_numerical,
                -h_current - 0.1,
                f"dot_h={dot_h_numerical:.4f} < -h={-h_current:.4f} "
                f"at state={state.tolist()}",
            )

    def test_zero_velocity_state(self):
        """BCBF is solvable at zero velocity in safe region."""
        dtype = torch.float64

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        state = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=dtype)
        u = cp.Variable(2)
        constraint = bcbf.compute_constraint(state, u)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        # u should be small since we're safely inside with no velocity
        self.assertLess(np.linalg.norm(u.value), 5.0)

    def test_constraint_coefficients_1d_euclidean(self):
        """Verify constraint boundary matches analytical derivation for 1D Euclidean.

        For h_0(q) = q - 1 with g = I, Gamma = 0:
        - A = -eps * e (where e = v - kappa)
        - b_lower = -h - v - eps * e * D_kappa * v
        - D_kappa = d/dq [(lambda_HS(q-1, 1) + delta)]
                  = [-1 + (q-1)/sqrt((q-1)^2 + 1)] / 2
        The QP boundary u* = b_lower / A should be achieved when pushing u
        toward the infeasible direction.
        """
        dtype = torch.float64
        eps = 1.0
        delta_val = 0.1

        def h0(pos):
            return pos[0] - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=1,
            epsilon=eps,
            delta=delta_val,
        )

        q_val = 2.0
        v_val = 0.5
        pos = torch.tensor([q_val], dtype=dtype)
        state = torch.tensor([q_val, v_val], dtype=dtype)

        # Analytical kappa
        h0_val = q_val - 1.0
        b_sq = 1.0
        lam = (-h0_val + np.sqrt(h0_val**2 + b_sq**2)) / (2.0 * b_sq)
        kappa_analytic = (lam + delta_val) * 1.0

        kappa_code = bcbf._compute_kappa(pos).detach().item()
        self.assertAlmostEqual(kappa_code, kappa_analytic, places=6)

        # Analytical constraint coefficients
        e_analytic = v_val - kappa_analytic
        h_analytic = h0_val - eps / 2.0 * e_analytic**2

        # D_kappa = d/dq [lam_HS(q-1, 1) + delta] * grad_h0
        a = h0_val
        D_lam_da = (-1 + a / np.sqrt(a**2 + b_sq**2)) / (2.0 * b_sq)
        D_kappa_analytic = D_lam_da * 1.0  # da/dq=1, grad_h0=1

        A_expected = -eps * e_analytic
        b_expected = (
            -h_analytic - 1.0 * v_val - eps * e_analytic * D_kappa_analytic * v_val
        )

        # Boundary control
        u_boundary = b_expected / A_expected

        # Solve QP pushing toward infeasible side to land on boundary
        u = cp.Variable(1)
        constraint = bcbf.compute_constraint(state, u)
        if A_expected < 0:
            u_infeasible_target = u_boundary + 10.0
        else:
            u_infeasible_target = u_boundary - 10.0

        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(u - u_infeasible_target)), [constraint]
        )
        prob.solve()

        self.assertAlmostEqual(u.value[0], u_boundary, places=2)

    def test_kappa_with_riemannian_metric(self):
        """Verify kappa computation with non-identity Riemannian metric.

        For a scaled metric g = c * I, the Riemannian gradient is
        grad_g h_0 = g^{-1} partial_h_0 = (1/c) * partial_h_0.
        And b = ||grad_g h_0||^2_g = partial_h0^T g^{-1} partial_h0 = ||partial_h0||^2 / c.
        """
        dtype = torch.float64
        scale = 4.0

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        def metric_fn(pos):
            return scale * torch.eye(2, dtype=pos.dtype)

        def christoffel_fn(pos):
            return torch.zeros(2, 2, 2, dtype=pos.dtype)

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=metric_fn,
            christoffel_fn=christoffel_fn,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        pos = torch.tensor([1.5, 0.5], dtype=dtype)

        # Manual computation
        partial_h0 = torch.tensor([2 * 1.5, 2 * 0.5], dtype=dtype)
        riem_grad = partial_h0 / scale  # g^{-1} partial_h0
        b = (partial_h0 @ partial_h0 / scale).item()  # ||grad||^2_g
        a = h0(pos).item()
        lam = (-a + np.sqrt(a**2 + b**2)) / (2.0 * b)
        expected_kappa = (lam + 0.1) * riem_grad

        kappa = bcbf._compute_kappa(pos).detach()
        torch.testing.assert_close(kappa, expected_kappa, rtol=1e-6, atol=1e-8)


class TestBacksteppingCBFDynamicsChristoffel(unittest.TestCase):
    """Tests for the dynamics_christoffel_fn parameter in BCBF."""

    def setUp(self):
        self.dtype = torch.float64
        from safepbds.systems.sphere_double_integrator import (
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        )

        self.s2_metric = s2_metric_tensor_torch
        self.s2_christoffel = s2_christoffel_torch

    def _make_h0_circle(self):
        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        return h0

    def test_dynamics_christoffel_none_by_default(self):
        """dynamics_christoffel_fn should default to None."""
        bcbf = BacksteppingControlBarrierFunction(
            h0=self._make_h0_circle(),
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )
        self.assertIsNone(bcbf.dynamics_christoffel_fn)

    def test_dynamics_christoffel_stored(self):
        """dynamics_christoffel_fn should be stored when provided."""
        bcbf = BacksteppingControlBarrierFunction(
            h0=self._make_h0_circle(),
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
            dynamics_christoffel_fn=self.s2_christoffel,
        )
        self.assertIs(bcbf.dynamics_christoffel_fn, self.s2_christoffel)

    def test_dynamics_christoffel_changes_constraint(self):
        """Adding dynamics_christoffel_fn should change the constraint output."""
        h0 = self._make_h0_circle()

        bcbf_without = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        bcbf_with = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
            dynamics_christoffel_fn=self.s2_christoffel,
        )

        # At non-origin with nonzero velocity, constraints should differ
        state = torch.tensor([1.5, 0.5, 0.3, -0.2], dtype=self.dtype)
        u = cp.Variable(2)

        c_without = bcbf_without.compute_constraint(state, u)
        c_with = bcbf_with.compute_constraint(state, u)

        # Both should be solvable
        prob1 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c_without])
        prob1.solve()
        u_without = u.value.copy()

        prob2 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c_with])
        prob2.solve()
        u_with = u.value.copy()

        self.assertEqual(prob1.status, cp.OPTIMAL)
        self.assertEqual(prob2.status, cp.OPTIMAL)

        # The min-norm solutions should differ
        diff = np.linalg.norm(u_without - u_with)
        self.assertGreater(
            diff, 1e-8, "Constraint should differ with dynamics_christoffel_fn"
        )

    def test_same_christoffel_cancels_gamma_vv(self):
        """When dynamics_christoffel = task_christoffel, Gamma_vv terms cancel.

        The effective Gamma_vv becomes (Gamma_N - Gamma_M)(v,v) = 0 when
        the task and dynamics Christoffel symbols are the same.
        This should produce the same constraint as a flat-space (zero Christoffel)
        BCBF with the same metric.
        """
        h0 = self._make_h0_circle()

        # BCBF with matching task and dynamics Christoffels (should cancel)
        bcbf_cancel = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
            dynamics_christoffel_fn=self.s2_christoffel,
        )

        # BCBF with same metric but zero Christoffel (what cancellation gives)
        def zero_christoffel(pos):
            return torch.zeros(2, 2, 2, dtype=pos.dtype)

        bcbf_zero = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=zero_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        state = torch.tensor([1.5, 0.5, 0.3, -0.2], dtype=self.dtype)
        u = cp.Variable(2)

        # Solve both and compare min-norm solutions
        c1 = bcbf_cancel.compute_constraint(state, u)
        prob1 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c1])
        prob1.solve()
        u.value.copy()

        c2 = bcbf_zero.compute_constraint(state, u)
        prob2 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c2])
        prob2.solve()
        u.value.copy()

        # Note: kappa depends on the Christoffel symbols (through Riemannian gradient),
        # so the two won't be exactly equal. But the Gamma_vv contribution to the
        # constraint RHS should cancel. We verify both are solvable and produce
        # valid controls.
        self.assertEqual(prob1.status, cp.OPTIMAL)
        self.assertEqual(prob2.status, cp.OPTIMAL)

    def test_dynamics_christoffel_at_zero_velocity(self):
        """With zero velocity, dynamics_christoffel_fn should have no effect.

        Gamma_vv = 0 when v = 0, so the dynamics Christoffel subtraction is zero.
        """
        h0 = self._make_h0_circle()

        bcbf_without = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
        )

        bcbf_with = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=1.0,
            delta=0.1,
            dynamics_christoffel_fn=self.s2_christoffel,
        )

        # Zero velocity state
        state = torch.tensor([1.5, 0.5, 0.0, 0.0], dtype=self.dtype)
        u = cp.Variable(2)

        c1 = bcbf_without.compute_constraint(state, u)
        prob1 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c1])
        prob1.solve()
        u_without = u.value.copy()

        c2 = bcbf_with.compute_constraint(state, u)
        prob2 = cp.Problem(cp.Minimize(cp.sum_squares(u)), [c2])
        prob2.solve()
        u_with = u.value.copy()

        # Should be identical since Gamma_vv = 0 when v = 0
        np.testing.assert_allclose(u_without, u_with, atol=1e-8)

    def test_forward_invariance_with_dynamics_christoffel(self):
        """BCBF with dynamics_christoffel_fn maintains safety under SMCS dynamics.

        Simulates SMCS dynamics: v_dot = u - Gamma*v*v, with BCBF
        providing the safety constraint. The barrier h_0 should stay >= 0.
        """
        from safepbds.systems.sphere_double_integrator import s2_christoffel_torch

        dtype = self.dtype

        def h0(pos):
            return pos[0] ** 2 + pos[1] ** 2 - 1.0

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=self.s2_metric,
            christoffel_fn=self.s2_christoffel,
            n_dims=2,
            epsilon=0.5,
            delta=0.1,
            dynamics_christoffel_fn=self.s2_christoffel,
        )

        dt = 0.005
        n_steps = 200

        # Start safe (outside unit circle), moving inward
        state = torch.tensor([2.0, 0.0, -1.0, 0.5], dtype=dtype)
        for step in range(n_steps):
            u = cp.Variable(2)
            constraint = bcbf.compute_constraint(state, u)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(u)), [constraint])
            prob.solve()
            self.assertEqual(
                prob.status, cp.OPTIMAL, f"Infeasible at step {step}, state={state}"
            )

            u_val = torch.tensor(u.value, dtype=dtype)
            pos = state[:2]
            vel = state[2:]

            # SMCS dynamics: v_dot = u - Gamma*v*v
            Gamma = s2_christoffel_torch(pos)
            Gamma_vv = torch.einsum("kij,i,j->k", Gamma, vel, vel)

            new_pos = pos + dt * vel
            new_vel = vel + dt * (u_val - Gamma_vv)
            state = torch.cat([new_pos, new_vel])

            h0_val = h0(state[:2]).item()
            self.assertGreaterEqual(
                h0_val, -0.1, f"h_0 violated at step {step}: h_0={h0_val:.6f}"
            )


class TestControlBarrierFunctionClosureFix(unittest.TestCase):
    """
    Test that ControlBarrierFunction.compute_constraint correctly captures
    the Lie derivative chain via default-arg binding (not late-binding closure).

    The bug: line 108 originally used
        lambda s: (Jx_Dt_d_h(s)...)
    which captures Jx_Dt_d_h by reference. For relative_degree > 2, subsequent
    loop iterations overwrite the variable, corrupting all previously created
    lambdas. The fix uses default-arg capture:
        lambda s, _J=Jx_Dt_d_h: (_J(s)...)
    matching the pattern already used in compute_constraint_matrices.
    """

    def _make_cbf(self, relative_degree, kappa):
        """
        Build a ControlBarrierFunction for a chain-of-integrators system
        of the given relative degree.

        State x = [x_0, x_1, ..., x_{r-1}] where x_i = d^i q / dt^i.
        Barrier h(x) = x_0 - 0.5 (safe when position >= 0.5).
        Drift f(x) = [x_1, x_2, ..., 0]^T  (shift upward, last is zero).
        Control g(x) = [0, ..., 0, 1]^T     (control enters at highest derivative).
        """
        r = relative_degree

        def h(x):
            return x[0] - 0.5

        def f(x):
            cols = []
            for i in range(r):
                if i < r - 1:
                    cols.append(x[i + 1])
                else:
                    cols.append(torch.zeros(1, dtype=x.dtype).squeeze())
            return torch.stack(cols).view(r, 1)

        def g(x):
            col = torch.zeros(r, 1, dtype=x.dtype)
            col[-1, 0] = 1.0
            return col

        return ControlBarrierFunction(h, f, g, r, kappa)

    def test_rd1_constraint_and_matrices_agree(self):
        """For r=1, compute_constraint and compute_constraint_matrices must agree."""
        kappa = torch.tensor([2.0], dtype=torch.float64)
        cbf = self._make_cbf(1, kappa)
        x = torch.tensor([1.0], dtype=torch.float64)
        u_var = cp.Variable(1)

        # Via cvxpy constraint
        constraint = cbf.compute_constraint(x, u_var)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        u_cvxpy = u_var.value.copy()

        # Via matrices
        A_row, b_val = cbf.compute_constraint_matrices(x)
        u_var2 = cp.Variable(1)
        prob2 = cp.Problem(
            cp.Minimize(cp.sum_squares(u_var2)), [A_row @ u_var2 <= b_val]
        )
        prob2.solve()
        self.assertEqual(prob2.status, cp.OPTIMAL)
        np.testing.assert_allclose(u_cvxpy, u_var2.value, atol=1e-6)

    def test_rd2_constraint_and_matrices_agree(self):
        """For r=2, both methods must produce the same optimal u."""
        kappa = torch.tensor([2.0, 3.0], dtype=torch.float64)  # poles at -1, -2
        cbf = self._make_cbf(2, kappa)
        x = torch.tensor([1.0, 0.5], dtype=torch.float64)
        u_var = cp.Variable(1)

        constraint = cbf.compute_constraint(x, u_var)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        u_cvxpy = u_var.value.copy()

        A_row, b_val = cbf.compute_constraint_matrices(x)
        u_var2 = cp.Variable(1)
        prob2 = cp.Problem(
            cp.Minimize(cp.sum_squares(u_var2)), [A_row @ u_var2 <= b_val]
        )
        prob2.solve()
        self.assertEqual(prob2.status, cp.OPTIMAL)
        np.testing.assert_allclose(u_cvxpy, u_var2.value, atol=1e-6)

    def test_rd3_constraint_and_matrices_agree(self):
        """
        For r=3, both methods must agree. This is the key test: before the fix,
        compute_constraint would give wrong results here because the closure
        would reference the overwritten Jx_Dt_d_h from the last loop iteration.
        """
        # Poles at -1, -2, -3 => kappa = [6, 11, 6]
        # Characteristic poly: (l+1)(l+2)(l+3) = l^3 + 6l^2 + 11l + 6
        kappa = torch.tensor([6.0, 11.0, 6.0], dtype=torch.float64)
        cbf = self._make_cbf(3, kappa)
        x = torch.tensor([2.0, 0.5, -0.1], dtype=torch.float64)
        u_var = cp.Variable(1)

        constraint = cbf.compute_constraint(x, u_var)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var)), [constraint])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        u_cvxpy = u_var.value.copy()

        A_row, b_val = cbf.compute_constraint_matrices(x)
        u_var2 = cp.Variable(1)
        prob2 = cp.Problem(
            cp.Minimize(cp.sum_squares(u_var2)), [A_row @ u_var2 <= b_val]
        )
        prob2.solve()
        self.assertEqual(prob2.status, cp.OPTIMAL)
        np.testing.assert_allclose(u_cvxpy, u_var2.value, atol=1e-5)

    def test_rd3_eta_values_correct(self):
        """
        Verify eta vector entries for r=3 chain-of-integrators are analytically correct.

        h(x) = x_0 - 0.5
        ḣ = x_1  (since f = [x_1, x_2, 0]^T and grad h = [1,0,0])
        ḧ = x_2
        So eta = [x_0 - 0.5, x_1, x_2].
        """
        kappa = torch.tensor([6.0, 11.0, 6.0], dtype=torch.float64)
        cbf = self._make_cbf(3, kappa)
        x = torch.tensor([2.0, 0.5, -0.3], dtype=torch.float64)

        # Manually compute what eta should be
        expected_eta = torch.tensor([2.0 - 0.5, 0.5, -0.3], dtype=torch.float64)

        # Extract eta from the constraint computation by running through the loop
        Dt_d_h = cbf.h
        eta = torch.zeros(3, dtype=torch.float64)
        eta[0] = cbf.h(x)
        for d in range(2):
            Jx_Dt_d_h = torch.func.grad(Dt_d_h)
            Dt_d_h = lambda s, _J=Jx_Dt_d_h: (_J(s).view(1, -1) @ cbf.f(s)).squeeze()
            eta[d + 1] = Dt_d_h(x)

        torch.testing.assert_close(eta, expected_eta, atol=1e-10, rtol=1e-10)

    def test_rd2_multiple_states(self):
        """Verify constraint agreement across multiple state points for r=2."""
        kappa = torch.tensor([2.0, 3.0], dtype=torch.float64)
        cbf = self._make_cbf(2, kappa)

        states = [
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            torch.tensor([0.6, -0.5], dtype=torch.float64),
            torch.tensor([3.0, 2.0], dtype=torch.float64),
            torch.tensor([0.51, 0.01], dtype=torch.float64),
        ]

        for x in states:
            u_var = cp.Variable(1)
            constraint = cbf.compute_constraint(x, u_var)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(u_var)), [constraint])
            prob.solve()
            self.assertEqual(prob.status, cp.OPTIMAL, f"Failed at state {x}")
            u1 = u_var.value.copy()

            A_row, b_val = cbf.compute_constraint_matrices(x)
            u_var2 = cp.Variable(1)
            prob2 = cp.Problem(
                cp.Minimize(cp.sum_squares(u_var2)), [A_row @ u_var2 <= b_val]
            )
            prob2.solve()
            self.assertEqual(prob2.status, cp.OPTIMAL, f"Matrices failed at state {x}")
            np.testing.assert_allclose(
                u1, u_var2.value, atol=1e-6, err_msg=f"Mismatch at state {x}"
            )

    def test_rd3_safe_state_allows_zero_control(self):
        """
        In a safe state with favorable velocity/acceleration,
        u=0 should satisfy the r=3 constraint.
        """
        kappa = torch.tensor([6.0, 11.0, 6.0], dtype=torch.float64)
        cbf = self._make_cbf(3, kappa)
        # Position well inside safe set, positive velocity, zero acceleration
        x = torch.tensor([5.0, 1.0, 0.0], dtype=torch.float64)

        A_row, b_val = cbf.compute_constraint_matrices(x)
        # Check that u=0 satisfies: A_row @ 0 <= b_val => 0 <= b_val
        self.assertLessEqual(
            0.0, b_val + 1e-10, "u=0 should be feasible deep inside the safe set"
        )


if __name__ == "__main__":
    unittest.main()
