from typing import Callable
import torch
import numpy as np
import cvxpy as cp


class ControlLyapunovFunction:
    """
    Control Lyapunov functions of the form
    V([x,ẋ])
    Vdot <= -gamma * V
    for control affine dynamics
    ẋ = f(x) + g(x) * u
    """

    def __init__(
        self, V: Callable, f: Callable, g: Callable, gamma: float, tol: float = 0.0
    ):
        self.V = V
        self.f = f
        self.g = g
        self.gamma = gamma
        self.tol = tol

    def compute_Vdot(self, x: torch.Tensor, u: cp.Expression) -> float:
        """
        Compute the Lie derivative LfV, LgV⋅u, which are ∇V⋅f and ∇V⋅g⋅u
        """
        JxV = torch.autograd.functional.jacobian(self.V, x.view(-1), vectorize=True)
        LfV = (JxV.T @ self.f(x)).detach().cpu().numpy()
        LgVu = (JxV.T @ self.g(x)).detach().cpu().numpy() @ u
        return LfV + LgVu

    def compute_constraint(
        self,
        x: torch.Tensor,
        u: cp.Expression,
    ):
        """
        Compute the CLF constraint
        V̇(x) = LfV + LgV⋅u <= -gamma * V(x)
        """
        return (
            self.compute_Vdot(x, u)
            <= -self.gamma * self.V(x).cpu().detach().numpy() + self.tol
        )


class ControlBarrierFunction:
    """
    Exponential control barrier functions of the form h([x,ẋ]):ℝᵏ→ℝ
    for control affine dynamics ẋ = f(x) + g(x) * u
    where h≥0 denotes the safe set. As defined in Sec.4A of Ames 2019.
    For a relative degree of r, let
    h⁽ʳ⁾(x) = L⁽ʳ⁾f h(x) + Lg L⁽ʳ⁻¹⁾f h(x) u, and
    η = [h(x) ḣ(x) ... h⁽ʳ⁻¹⁾(x)] = [h Lfh Lf²h ... Lf⁽ʳ⁻¹⁾h].
    The last equality is due to the fact that Lg L⁽ʳ⁻ᵏ⁾f h(x) = 0 for all k > 1.
    in a relative degree r system. The exponential CBF satisfies
    L⁽ʳ⁾f h(x) + Lg L⁽ʳ⁻¹⁾f h(x) u ≥ -κη(x)
    where u is the control input to be determined.
    """

    def __init__(
        self, h: Callable, f: Callable, g: Callable, relative_degree: int, Kappa: float
    ):
        self.h = h
        self.f = f
        self.g = g
        self.relative_degree = relative_degree
        self.Kappa = Kappa.view(1, -1)
        assert self.Kappa.shape[1] == self.relative_degree

        # Check Theorem 8 condition from Ames 2019: F - GKα must have all negative real poles
        # Construct F (companion matrix) and G for the linear system in controllable canonical form
        F = np.zeros((self.relative_degree, self.relative_degree))
        F[:-1, 1:] = np.eye(self.relative_degree - 1)  # 1s on the superdiagonal
        G = np.zeros((self.relative_degree, 1))
        G[-1, 0] = 1.0
        # Compute eigenvalues of F - G @ Kappa
        Kappa_np = self.Kappa.detach().cpu().numpy()
        closed_loop = F - G @ Kappa_np
        eigenvalues = np.linalg.eigvals(closed_loop)
        # Check all eigenvalues are real (imaginary part is zero)
        assert np.allclose(eigenvalues.imag, 0, atol=1e-8), (
            f"Invalid CBF Kappa: F - GKα must have all real eigenvalues. "
            f"Got eigenvalues: {eigenvalues}"
        )
        # Check all eigenvalues are negative
        assert np.all(eigenvalues.real < 0), (
            f"Invalid CBF Kappa: F - GKα must have all negative eigenvalues. "
            f"Got eigenvalues: {eigenvalues.real}"
        )

    def compute_constraint(self, x: torch.Tensor, u: cp.Expression) -> cp.Expression:
        """
        Compute the CBF constraint
        """
        Dt_d_h = self.h
        eta = torch.zeros(self.relative_degree).type(x.dtype)
        eta[0] = self.h(x)
        for d in range(self.relative_degree - 1):
            """
            The Lie derivatives of Lp q(x) is given by ∇q⋅p
            """
            # Note that since Dt_d_h is a scalar, the jacobian is a row vector
            Jx_Dt_d_h = torch.func.grad(Dt_d_h)
            # This function should return a scalar
            Dt_d_h = lambda s, _J=Jx_Dt_d_h: (_J(s).view(1, -1) @ self.f(s)).squeeze()
            # A relative degree of r system satisfies Lg L⁽ʳ⁻ᵏ⁾f h(x) = 0 for all k > 1,
            # so  Lf⁽ʳ⁻ᵏ⁾h = h⁽ʳ⁻ᵏ⁾(x) for all k > 1.
            eta[d + 1] = Dt_d_h(x)
        # By the end of the loop, d=r-1 derivatives have been computed
        # Note that Lf⁽ʳ⁻ᵏ⁾h = h⁽ʳ⁻ᵏ⁾(x) for all k > 1.
        Jx_Dt_r_h = torch.atleast_2d(
            torch.autograd.functional.jacobian(Dt_d_h, x)
        ).view(1, -1)
        # Note that these are always scalars
        Lf_r_h = (Jx_Dt_r_h @ self.f(x)).detach().cpu()
        LgLf_rsub1_h = (Jx_Dt_r_h @ self.g(x)).detach().cpu()
        # L⁽ʳ⁾f h(x) + Lg L⁽ʳ⁻¹⁾f h(x) u ≥ -κη(x)
        return Lf_r_h + LgLf_rsub1_h @ u >= (-self.Kappa @ eta).detach().cpu().numpy()

    def compute_constraint_matrices(self, x: torch.Tensor):
        """
        Compute numeric constraint matrices for direct QP solvers.

        The CBF constraint is: LgLf^{r-1}h @ u >= -Kappa @ eta - Lf^r h
        In standard form (A_ub @ u <= b_ub): -LgLf^{r-1}h @ u <= Kappa @ eta + Lf^r h

        Args:
            x: State [position; velocity] tensor.

        Returns:
            (A_row, b_val): A_row is (1, n_u) numpy array, b_val is scalar.
                Constraint: A_row @ u <= b_val
        """
        Dt_d_h = self.h
        eta = torch.zeros(self.relative_degree).type(x.dtype)
        eta[0] = self.h(x)
        for d in range(self.relative_degree - 1):
            Jx_Dt_d_h = torch.func.grad(Dt_d_h)
            Dt_d_h = lambda s, _J=Jx_Dt_d_h: (_J(s).view(1, -1) @ self.f(s)).squeeze()
            eta[d + 1] = Dt_d_h(x)
        Jx_Dt_r_h = torch.atleast_2d(
            torch.autograd.functional.jacobian(Dt_d_h, x)
        ).view(1, -1)
        Lf_r_h = (Jx_Dt_r_h @ self.f(x)).detach().cpu().numpy().item()
        LgLf_rsub1_h = (Jx_Dt_r_h @ self.g(x)).detach().cpu().numpy().flatten()
        kappa_eta = (-self.Kappa @ eta).detach().cpu().numpy().item()

        # Constraint: LgLf @ u >= kappa_eta - Lf_r_h
        # Standard form: -LgLf @ u <= -(kappa_eta - Lf_r_h)
        A_row = -LgLf_rsub1_h.reshape(1, -1)
        b_val = -(kappa_eta - Lf_r_h)
        return A_row, b_val


class BacksteppingControlBarrierFunction:
    """
    Backstepping Control Barrier Function (BCBF) from de2025bundles (Lemma 3).

    Given a position barrier h_0(q) >= 0, constructs the BCBF:
        h(q, v) = h_0(q) - eps/2 * ||v - kappa(q)||^2_g

    where kappa is the safe velocity field computed via the half-Sontag formula
    with kappa_d = 0:
        kappa(q) = (lambda_HS(h_0(q), b(q)) + delta) * grad_g h_0

    The constraint (linear in acceleration u):
        dot_h >= -alpha * h

    where alpha > 0 is a class-K function gain (alpha=1 is the standard BCBF).

    which expands to:
        -eps * (g @ e)^T @ u >= -(h_0 - eps/2*||e||^2_g) - grad_h0@v
            + eps*(g@e)^T@Gamma_vv - eps*(g@e)^T@(D_kappa@v + Gamma_kappa_v)

    where e = v - kappa(q) is the velocity error, g is the metric tensor,
    and Gamma are the Christoffel symbols.
    """

    def __init__(
        self,
        h0: Callable,
        metric_fn: Callable,
        christoffel_fn: Callable,
        n_dims: int,
        epsilon: float,
        delta: float,
        dynamics_christoffel_fn: Callable = None,
        alpha: float = 1.0,
    ):
        """
        Args:
            h0: Position barrier function h0(pos) -> scalar (torch differentiable).
                Must take position only (not full state).
            metric_fn: Metric tensor function g(pos) -> (n,n) matrix.
                None for Euclidean (identity).
            christoffel_fn: Christoffel symbols Gamma(pos) -> (n,n,n) tensor.
                Result[k,i,j] = Gamma^k_{ij}. None for flat (zeros).
            n_dims: Dimension of the position space.
            epsilon: Velocity error gain (> 0).
            delta: Positive constant in the half-Sontag formula.
            dynamics_christoffel_fn: Christoffel symbols of the configuration
                manifold dynamics Gamma_M(pos) -> (n,n,n). None for Euclidean
                dynamics (v_dot = u). When set, SMCS dynamics are assumed
                (v_dot = u - Gamma_M v v), and the Gamma(v,v) term in the
                constraint becomes (Gamma_N - Gamma_M)(v,v).
            alpha: Class-K function gain for the BCBF constraint
                dot_h >= -alpha * h. alpha=1.0 is the standard BCBF.
        """
        self.h0 = h0
        self.metric_fn = metric_fn
        self.christoffel_fn = christoffel_fn
        self.n_dims = n_dims
        self.epsilon = epsilon
        self.delta = delta
        self.dynamics_christoffel_fn = dynamics_christoffel_fn
        self.alpha = alpha

    def _get_metric(self, pos: torch.Tensor) -> torch.Tensor:
        if self.metric_fn is not None:
            return self.metric_fn(pos)
        return torch.eye(self.n_dims, dtype=pos.dtype)

    def _get_christoffel(self, pos: torch.Tensor) -> torch.Tensor:
        if self.christoffel_fn is not None:
            return self.christoffel_fn(pos)
        return torch.zeros(self.n_dims, self.n_dims, self.n_dims, dtype=pos.dtype)

    def _half_sontag(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Half-Sontag universal formula: lambda_HS(a, b)."""
        b_safe = b + 1e-12
        return (-a + torch.sqrt(a * a + b * b + 1e-24)) / (2.0 * b_safe)

    def _compute_kappa(self, pos: torch.Tensor) -> torch.Tensor:
        """
        Compute safe velocity field using half-Sontag formula with kappa_d = 0.

        kappa(q) = (lambda_HS(h_0(q), ||grad_g h_0||^2_g) + delta) * grad_g h_0
        """
        # Gradient of h0
        grad_h0 = torch.func.grad(self.h0)(pos)

        # Metric quantities
        g = self._get_metric(pos)
        g_inv = torch.linalg.inv(g)

        # Riemannian gradient: grad_g h_0 = g^{-1} @ partial h_0
        riem_grad = g_inv @ grad_h0

        # b = ||grad_g h_0||^2_g = partial_h0^T @ g^{-1} @ partial_h0
        b = grad_h0 @ g_inv @ grad_h0

        # a = alpha(h_0(q)) + <grad h_0, kappa_d>  (with kappa_d = 0)
        # The class-K function alpha used here must match the one in the
        # BCBF constraint dot_h >= -alpha(h). For linear alpha(h) = alpha * h:
        a = self.alpha * self.h0(pos)

        # Half-Sontag formula
        lam_HS = self._half_sontag(a, b)

        return (lam_HS + self.delta) * riem_grad

    def compute_constraint(
        self, state: torch.Tensor, u: cp.Expression
    ) -> cp.Expression:
        """
        Compute the BCBF constraint.

        The constraint is linear in the acceleration u:
            A^T @ u >= b  (or equivalently, A^T @ u <= b_upper depending on sign)

        Args:
            state: [pos; vel] torch tensor (2*n_dims,).
                Matches CLFCBFTask interface (pbds_task.py:1942).
            u: Acceleration cvxpy expression (n_dims,).

        Returns:
            cvxpy constraint.
        """
        pos = state[: self.n_dims].detach()
        vel = state[self.n_dims :].detach()

        # h_0 value and gradient
        pos_g = pos.clone().requires_grad_(True)
        h0_val = self.h0(pos_g)
        grad_h0 = torch.autograd.grad(h0_val, pos_g)[0].detach()
        h0_val = h0_val.detach()

        # Metric and Christoffel symbols
        g = self._get_metric(pos)
        Gamma = self._get_christoffel(pos)

        # Safe velocity field and velocity error
        kappa = self._compute_kappa(pos).detach()
        e = vel - kappa

        # g @ e (lowered-index velocity error)
        g_e = g @ e

        # Gamma_N(v,v)^k = Gamma^k_{ij} v^i v^j  (task manifold Christoffel)
        Gamma_vv = torch.einsum("kij,i,j->k", Gamma, vel, vel)

        # For SMCS dynamics (v_dot = u - Gamma_M v v), the effective Gamma(v,v)
        # in the constraint becomes (Gamma_N - Gamma_M)(v,v). When Gamma_N = Gamma_M
        # (task manifold = config manifold with same metric), the terms cancel.
        if self.dynamics_christoffel_fn is not None:
            dyn_Gamma = self.dynamics_christoffel_fn(pos)
            dyn_Gamma_vv = torch.einsum("kij,i,j->k", dyn_Gamma, vel, vel)
            Gamma_vv = Gamma_vv - dyn_Gamma_vv

        # Gamma(kappa,v)^k = Gamma^k_{ij} kappa^i v^j
        Gamma_kappa_v = torch.einsum("kij,i,j->k", Gamma, kappa, vel)

        # D_kappa: Jacobian of kappa w.r.t. position
        D_kappa = torch.autograd.functional.jacobian(self._compute_kappa, pos)
        D_kappa_v = D_kappa @ vel

        # Assemble constraint: -eps*(g@e)^T @ u >= b_lower
        # where b_lower collects all drift and RHS terms
        #
        # From dot_h >= -h:
        #   grad_h0@v - eps*(g@e)^T@(u + Gamma_vv) + eps*(g@e)^T@(D_kappa@v + Gamma_kappa_v) >= -(h0 - eps/2*||e||^2_g)
        #
        # Rearranging:
        #   -eps*(g@e)^T @ u >= -(h0 - eps/2*||e||^2_g) - grad_h0@v + eps*(g@e)^T@Gamma_vv - eps*(g@e)^T@(D_kappa@v + Gamma_kappa_v)

        # Velocity-error norm squared in metric
        e_norm_sq_g = (e @ g @ e).item()

        # Full BCBF value
        h_full = h0_val.item() - self.epsilon / 2.0 * e_norm_sq_g

        # Control coefficient (LHS)
        A = (-self.epsilon * g_e).detach().cpu().numpy().reshape(1, -1)

        # RHS scalar: dot_h >= -alpha * h
        b_lower = (
            -self.alpha * h_full
            - (grad_h0 @ vel).item()
            + self.epsilon * (g_e @ Gamma_vv).item()
            - self.epsilon * (g_e @ (D_kappa_v + Gamma_kappa_v)).item()
        )

        return A @ u >= b_lower

    def compute_constraint_matrices(self, state: torch.Tensor):
        """
        Compute numeric constraint matrices for direct QP solvers.

        Constraint: A @ u >= b_lower
        Standard form: -A @ u <= -b_lower

        Returns:
            (A_row, b_val): A_row is (1, n_dims), b_val is scalar.
                Constraint: A_row @ u <= b_val (standard form).
        """
        pos = state[: self.n_dims].detach()
        vel = state[self.n_dims :].detach()

        pos_g = pos.clone().requires_grad_(True)
        h0_val = self.h0(pos_g)
        grad_h0 = torch.autograd.grad(h0_val, pos_g)[0].detach()
        h0_val = h0_val.detach()

        g = self._get_metric(pos)
        Gamma = self._get_christoffel(pos)
        kappa = self._compute_kappa(pos).detach()
        e = vel - kappa
        g_e = g @ e
        Gamma_vv = torch.einsum("kij,i,j->k", Gamma, vel, vel)

        if self.dynamics_christoffel_fn is not None:
            dyn_Gamma = self.dynamics_christoffel_fn(pos)
            dyn_Gamma_vv = torch.einsum("kij,i,j->k", dyn_Gamma, vel, vel)
            Gamma_vv = Gamma_vv - dyn_Gamma_vv

        Gamma_kappa_v = torch.einsum("kij,i,j->k", Gamma, kappa, vel)
        D_kappa = torch.autograd.functional.jacobian(self._compute_kappa, pos)
        D_kappa_v = D_kappa @ vel

        e_norm_sq_g = (e @ g @ e).item()
        h_full = h0_val.item() - self.epsilon / 2.0 * e_norm_sq_g

        # A @ u >= b_lower  =>  -A @ u <= -b_lower
        A_coeff = (-self.epsilon * g_e).detach().cpu().numpy().reshape(1, -1)
        b_lower = (
            -self.alpha * h_full
            - (grad_h0 @ vel).item()
            + self.epsilon * (g_e @ Gamma_vv).item()
            - self.epsilon * (g_e @ (D_kappa_v + Gamma_kappa_v)).item()
        )

        return -A_coeff, -b_lower


class SO3StabilizationController:
    """
    Controller for stabilizing a rigid body in SO(3) as described in Equation (22) of
    Rigid-Body Attitude Control (Chaturvedi et al. 2011)
    https://ieeexplore.ieee.org/document/5766283

    The controller takes in a desired rotation matrix Rd, the current rotation matrix R,
    and computes the control input u to match R to Rd.
    The controller is given by
    u = -Kp * Ωₐ - Kv * ω
    where Ωₐ = Σᵢ aᵢeᵢ×(RdᵀReᵢ)
    """

    def __init__(self, Kp: np.ndarray, Kv: np.ndarray, a: np.ndarray):
        """
        Kp: 3x3
        Kv: 3x3
        a: 3 vector
        """
        # Check the dimensions and positive-definiteness of Kp and Kv
        assert Kp.shape == (3, 3)
        assert Kv.shape == (3, 3)
        assert a.shape == (3,)
        assert np.all(np.linalg.eigvals(Kp) > 0)
        assert np.all(np.linalg.eigvals(Kv) > 0)
        self.Kp = Kp
        self.Kv = Kv
        self.a = a

    def _compute_Omega_a(self, R: np.ndarray, Rd: np.ndarray) -> np.ndarray:
        """
        Compute Ωₐ for the given R and Rd.
        """
        Omega_a = np.zeros(3)
        RdTR = Rd.T @ R
        for i in range(3):
            ei = np.zeros(3)
            ei[i] = 1
            Omega_a += np.cross(
                (self.a[i] * ei),
                RdTR @ ei,
            )
        return Omega_a.reshape(3, 1)

    def compute_control(
        self, R: np.ndarray, omega: np.ndarray, Rd: np.ndarray
    ) -> np.ndarray:
        """
        Compute the control input u to match R to Rd.
        R: 3x3 orientation matrix
        omega: 3x1 angular velocity vector
        u: 3x1 control input
        """
        assert omega.shape == (3, 1)
        assert R.shape == (3, 3)
        Omega_a = self._compute_Omega_a(R, Rd)
        u = -self.Kp @ Omega_a - self.Kv @ omega
        return u.reshape(3, 1)
