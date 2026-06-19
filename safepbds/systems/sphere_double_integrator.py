"""
S^n Double Integrator System with Chart-Coordinate RK45 Integration

This system implements a double integrator constrained to S^n (unit sphere),
following the integration scheme from PBDS.jl. State is maintained in
stereographic chart coordinates (R^n), and integration is performed
directly in chart space using torchdiffeq's Dormand-Prince (dopri5) solver.

The chart_type parameter determines which stereographic chart is used:
- STEREO_NORTH: Always use north pole chart
- STEREO_SOUTH: Always use south pole chart
- SWITCHING: Switch charts based on position (south when z < 0)

The PBDS tasks are defined in the embedding space R^{n+1}, with an
EMBEDDING_SPACE intermediate manifold handling the chart-to-embedding
conversion. This matches the PBDS.jl pattern where tasks use EmbRep
but integration uses ChartRep.

Geometric consistency: trajectories with different chart choices should
match because the underlying dynamics are coordinate-independent.
"""

import torch
import numpy as np
import enum
from typing import Tuple, Optional, List, Callable
from torchdiffeq import odeint
from .base_system import BaseSystem


class S2ManifoldType(enum.Enum):
    """Manifold types for S^2 double integrator"""

    SIGMA_SPACE = "sigma_space"  # R^n chart coordinates (stereographic)
    EMBEDDING_SPACE = "embedding_space"  # R^{n+1} embedding of S^n


class ChartType(enum.Enum):
    """Stereographic projection chart types"""

    STEREO_NORTH = "stereo_north"  # Project from north pole
    STEREO_SOUTH = "stereo_south"  # Project from south pole
    SWITCHING = "switching"  # Switch charts based on last coordinate


class DynamicsType(enum.Enum):
    """Dynamics model for the double integrator on S^2.

    EUCLIDEAN: Treats chart coordinates as flat R^2.
        ODE: dp/dt = v, dv/dt = u  (u = QP output)
        The QP output u is the coordinate acceleration directly.

    SMCS: Simple Mechanical Control System dynamics with Christoffel symbols
        of the round metric on S^2 (equation 74 of the TRO paper).
        ODE: dp/dt = v, dv/dt = u - Gamma^k_{ij} v^i v^j
        The QP output u is the control acceleration; the Christoffel terms
        capture the geodesic drift of the curved configuration manifold.
        When u=0, free motion follows geodesics (great circles).
    """

    EUCLIDEAN = "euclidean"
    SMCS = "smcs"


# ==================== S^2 Riemannian Geometry (Torch) ====================
# These functions compute the metric tensor, inverse metric, and Christoffel
# symbols for S^2 in stereographic chart coordinates. The formulas are the
# same for both north and south pole charts (only the coordinate values differ).
# The metric is conformal: g_ij = lambda^2 * delta_ij, lambda = 2/(1+||u||^2).


def s2_metric_tensor_torch(uv: torch.Tensor) -> torch.Tensor:
    """Metric tensor g_ij = lambda^2 * I_2 for S^2 stereographic coordinates."""
    uv = uv.flatten()
    r2 = uv[0] ** 2 + uv[1] ** 2
    lam = 2.0 / (1.0 + r2)
    return (lam**2) * torch.eye(2, dtype=uv.dtype)


def s2_inverse_metric_torch(uv: torch.Tensor) -> torch.Tensor:
    """Inverse metric g^{ij} = (1/lambda^2) * I_2."""
    uv = uv.flatten()
    r2 = uv[0] ** 2 + uv[1] ** 2
    lam = 2.0 / (1.0 + r2)
    return (1.0 / lam**2) * torch.eye(2, dtype=uv.dtype)


def s2_christoffel_torch(uv: torch.Tensor) -> torch.Tensor:
    """
    Christoffel symbols Gamma^k_{ij} for conformal metric g = lambda^2 * I.

    Gamma^k_{ij} = (1/lambda)(delta^k_i d_j(lambda) + delta^k_j d_i(lambda)
                               - delta_{ij} g^{kl} d_l(lambda))

    Returns: (2,2,2) tensor where result[k,i,j] = Gamma^k_{ij}
    """
    uv = uv.flatten()
    r2 = uv[0] ** 2 + uv[1] ** 2
    lam = 2.0 / (1.0 + r2)
    # Partial derivative of lambda: d(lambda)/d(uv) = -lambda^2 * uv
    dlam = -(lam**2) * uv

    # Christoffel for conformal metric g = lambda^2 * delta:
    # Gamma^k_{ij} = (1/lambda)(delta_{ki} dlam_j + delta_{kj} dlam_i - delta_{ij} dlam_k)
    # This matches the paper formula: -2/(1+||y||^2) * (y_i d_{jk} + y_j d_{ik} - y_k d_{ij})
    Gamma = torch.zeros(2, 2, 2, dtype=uv.dtype)
    for k in range(2):
        for i in range(2):
            for j in range(2):
                term1 = float(k == i) * dlam[j]
                term2 = float(k == j) * dlam[i]
                term3 = float(i == j) * dlam[k]
                Gamma[k, i, j] = (1.0 / lam) * (term1 + term2 - term3)
    return Gamma


class S2DoubleIntegrator(BaseSystem):
    """
    Double integrator on S^2 with RK45 integration in chart coordinates.

    Following PBDS.jl (trajectory.jl), the system integrates in stereographic
    chart coordinates (R^2), not in the embedding space. This avoids projection
    artifacts and gives proper Runge-Kutta integration on the manifold.

    Uses torchdiffeq's adaptive Dormand-Prince (dopri5) solver for integration.

    The integration loop (matching PBDS.jl propagate_tasks with EmbRep):
    1. Compute acceleration in chart coords via PBDS
    2. RK45 step in chart coords (no projection needed)
    3. Chart transition if needed (switching mode)
    4. Convert to embedding for output

    Chart coordinates: p in R^2 (stereographic projection)
    Chart velocity: v in R^2
    """

    def __init__(
        self,
        dt: float,
        chart_type: ChartType = ChartType.STEREO_SOUTH,
        goal_emb: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float64,
        integrator: str = "rk4",
        dynamics_type: DynamicsType = DynamicsType.EUCLIDEAN,
    ):
        self.dt = dt
        self.chart_type = chart_type
        self.dtype = dtype
        self.integrator = integrator
        self.dynamics_type = dynamics_type

        # Goal point (in embedding space R^3, normalized to S^2)
        if goal_emb is None:
            goal_emb = torch.tensor([1.0, -1.0, -1.0], dtype=dtype)
        self.goal_emb = goal_emb / torch.norm(goal_emb)

        # State in chart coordinates (R^2)
        self.p: Optional[torch.Tensor] = None  # Chart position
        self.v: Optional[torch.Tensor] = None  # Chart velocity

        # Current active chart
        self._current_chart = self._default_chart()

    def _default_chart(self) -> ChartType:
        """Get the default chart based on chart_type setting."""
        if self.chart_type == ChartType.STEREO_SOUTH:
            return ChartType.STEREO_SOUTH
        elif self.chart_type == ChartType.STEREO_NORTH:
            return ChartType.STEREO_NORTH
        else:  # SWITCHING - default to north
            return ChartType.STEREO_NORTH

    # ==================== Sphere Utilities ====================

    @staticmethod
    def normalize_to_sphere(x: torch.Tensor) -> torch.Tensor:
        """Project a point onto the unit sphere by normalizing."""
        return x / torch.norm(x)

    @staticmethod
    def project_to_tangent(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Project velocity v onto the tangent space T_x S^2."""
        return v - torch.dot(v, x) * x

    # ==================== Chart Maps ====================

    @staticmethod
    def emb_to_chart_south(x_emb: torch.Tensor) -> torch.Tensor:
        """
        S^2 embedding (x,y,z) -> South pole stereographic chart (u,v).
        Chart coordinates: (u, v) = (x, y) / (1 + z)
        """
        return x_emb[:2] / (1 + x_emb[2])

    @staticmethod
    def emb_to_chart_north(x_emb: torch.Tensor) -> torch.Tensor:
        """
        S^2 embedding (x,y,z) -> North pole stereographic chart (u,v).
        Chart coordinates: (u, v) = (x, y) / (1 - z)
        """
        return x_emb[:2] / (1 - x_emb[2])

    @staticmethod
    def chart_south_to_emb(p: torch.Tensor) -> torch.Tensor:
        """South pole stereographic chart (u,v) -> S^2 embedding (x,y,z)."""
        u, v = p[0], p[1]
        den = 1 + u**2 + v**2
        return torch.stack(
            [
                2 * u / den,
                2 * v / den,
                (2 - den) / den,
            ]
        )

    @staticmethod
    def chart_north_to_emb(p: torch.Tensor) -> torch.Tensor:
        """North pole stereographic chart (u,v) -> S^2 embedding (x,y,z)."""
        u, v = p[0], p[1]
        den = 1 + u**2 + v**2
        return torch.stack(
            [
                2 * u / den,
                2 * v / den,
                (den - 2) / den,
            ]
        )

    @staticmethod
    def chart_transition_south_to_north(p: torch.Tensor) -> torch.Tensor:
        """Transition south -> north: p_north = p_south / ||p_south||^2"""
        return p / torch.sum(p**2)

    @staticmethod
    def chart_transition_north_to_south(p: torch.Tensor) -> torch.Tensor:
        """Transition north -> south: p_south = p_north / ||p_north||^2"""
        return p / torch.sum(p**2)

    # ==================== Dispatched Chart Functions ====================

    def _chart_to_emb(
        self, p: torch.Tensor, chart: Optional[ChartType] = None
    ) -> torch.Tensor:
        """Convert chart coords to embedding, using specified or current chart."""
        if chart is None:
            chart = self._current_chart
        if chart == ChartType.STEREO_SOUTH:
            return self.chart_south_to_emb(p)
        else:
            return self.chart_north_to_emb(p)

    def _emb_to_chart(
        self, x_emb: torch.Tensor, chart: Optional[ChartType] = None
    ) -> torch.Tensor:
        """Convert embedding coords to chart, using specified or current chart."""
        if chart is None:
            chart = self._current_chart
        if chart == ChartType.STEREO_SOUTH:
            return self.emb_to_chart_south(x_emb)
        else:
            return self.emb_to_chart_north(x_emb)

    def choose_chart(self, x_emb: torch.Tensor) -> ChartType:
        """Choose chart based on embedding position and chart_type setting.

        STEREO_SOUTH projects from the south pole, so it has a singularity
        at z=-1 and is well-conditioned near the north pole.
        STEREO_NORTH projects from the north pole, so it has a singularity
        at z=1 and is well-conditioned near the south pole.

        When switching, pick the chart that is well-conditioned at the
        current position: use STEREO_NORTH when z < 0 (near south pole),
        use STEREO_SOUTH when z >= 0 (near north pole).
        """
        if self.chart_type == ChartType.STEREO_SOUTH:
            return ChartType.STEREO_SOUTH
        elif self.chart_type == ChartType.STEREO_NORTH:
            return ChartType.STEREO_NORTH
        else:  # SWITCHING
            if x_emb[2] < 0:
                return ChartType.STEREO_NORTH
            else:
                return ChartType.STEREO_SOUTH

    def choose_chart_from_chart(self, p: torch.Tensor) -> ChartType:
        """Choose chart from chart coordinates (via embedding)."""
        with torch.no_grad():
            x_emb = self._chart_to_emb(p)
        return self.choose_chart(x_emb)

    # ==================== Differential Maps ====================

    def chart_to_emb_differential(
        self,
        p: torch.Tensor,
        v_chart: torch.Tensor,
        chart: Optional[ChartType] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert chart state to embedding state using Jacobian.
        (p, v) in chart R^2 -> (x_emb, v_emb) in embedding R^3.

        v_emb = D(chart_to_emb)(p) @ v_chart
        """
        if chart is None:
            chart = self._current_chart
        x_emb = self._chart_to_emb(p, chart)
        J = torch.autograd.functional.jacobian(
            lambda pp: self._chart_to_emb(pp, chart), p
        )
        v_emb = J @ v_chart
        return x_emb.detach(), v_emb.detach()

    def emb_to_chart_differential(
        self,
        x_emb: torch.Tensor,
        v_emb: torch.Tensor,
        chart: Optional[ChartType] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert embedding state to chart state using Jacobian.
        (x_emb, v_emb) in embedding R^3 -> (p, v) in chart R^2.

        v_chart = D(emb_to_chart)(x_emb) @ v_emb
        """
        if chart is None:
            chart = self._current_chart
        p = self._emb_to_chart(x_emb, chart)
        J = torch.autograd.functional.jacobian(
            lambda xe: self._emb_to_chart(xe, chart), x_emb
        )
        v_chart = J @ v_emb
        return p.detach(), v_chart.detach()

    def chart_transition_differential(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        old_chart: ChartType,
        new_chart: ChartType,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Chart transition with velocity transformation.
        (p, v) in old_chart -> (p_new, v_new) in new_chart.

        Uses the chart transition Jacobian, following PBDS.jl
        chart_transition_differential.
        """

        def transition_fn(pp):
            # Go through embedding to avoid direct transition singularities
            x_emb = self._chart_to_emb(pp, old_chart)
            return self._emb_to_chart(x_emb, new_chart)

        p_new = transition_fn(p)
        J = torch.autograd.functional.jacobian(transition_fn, p)
        v_new = J @ v
        return p_new.detach(), v_new.detach()

    # ==================== State Management ====================

    def reset(
        self,
        x_emb_init: torch.Tensor,
        v_emb_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reset state from embedding coordinates.
        Internally converts to chart coordinates for integration.

        Args:
            x_emb_init: Initial position in R^3 (will be normalized to S^2)
            v_emb_init: Initial velocity in R^3 (will be projected to tangent space)

        Returns:
            Tuple of (position, velocity) in embedding R^3
        """
        x_emb_init = x_emb_init.to(self.dtype)
        v_emb_init = v_emb_init.to(self.dtype)

        # Normalize position to sphere, project velocity to tangent space
        x_emb = self.normalize_to_sphere(x_emb_init)
        v_emb = self.project_to_tangent(v_emb_init, x_emb)

        # Choose chart and convert to chart coordinates
        self._current_chart = self.choose_chart(x_emb)
        self.p, self.v = self.emb_to_chart_differential(
            x_emb, v_emb, self._current_chart
        )

        return x_emb.clone(), v_emb.clone()

    def get_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get current state in embedding coordinates R^3."""
        x_emb, v_emb = self.chart_to_emb_differential(
            self.p, self.v, self._current_chart
        )
        return x_emb, v_emb

    def get_sigma(self) -> torch.Tensor:
        """Get chart position (PBDS sigma space, R^2)."""
        return self.p.clone()

    def get_sigma_dot(self) -> torch.Tensor:
        """Get chart velocity (R^2)."""
        return self.v.clone()

    # ==================== Integration Dynamics ====================

    def step(
        self,
        a_chart: torch.Tensor,
        accel_fn: Callable,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ODE integration step in chart coordinates using torchdiffeq.

        Integrates the second-order ODE (p'' = accel_fn(p, p')) as a
        first-order system y = [p, v], dy/dt = [v, accel_fn(p, v)]
        over one timestep dt. The integration method is set by
        self.integrator ('dopri5' adaptive or 'rk4' fixed-step).

        After the integration step, handles chart transitions (switching
        mode) and computes the acceleration at the new state for the
        next step.

        Args:
            a_chart: Pre-computed acceleration at current (p, v), shape (2,).
                     Not used by the adaptive solver (kept for API compat).
            accel_fn: (p, v) -> a, computes PBDS acceleration in chart coords.

        Returns:
            (x_emb, v_emb, a_chart_new):
                x_emb: New position in embedding R^3
                v_emb: New velocity in embedding R^3
                a_chart_new: Acceleration at new state (for next step)
        """
        dt = self.dt
        p0 = self.p
        v0 = self.v
        n = p0.shape[0]

        is_smcs = self.dynamics_type == DynamicsType.SMCS

        if self.integrator == "euler":
            # Forward Euler: p_new = p + dt*v, v_new = v + dt*a
            # Uses the pre-computed acceleration a_chart directly,
            # so no accel_fn call is needed during integration (1 QP/step
            # instead of 4-5 with RK4).
            if is_smcs:
                Gamma = s2_christoffel_torch(p0)
                Gamma_vv = torch.einsum("kij,i,j->k", Gamma, v0, v0)
                p_new = p0 + dt * v0
                v_new = v0 + dt * (a_chart - Gamma_vv)
            else:
                p_new = p0 + dt * v0
                v_new = v0 + dt * a_chart
        else:
            # Pack state: y = [p, v]
            y0 = torch.cat([p0, v0])

            if is_smcs:

                def ode_fn(t, y):
                    p = y[:n]
                    v = y[n:]
                    u = accel_fn(p, v)
                    Gamma = s2_christoffel_torch(p)
                    Gamma_vv = torch.einsum("kij,i,j->k", Gamma, v, v)
                    return torch.cat([v, u - Gamma_vv])
            else:

                def ode_fn(t, y):
                    p = y[:n]
                    v = y[n:]
                    a = accel_fn(p, v)
                    return torch.cat([v, a])

            t_span = torch.tensor([0.0, dt], dtype=self.dtype)
            if self.integrator == "rk4":
                y_sol = odeint(
                    ode_fn, y0, t_span, method="rk4", options={"step_size": dt}
                )
            else:
                y_sol = odeint(
                    ode_fn, y0, t_span, method=self.integrator, rtol=1e-6, atol=1e-6
                )

            # y_sol shape: (2, 2*n) — take final state
            y_new = y_sol[-1]
            p_new = y_new[:n]
            v_new = y_new[n:]

        # Chart transition (between steps, following PBDS.jl)
        new_chart = self.choose_chart_from_chart(p_new)
        if new_chart != self._current_chart:
            p_new, v_new = self.chart_transition_differential(
                p_new, v_new, self._current_chart, new_chart
            )
            self._current_chart = new_chart

        self.p = p_new.detach()
        self.v = v_new.detach()

        # Compute acceleration at new state (for next step)
        a_new = accel_fn(self.p, self.v)

        # Convert to embedding for output
        x_emb, v_emb = self.get_state()
        return x_emb, v_emb, a_new

    # ==================== Dynamics Helpers ====================

    def get_chart_ecbf_dynamics_fns(self):
        """Return (f_dyn, g_dyn) for chart-space ECBF consistent with dynamics_type.

        For use with ControlBarrierFunction on chart coordinates.
        State: [p; v] in R^{2n}, control: u in R^n (= ddot_sigma QP variable).

        Euclidean: f = [v; 0],          g = [0; I]  (v_dot = u)
        SMCS:      f = [v; -Gamma*v*v], g = [0; I]  (v_dot = u - Gamma*v*v)
        """
        n = 2  # S^2 chart dimension
        dtype = self.dtype
        is_smcs = self.dynamics_type == DynamicsType.SMCS

        if is_smcs:

            def f_dyn(state: torch.Tensor) -> torch.Tensor:
                state = state.flatten()
                p = state[:n]
                v = state[n : 2 * n]
                Gamma = s2_christoffel_torch(p)
                Gamma_vv = torch.einsum("kij,i,j->k", Gamma, v, v)
                return torch.cat([v, -Gamma_vv]).view(-1, 1)
        else:

            def f_dyn(state: torch.Tensor) -> torch.Tensor:
                state = state.flatten()
                v = state[n : 2 * n]
                return torch.cat([v, torch.zeros(n, dtype=dtype)]).view(-1, 1)

        def g_dyn(state: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [
                    torch.zeros(n, n, dtype=dtype),
                    torch.eye(n, dtype=dtype),
                ],
                dim=0,
            )

        return f_dyn, g_dyn

    # ==================== Manifold Info for PBDS ====================

    def get_internal_manifold_info(self) -> dict:
        """
        Provide manifold hierarchy to PBDS.

        The tree structure is:
            SIGMA_SPACE (R^2 chart coords) [root]
              +-- EMBEDDING_SPACE (R^3 via chart_to_emb) [internal]
                    +-- [tasks defined in R^3]

        Tasks are defined on EMBEDDING_SPACE, operating in R^{n+1} where
        metrics are naturally identity. The chart_to_emb Jacobian handles
        the pullback to chart coordinates automatically via the PBDS tree.
        """
        internal_manifold_info = {}

        # SIGMA_SPACE: R^2 chart coordinates (root of tree)
        internal_manifold_info[S2ManifoldType.SIGMA_SPACE] = {
            "parent_manifold": None,
            "f": lambda p: p.view(-1, 1) if p.dim() == 1 else p,
            "Jf": lambda p: np.eye(len(p.flatten())),
        }

        # EMBEDDING_SPACE: R^3 embedding via chart_to_emb
        # Captures self._current_chart for the active stereographic chart
        system = self

        def embedding_f(p):
            return system._chart_to_emb(p.flatten())

        internal_manifold_info[S2ManifoldType.EMBEDDING_SPACE] = {
            "parent_manifold": S2ManifoldType.SIGMA_SPACE,
            "f": embedding_f,
            # Jf computed via autograd through chart_to_emb
        }

        return internal_manifold_info

    # ==================== Visualization Helpers ====================

    def get_trajectory_on_sphere(
        self,
        trajectory: List[torch.Tensor],
    ) -> np.ndarray:
        """Convert a list of embedding position tensors to numpy array for plotting."""
        return np.array([x.detach().cpu().numpy() for x in trajectory])
