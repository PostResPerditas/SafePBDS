"""
Shared utilities for S^2 double integrator experiments.

Provides:
- Direct SMCS force computation (geodesic attractor + Riemannian dissipation)
- Standalone CBF QP filter (for use without PBDS)
- Trajectory runners (direct dynamics and PBDS)
- Visualization helpers for sphere plots and barrier timeseries
- Common experimental setup parameters
"""

import torch
import numpy as np
import cvxpy as cp
from typing import Callable, Dict, List, Optional, Union

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    s2_inverse_metric_torch,
)
from safepbds.utils.control_utils import (
    ControlBarrierFunction,
    BacksteppingControlBarrierFunction,
)

DTYPE = torch.float64


# ============================================================================
# Geometry helpers
# ============================================================================


def geodesic_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Geodesic (great circle) distance between two points on S^2."""
    x1_flat = x1.flatten()
    x2_flat = x2.flatten()
    dot_product = torch.clamp(torch.dot(x1_flat, x2_flat), -1.0, 1.0)
    return torch.acos(dot_product)


# ============================================================================
# Direct SMCS force computation
# ============================================================================


def compute_direct_smcs_force(
    p: torch.Tensor,
    v: torch.Tensor,
    goal_emb: torch.Tensor,
    b: float,
    chart_to_emb_fn: Callable,
    use_round_metric: bool = True,
) -> torch.Tensor:
    """
    Compute control force for direct SMCS dynamics on S^2.

    Geodesic attractor potential: Phi(y) = 0.5 * d_geo(y, y_goal)^2
    Riemannian dissipation: F_D = -b * v
    Total force: F^k = -g^{kl} dPhi/dy^l - b * v^k

    Args:
        p: Chart position (2,)
        v: Chart velocity (2,)
        goal_emb: Goal in embedding R^3 (normalized to S^2)
        b: Damping coefficient
        chart_to_emb_fn: Maps chart coords to embedding
        use_round_metric: If True, use S^2 round metric; if False, use identity

    Returns:
        Force u (2,) to pass to system.step().
        For SMCS dynamics, system adds -Gamma(v,v) internally.
        For EUCLIDEAN dynamics, u is the full acceleration.
    """
    goal_emb_norm = goal_emb / torch.norm(goal_emb)
    p_detached = p.detach().clone().requires_grad_(True)

    def phi_fn(pp):
        x_emb = chart_to_emb_fn(pp)
        d = geodesic_distance(x_emb, goal_emb_norm)
        return 0.5 * d * d

    phi_val = phi_fn(p_detached)
    grad_phi = torch.autograd.grad(phi_val, p_detached)[0].detach()

    if use_round_metric:
        g_inv = s2_inverse_metric_torch(p.detach())
        u = -g_inv @ grad_phi - b * v.detach()
    else:
        u = -grad_phi - b * v.detach()

    return u


def make_direct_force_fn(
    system: S2DoubleIntegrator,
    goal_emb: torch.Tensor,
    b: float,
    use_round_metric: bool = True,
) -> Callable:
    """Create an acceleration function for direct SMCS dynamics."""
    goal_emb_norm = goal_emb / torch.norm(goal_emb)

    def force_fn(p, v):
        return compute_direct_smcs_force(
            p, v, goal_emb_norm, b, system._chart_to_emb, use_round_metric
        )

    return force_fn


# ============================================================================
# Standalone CBF QP filter
# ============================================================================


def solve_cbf_qp(
    u_nominal: torch.Tensor,
    cbf: Union[ControlBarrierFunction, BacksteppingControlBarrierFunction],
    state: torch.Tensor,
    n_dims: int,
) -> torch.Tensor:
    """
    Solve: min ||u - u_nominal||^2  s.t. CBF constraint(state, u)

    Works with both ControlBarrierFunction and BacksteppingControlBarrierFunction.

    Args:
        u_nominal: Nominal acceleration (n_dims,)
        cbf: CBF instance
        state: State tensor (for ECBF: [p;v], for BCBF: [p;v])
        n_dims: Dimension of control space

    Returns:
        Filtered acceleration as torch tensor (n_dims,)
    """
    u_var = cp.Variable(n_dims)
    u_nom_np = u_nominal.detach().cpu().numpy().flatten()

    cost = cp.Minimize(cp.sum_squares(u_var - u_nom_np))
    constraint = cbf.compute_constraint(state, u_var)

    prob = cp.Problem(cost, [constraint])
    try:
        prob.solve(solver=cp.CLARABEL)
        if u_var.value is not None:
            return torch.tensor(u_var.value, dtype=state.dtype).flatten()
    except (cp.SolverError, Exception):
        pass

    # Fallback to nominal if QP fails
    return u_nominal.detach().clone()


# ============================================================================
# Trajectory runners
# ============================================================================


def run_direct_trajectory(
    system: S2DoubleIntegrator,
    force_fn: Callable,
    num_steps: int,
    cbf: Optional[
        Union[ControlBarrierFunction, BacksteppingControlBarrierFunction]
    ] = None,
    cbf_state_fn: Optional[Callable] = None,
    cbf_n_dims: int = 2,
    x_unsafe: Optional[torch.Tensor] = None,
    r_unsafe: float = 0.0,
    goal_emb: Optional[torch.Tensor] = None,
    goal_threshold: float = 0.05,
) -> Dict:
    """
    Run trajectory with direct dynamics, optionally QP-filtered by CBF.

    Args:
        system: S2DoubleIntegrator instance (already reset)
        force_fn: (p, v) -> u_nominal (direct SMCS force)
        num_steps: Number of integration steps
        cbf: Optional CBF for safety filtering
        cbf_state_fn: (p, v) -> state tensor for CBF. If None, uses [p; v].
        cbf_n_dims: Dimension of CBF control space
        x_unsafe: Obstacle center in embedding R^3 (for barrier tracking)
        r_unsafe: Obstacle radius (geodesic)
        goal_emb: Goal position in embedding R^3 for early stopping
        goal_threshold: Geodesic distance threshold for early stopping

    Returns:
        Dict with positions, velocities, barrier_values, chart_coords, accelerations
    """
    positions = []
    velocities = []
    barrier_values = []
    chart_coords = []
    accelerations = []

    x_unsafe_norm = None
    if x_unsafe is not None:
        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    goal_norm = None
    if goal_emb is not None:
        goal_norm = goal_emb / torch.norm(goal_emb)

    def accel_fn(p, v):
        u_nominal = force_fn(p, v)

        if cbf is not None:
            if cbf_state_fn is not None:
                state = cbf_state_fn(p, v)
            else:
                state = torch.cat([p.flatten(), v.flatten()])
            u_filtered = solve_cbf_qp(u_nominal, cbf, state, cbf_n_dims)
            return u_filtered.flatten()

        return u_nominal.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())
        chart_coords.append(system.get_sigma().clone())
        accelerations.append(a.clone())

        if x_unsafe_norm is not None:
            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values.append(h_val)

        if goal_norm is not None:
            dist = geodesic_distance(x, goal_norm).item()
            speed = torch.norm(v).item()
            if dist < goal_threshold and speed < goal_threshold:
                break

        x_new, v_new, a = system.step(a, accel_fn)

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "chart_coords": chart_coords,
        "accelerations": accelerations,
        "final_position": positions[-1] if positions else None,
        "min_barrier": min(barrier_values) if barrier_values else None,
    }


def run_pbds_trajectory(
    system: S2DoubleIntegrator,
    pbds,
    num_steps: int,
    x_unsafe: Optional[torch.Tensor] = None,
    r_unsafe: float = 0.0,
    goal_emb: Optional[torch.Tensor] = None,
    goal_threshold: float = 0.05,
) -> Dict:
    """
    Run trajectory with PBDS dynamics.

    Args:
        system: S2DoubleIntegrator instance (already reset)
        pbds: PBDS instance with tasks configured
        num_steps: Number of integration steps
        x_unsafe: Obstacle center in embedding R^3 (for barrier tracking)
        r_unsafe: Obstacle radius (geodesic)
        goal_emb: Goal position in embedding R^3 for early stopping
        goal_threshold: Geodesic distance threshold for early stopping

    Returns:
        Dict with positions, velocities, barrier_values, chart_coords, accelerations
    """
    positions = []
    velocities = []
    barrier_values = []
    chart_coords = []
    accelerations = []

    x_unsafe_norm = None
    if x_unsafe is not None:
        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    goal_norm = None
    if goal_emb is not None:
        goal_norm = goal_emb / torch.norm(goal_emb)

    def accel_fn(p, v):
        a = pbds.compute_ddot_sigma_via_qp(
            p, v, suppress_qp_failure=True, use_direct_qp=True
        )
        return a.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())
        chart_coords.append(system.get_sigma().clone())
        accelerations.append(a.clone())

        if x_unsafe_norm is not None:
            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values.append(h_val)

        if goal_norm is not None:
            dist = geodesic_distance(x, goal_norm).item()
            speed = torch.norm(v).item()
            if dist < goal_threshold and speed < goal_threshold:
                break

        x_new, v_new, a = system.step(a, accel_fn)
        pbds.clear_cache()

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "chart_coords": chart_coords,
        "accelerations": accelerations,
        "final_position": positions[-1] if positions else None,
        "min_barrier": min(barrier_values) if barrier_values else None,
    }


# ============================================================================
# Comparison utilities
# ============================================================================


def trajectory_diff(
    traj1: List[torch.Tensor],
    traj2: List[torch.Tensor],
) -> float:
    """Max position difference between two trajectories in embedding space."""
    return max(torch.norm(x1 - x2).item() for x1, x2 in zip(traj1, traj2))


def trajectory_total_diff(
    traj1: List[torch.Tensor],
    traj2: List[torch.Tensor],
) -> float:
    """Total (sum) position difference between two trajectories."""
    return sum(torch.norm(x1 - x2).item() for x1, x2 in zip(traj1, traj2))


# ============================================================================
# Common experimental setup
# ============================================================================


def get_default_scenario_params() -> Dict:
    """Returns shared initial conditions for the S^2 experiments.

    Start on equator (in overlap of both charts, away from poles),
    with nonzero initial velocity. Obstacle placed between start and goal.
    Start and goal must NOT be antipodal (geodesic potential gradient is
    singular at antipodal points).
    """
    return {
        "x_init": torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE),
        "v_init": torch.tensor([0.0, 0.3, 0.2], dtype=DTYPE),
        "goal_emb": torch.tensor([-0.5, 0.8, -0.3], dtype=DTYPE),
        "x_unsafe": torch.tensor([0.3, 0.5, 0.1], dtype=DTYPE),
        "r_unsafe": 0.35,
        "dt": 0.01,
        "duration": 10.0,
        "b": 4.0,
    }


# ============================================================================
# Visualization helpers
# ============================================================================


def get_sphere_wireframe(n_u: int = 30, n_v: int = 20):
    """Generate unit sphere wireframe coordinates."""
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z


def plot_sphere_wireframe(ax, alpha: float = 0.1, color: str = "gray"):
    """Draw sphere wireframe on a 3D axis."""
    xs, ys, zs = get_sphere_wireframe()
    ax.plot_wireframe(xs, ys, zs, alpha=alpha, color=color)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])


def plot_obstacle(
    ax,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    color: str = "red",
    alpha: float = 0.25,
):
    """Draw obstacle as a semi-transparent filled spherical cap."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x_unsafe_np = (x_unsafe / torch.norm(x_unsafe)).detach().cpu().numpy()

    # Build orthonormal frame at obstacle center
    if abs(x_unsafe_np[2]) < 0.9:
        v1 = np.cross(x_unsafe_np, [0, 0, 1])
    else:
        v1 = np.cross(x_unsafe_np, [1, 0, 0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(x_unsafe_np, v1)

    # Generate filled spherical cap as concentric rings
    n_rings = 10
    n_theta = 40
    theta = np.linspace(0, 2 * np.pi, n_theta)

    for i in range(n_rings):
        r_inner = r_unsafe * i / n_rings
        r_outer = r_unsafe * (i + 1) / n_rings
        for j in range(n_theta - 1):
            # Four corners of each quad on the sphere surface
            pts = []
            for r, t in [
                (r_inner, theta[j]),
                (r_outer, theta[j]),
                (r_outer, theta[j + 1]),
                (r_inner, theta[j + 1]),
            ]:
                pt = np.cos(r) * x_unsafe_np + np.sin(r) * (
                    np.cos(t) * v1 + np.sin(t) * v2
                )
                pts.append(pt)
            poly = Poly3DCollection(
                [pts], alpha=alpha, facecolor=color, edgecolor="none"
            )
            ax.add_collection3d(poly)

    # Boundary ring
    boundary = np.array(
        [
            np.cos(r_unsafe) * x_unsafe_np
            + np.sin(r_unsafe) * (np.cos(t) * v1 + np.sin(t) * v2)
            for t in theta
        ]
    )
    ax.plot(
        boundary[:, 0],
        boundary[:, 1],
        boundary[:, 2],
        color=color,
        linewidth=1.5,
        label="Obstacle",
    )
    ax.scatter(*x_unsafe_np, color=color, s=20, marker="x", zorder=5)


def plot_trajectories_3d(
    ax,
    results_dict: Dict[str, Dict],
    colors: Optional[Dict[str, str]] = None,
    linewidth: float = 2.0,
    alpha: float = 0.8,
):
    """Plot multiple trajectories on a 3D sphere axis.

    Args:
        ax: matplotlib 3D axis
        results_dict: {label: {"positions": [...], ...}}
        colors: {label: color_string}
    """
    default_colors = [
        "blue",
        "red",
        "green",
        "purple",
        "orange",
        "cyan",
        "magenta",
        "brown",
        "pink",
        "olive",
    ]
    for i, (label, result) in enumerate(results_dict.items()):
        traj = np.array([x.detach().cpu().numpy() for x in result["positions"]])
        color = (colors or {}).get(label, default_colors[i % len(default_colors)])
        ax.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            label=label,
        )


def plot_barrier_timeseries(
    ax,
    results_dict: Dict[str, Dict],
    dt: float,
    colors: Optional[Dict[str, str]] = None,
):
    """Plot barrier values h0(t) for multiple runs."""
    default_colors = [
        "blue",
        "red",
        "green",
        "purple",
        "orange",
        "cyan",
        "magenta",
        "brown",
        "pink",
        "olive",
    ]
    for i, (label, result) in enumerate(results_dict.items()):
        bv = result["barrier_values"]
        if not bv:
            continue
        t = np.arange(len(bv)) * dt
        color = (colors or {}).get(label, default_colors[i % len(default_colors)])
        ax.plot(t, bv, color=color, linewidth=1.5, alpha=0.8, label=label)

    ax.axhline(y=0, color="black", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$h_0(x)$")
    ax.grid(True, alpha=0.3)


def plot_start_goal(
    ax,
    x_init: torch.Tensor,
    goal_emb: torch.Tensor,
):
    """Plot start and goal markers on 3D axis."""
    x_init_np = (x_init / torch.norm(x_init)).detach().cpu().numpy()
    goal_np = (goal_emb / torch.norm(goal_emb)).detach().cpu().numpy()
    ax.scatter(*x_init_np, color="green", s=40, marker="o", label="Start")
    ax.scatter(*goal_np, color="gold", s=80, marker="*", label="Goal")


def save_or_show(fig, save_path: Optional[str] = None):
    """Save figure to file or show interactively."""
    import matplotlib.pyplot as plt

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ============================================================================
# Figure helpers shared across chart-switch and recovery scripts
# ============================================================================

# Consistent 3D viewing angle
SPHERE_ELEV = 25
SPHERE_AZIM = -60


def traj_np(positions: List[torch.Tensor]) -> np.ndarray:
    """Convert a list of torch tensors to a (N, 3) numpy array."""
    return np.array([x.detach().cpu().numpy() for x in positions])


def plot_traj_3d(
    ax,
    positions: List[torch.Tensor],
    color: str,
    label: str,
    lw: float = 2.0,
    alpha: float = 0.85,
    ls: str = "-",
) -> None:
    """Plot a 3D trajectory on a sphere axis."""
    t = traj_np(positions)
    ax.plot(
        t[:, 0], t[:, 1], t[:, 2], color=color, lw=lw, alpha=alpha, label=label, ls=ls
    )


def plot_h0(
    ax,
    barrier_values: list,
    dt: float,
    color: str,
    label: str,
    lw: float = 1.5,
    ls: str = "-",
) -> None:
    """Plot barrier function h_0(t) against time."""
    t = np.arange(len(barrier_values)) * dt
    ax.plot(t, barrier_values, color=color, lw=lw, label=label, ls=ls)


def finish_sphere(ax, title: Optional[str] = None) -> None:
    """Apply standard appearance to a 3D sphere axis."""
    ax.set_xlabel("X", fontsize=8)
    ax.set_ylabel("Y", fontsize=8)
    ax.set_zlabel("Z", fontsize=8)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=SPHERE_ELEV, azim=SPHERE_AZIM)
    if title:
        ax.set_title(title, fontsize=10)


def finish_h0(ax, title: Optional[str] = None) -> None:
    """Apply standard appearance to a barrier-timeseries axis."""
    ax.axhline(0, color="black", ls="--", lw=1.5)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("$h_0(x)$", fontsize=9)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)


# ============================================================================
# CBF constructors (shared across direct and PBDS runners)
# ============================================================================


def make_chart_ecbf(
    sys: S2DoubleIntegrator,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    kappa: torch.Tensor,
) -> ControlBarrierFunction:
    """Create an ECBF (ControlBarrierFunction) for obstacle avoidance on S^2."""
    xn = x_unsafe / torch.norm(x_unsafe)

    def h(s: torch.Tensor) -> torch.Tensor:
        return geodesic_distance(sys._chart_to_emb(s[:2]), xn) - r_unsafe

    f, g = sys.get_chart_ecbf_dynamics_fns()
    return ControlBarrierFunction(h=h, f=f, g=g, relative_degree=2, Kappa=kappa)


def make_chart_bcbf(
    sys: S2DoubleIntegrator,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    eps: float,
    delta: float,
    metric_fn=None,
    christoffel_fn=None,
    dynamics_christoffel_fn=None,
) -> BacksteppingControlBarrierFunction:
    """Create a BCBF (BacksteppingControlBarrierFunction) for S^2 obstacle avoidance."""
    xn = x_unsafe / torch.norm(x_unsafe)

    def h0(p: torch.Tensor) -> torch.Tensor:
        return geodesic_distance(sys._chart_to_emb(p), xn) - r_unsafe

    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        n_dims=2,
        epsilon=eps,
        delta=delta,
        dynamics_christoffel_fn=dynamics_christoffel_fn,
    )


# ============================================================================
# Lazy PBDS import helper
# ============================================================================

# Module-level globals populated by ensure_pbds_imports()
_PBDS = None
_AttractorPBDSTask = None
_DampingPBDSTask = None
_CLFCBFTask = None
_S2ManifoldType = None


def ensure_pbds_imports() -> None:
    """Lazily import PBDS classes and set module-level globals.

    Called on first use to avoid a slow top-level import of the PBDS stack.
    After this returns, use get_pbds_classes() to retrieve the classes.
    """
    global _PBDS, _AttractorPBDSTask, _DampingPBDSTask, _CLFCBFTask, _S2ManifoldType
    if _PBDS is None:
        from safepbds.pbds.pbds_task import (
            PBDS as _P,
            AttractorPBDSTask as _A,
            DampingPBDSTask as _D,
            CLFCBFTask as _C,
        )
        from safepbds.systems.sphere_double_integrator import S2ManifoldType as _S

        _PBDS = _P
        _AttractorPBDSTask = _A
        _DampingPBDSTask = _D
        _CLFCBFTask = _C
        _S2ManifoldType = _S


def get_pbds_classes():
    """Return (PBDS, AttractorPBDSTask, DampingPBDSTask, CLFCBFTask, S2ManifoldType).

    Call ensure_pbds_imports() first.
    """
    return _PBDS, _AttractorPBDSTask, _DampingPBDSTask, _CLFCBFTask, _S2ManifoldType


# ============================================================================
# Shared PBDS task builders (used by multiple experiment scripts)
# ============================================================================


def create_pbds_tasks(
    goal_emb: torch.Tensor,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
) -> List:
    """Create standard attractor + damping PBDS tasks on S^2 embedding space.

    Used across all PBDS-based S^2 experiments.
    """
    ensure_pbds_imports()
    _, AttractorPBDSTask, DampingPBDSTask, _, S2ManifoldType = get_pbds_classes()

    goal_norm = goal_emb / torch.norm(goal_emb)

    attractor = AttractorPBDSTask(
        f=lambda x: torch.norm(x.flatten() - goal_norm).view(1),
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )
    damping = DampingPBDSTask(
        f=lambda x: x.flatten(),
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )
    return [attractor, damping]


def make_ecbf_clf_task(
    sys: S2DoubleIntegrator,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    kappa: torch.Tensor,
):
    """Create an ECBF wrapped as a CLFCBFTask for PBDS integration."""
    ensure_pbds_imports()
    _, _, _, CLFCBFTask, S2ManifoldType = get_pbds_classes()

    ecbf = make_chart_ecbf(sys, x_unsafe, r_unsafe, kappa)
    return CLFCBFTask(
        f=lambda s: s.flatten(),
        control_fn=ecbf,
        name="ECBF",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )


def make_bcbf_clf_task(
    sys: S2DoubleIntegrator,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    eps: float,
    delta: float,
    metric_fn=None,
    christoffel_fn=None,
    dynamics_christoffel_fn=None,
):
    """Create a BCBF wrapped as a CLFCBFTask for PBDS integration."""
    ensure_pbds_imports()
    _, _, _, CLFCBFTask, S2ManifoldType = get_pbds_classes()

    bcbf = make_chart_bcbf(
        sys,
        x_unsafe,
        r_unsafe,
        eps,
        delta,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        dynamics_christoffel_fn=dynamics_christoffel_fn,
    )
    return CLFCBFTask(
        f=lambda s: s.flatten(),
        control_fn=bcbf,
        name="BCBF",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )
