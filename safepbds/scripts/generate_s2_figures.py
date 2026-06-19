"""
Generate all S^2 experiment figures for the TRO paper.

Unified entry point that merges:
  - Paper figure generation (--scenario)
  - Validation experiments (--validation)
  - Metrics computation (--metrics)
  - Chart switching experiments (--chart-switch)
  - BCBF recovery experiments (--bcbf-recovery)

Paper figures (--scenario):
  Fig 3 (fig:scenario_0):     Scenario 0 - Flat vs proper SMCS (2 panels)
  Fig 4 (fig:scenario_1_cbf): Scenario 1 - ECBF/BCBF without PBDS (3 panels)
  Fig 6 (fig:scenario_2a):    Scenario 2A - PBDS metric-agnosticism (2 panels)
  Fig 7 (fig:scenario_2b):    Scenario 2B - PBDS + CBF + recovery (3 panels)
  (Scenario 3 recovery is now merged into Scenario 2B)

Validation experiments (--validation):
  pullback_cbf:   Scenario 1 - Pullback CBF without PBDS (10 runs)
  pbds_full:      Scenario 2 - Full PBDS framework (2A + 2B)
  cbf_comparison: 5-variant CBF comparison (chart invariance)
  consistency:    Geometric consistency test (3 charts)
  sensitivity:    Scenario 3 - Robustness and parameter sensitivity

Auxiliary experiments:
  --metrics:       Quantitative metrics (chart invariance + CBF conservatism)
  --chart-switch:  Chart-switching figures (Sec V.B.3 and V.C.3)
  --bcbf-recovery: BCBF recovery figure (Sec V.D)

Usage:
    python safepbds/scripts/generate_s2_figures.py --scenario 0
    python safepbds/scripts/generate_s2_figures.py --scenario all
    python safepbds/scripts/generate_s2_figures.py --validation pullback_cbf --visualize
    python safepbds/scripts/generate_s2_figures.py --metrics
    python safepbds/scripts/generate_s2_figures.py --chart-switch
    python safepbds/scripts/generate_s2_figures.py --bcbf-recovery
    python safepbds/scripts/generate_s2_figures.py --show --scenario 1
"""

import argparse
import os
import sys
import torch
import numpy as np
import matplotlib

if "--show" in sys.argv:
    matplotlib.use("TkAgg")
else:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Dict, List, Tuple, Optional

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    ChartType,
    DynamicsType,
    s2_metric_tensor_torch,
    s2_christoffel_torch,
)
from safepbds.utils.s2_experiment_utils import (
    DTYPE,
    geodesic_distance,
    make_direct_force_fn,
    run_direct_trajectory,
    run_pbds_trajectory,
    trajectory_diff,
    get_default_scenario_params,
    plot_sphere_wireframe,
    plot_obstacle,
    plot_start_goal,
    solve_cbf_qp,
)
from safepbds.utils.control_utils import (
    ControlBarrierFunction,
    BacksteppingControlBarrierFunction,
)

# Lazy imports for PBDS (deferred to keep this script's startup fast)
PBDS = None
AttractorPBDSTask = None
DampingPBDSTask = None
CLFCBFTask = None
S2ManifoldType = None


def _ensure_pbds_imports():
    global PBDS, AttractorPBDSTask, DampingPBDSTask, CLFCBFTask, S2ManifoldType
    if PBDS is None:
        from safepbds.pbds.pbds_task import (
            PBDS as _P,
            AttractorPBDSTask as _A,
            DampingPBDSTask as _D,
            CLFCBFTask as _C,
        )
        from safepbds.systems.sphere_double_integrator import S2ManifoldType as _S

        PBDS = _P
        AttractorPBDSTask = _A
        DampingPBDSTask = _D
        CLFCBFTask = _C
        S2ManifoldType = _S


# ============================================================================
# Shared plotting helpers (paper figures)
# ============================================================================

_INTERACTIVE = False  # Set by main() when --show is passed

# Use LaTeX fonts to match the IEEE paper (Computer Modern)
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 22,
        "axes.titlesize": 24,
        "axes.labelsize": 22,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 20,
    }
)

COLORS_4 = {"(a)": "#1f77b4", "(b)": "#ff7f0e", "(c)": "#2ca02c", "(d)": "#d62728"}

# ----------------------------------------------------------------------------
# Unified style for figure 2 (Table II runs (i)--(xii)).  Every run has a
# unique color so that no two runs in panels (a)/(b)/(c) share a color.
# Linestyle/linewidth distinguish recovery (dashed/dotted), the autonomous
# u=0 reference (dashed), and the chart-invariance overlay (xii) which shares
# its color with (x) by design.
#
# Each entry: (label_for_legend, color, linestyle, linewidth).
# ----------------------------------------------------------------------------
STYLE_S2 = {
    "i": ("(i) ECBF (N)", "#1f77b4", "-", 2.5),
    "ii": ("(ii) BCBF (N, round)", "#2ca02c", "-", 2.0),
    "iii": ("(iii) BCBF (N, flat)", "#d62728", "-", 2.0),
    "iv": ("(iv) ECBF (Switch)", "#ff7f0e", "o", 2.0),
    "v": ("(v) BCBF (Switch, round)", "#008b8b", "s", 2.0),
    "vi": ("(vi) ECBF recovery", "#9467bd", "--", 2.5),
    "vii": ("(vii) BCBF recovery", "#8c564b", "--", 2.5),
    "viii": ("(viii) $u=0$", "#404040", "--", 2.5),
    "ix": ("(ix) $+u_\\perp$", "#b8860b", "-", 2.0),
    "x": ("(x) $-u_\\perp$", "#c71585", "-", 2.0),
    "xi": ("(xi) $u_{\\mathrm{unsafe}}$", "#4b0082", "-", 2.0),
    "xii": ("(xii) $-u_\\perp$ (S)", "#c71585", "D", 2.0),
}

# Runs whose linestyle entry is a marker character (overlaid as scatter
# points on top of an identical-trajectory line run): chart-switch
# variants and the chart-invariance south-chart steered run.
MARKER_RUNS = {"iv", "v", "xii"}

# Fig 2 panels are included at width=0.32\textwidth (~2.3 in) in the IEEE
# two-column figure*, so we render them at native size with text sized to
# sit just below the LaTeX caption (\footnotesize = 8 pt in the 10 pt class).
_FIG2_RC = {
    # Inherit text.usetex=True from the global rcParams above so figure
    # text matches the paper's Computer Modern body/caption font.
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    # Match panel line/axis weights to the smaller font size.
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.4,
    "ytick.major.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "patch.linewidth": 0.5,
    "grid.linewidth": 0.3,
}

# Multiplier on STYLE_S2 line widths and on inline marker sizes within
# the Fig 2 panels: at native figsize (~2.3 in) the original lw=2.0-2.5
# and s=30 read as huge slabs/blobs. Halve them for readability.
_FIG2_LW_SCALE = 0.5
_FIG2_MARKER_SCALE = 0.45

# Consistent 3D viewing angle for all sphere plots
SPHERE_ELEV = 20
SPHERE_AZIM = 55


def _traj_np(positions):
    return np.array([x.detach().cpu().numpy() for x in positions])


def _plot_traj_3d(ax, positions, color, label, lw=2.0, alpha=0.85, ls="-", zorder=None):
    t = _traj_np(positions)
    kwargs = dict(color=color, lw=lw, alpha=alpha, label=label, ls=ls)
    if zorder is not None:
        kwargs["zorder"] = zorder
    ax.plot(t[:, 0], t[:, 1], t[:, 2], **kwargs)


def _scatter_traj_3d(
    ax, positions, color, label, marker="o", size=24, stride=12, alpha=0.9, zorder=None
):
    """Plot a sparse marker overlay along a trajectory.

    Used to visualize chart-switch / chart-invariance overlays whose
    trajectory should coincide with another run -- markers make both
    the underlying line and the overlay points readable.
    """
    t = _traj_np(positions)[::stride]
    kwargs = dict(
        c=color,
        marker=marker,
        s=size,
        alpha=alpha,
        label=label,
        edgecolors="white",
        linewidths=0.6,
    )
    if zorder is not None:
        kwargs["zorder"] = zorder
    ax.scatter(t[:, 0], t[:, 1], t[:, 2], **kwargs)


def _plot_h0(ax, bv, dt, color, label, lw=1.5, ls="-"):
    t = np.arange(len(bv)) * dt
    ax.plot(t, bv, color=color, lw=lw, label=label, ls=ls)


def _scatter_h0(ax, bv, dt, color, label, marker="o", size=22, stride=12, alpha=0.9):
    """Sparse marker overlay along an h_0(t) (or scalar-vs-time) curve."""
    t = np.arange(len(bv)) * dt
    ax.scatter(
        t[::stride],
        np.asarray(bv)[::stride],
        c=color,
        marker=marker,
        s=size,
        alpha=alpha,
        label=label,
        edgecolors="white",
        linewidths=0.5,
    )


def _load_or_compute(cache_path, compute_fn, label="data"):
    """Load cached simulation data if available, else compute and save it.

    Used by the figure-2 scenarios so that visual iteration (fonts,
    markers, layout) doesn't re-run the underlying PBDS sims every time.
    """
    if cache_path is not None and os.path.exists(cache_path):
        print(f"  Loading cached {label} from {cache_path}")
        return torch.load(cache_path, weights_only=False)
    data = compute_fn()
    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(data, cache_path)
        print(f"  Cached {label} to {cache_path}")
    return data


def _save_or_show(fig, out_dir, filename, bbox_inches="tight"):
    """Save figure to file, or show interactively if --show was passed.

    For sphere panels we override `bbox_inches` to None so that the axes
    pushed outside the figure boundary by `_finish_sphere` get cropped at
    the figure edge instead of expanded into the saved area.
    """
    if _INTERACTIVE:
        plt.show()
    else:
        path = os.path.join(out_dir, filename)
        save_kwargs = dict(dpi=150)
        if bbox_inches is not None:
            save_kwargs["bbox_inches"] = bbox_inches
            save_kwargs["pad_inches"] = 0.05
        fig.savefig(path, **save_kwargs)
        plt.close(fig)
        # Tight-crop the PDF to remove whitespace (especially for 3D plots)
        if path.endswith(".pdf"):
            import subprocess

            subprocess.run(["pdfcrop", path, path], capture_output=True)
        print(f"    Saved: {path}")


def _finish_sphere(ax, title=None, elev=None, azim=None):
    """Format a 3D sphere axis: clean tick labels, set view angle, zoom in."""
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(
        elev=elev if elev is not None else SPHERE_ELEV,
        azim=azim if azim is not None else SPHERE_AZIM,
    )
    # Orthographic projection: no perspective foreshortening, so the unit
    # sphere projects to its inscribed circle of the projected cube.
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    # Remove all axes, ticks, grid, and panes for a clean look.
    ax.set_axis_off()
    # Tighten the 3D box around the unit sphere.
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    # Push the 3D axes well past the figure boundary so the unit-sphere
    # silhouette fills the figure.  Under elev=5, azim=50 the cube
    # projection has X range +/-1.409 and Y range +/-1.119, while the
    # sphere only spans +/-1; placing the axes so the sphere's screen
    # extents map to fig fraction [0, 1] crops the empty cube corners.
    ax.set_position([-0.20, -0.06, 1.41, 1.12])
    try:
        ax.dist = 6.5
    except Exception:
        pass


def _finish_h0(ax, title=None):
    ax.axhline(0, color="black", ls="--", lw=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$h_0(x)$")
    ax.grid(True, alpha=0.3)


# ============================================================================
# Data generation helpers (paper figures)
# ============================================================================


def _run_direct(
    chart,
    dyn,
    goal,
    x_init,
    v_init,
    dt,
    n_steps,
    b,
    round_metric,
    cbf=None,
    cbf_n_dims=2,
    x_unsafe=None,
    r_unsafe=0.0,
):
    sys = S2DoubleIntegrator(
        dt=dt, chart_type=chart, goal_emb=goal, integrator="rk4", dynamics_type=dyn
    )
    sys.reset(x_init.clone(), v_init.clone())
    ff = make_direct_force_fn(sys, goal, b, use_round_metric=round_metric)
    return run_direct_trajectory(
        sys,
        ff,
        n_steps,
        cbf=cbf,
        cbf_n_dims=cbf_n_dims,
        x_unsafe=x_unsafe,
        r_unsafe=r_unsafe,
    ), sys


def _make_chart_ecbf(sys, x_unsafe, r_unsafe, kappa):
    """Same-chart ECBF: h evaluated in the integration chart."""
    xn = x_unsafe / torch.norm(x_unsafe)

    def h(s):
        return geodesic_distance(sys._chart_to_emb(s[:2]), xn) - r_unsafe

    f, g = sys.get_chart_ecbf_dynamics_fns()
    return ControlBarrierFunction(h=h, f=f, g=g, relative_degree=2, Kappa=kappa)


def _make_chart_bcbf(
    sys, x_unsafe, r_unsafe, eps, delta, metric_fn=None, christoffel_fn=None
):
    """Same-chart BCBF: h0 evaluated in the integration chart."""
    xn = x_unsafe / torch.norm(x_unsafe)

    def h0(p):
        return geodesic_distance(sys._chart_to_emb(p), xn) - r_unsafe

    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        n_dims=2,
        epsilon=eps,
        delta=delta,
        dynamics_christoffel_fn=s2_christoffel_torch,
    )


def _bcbf_zero_velocity_radius(
    bcbf, chart_to_emb, x_unsafe_emb, r_unsafe, r_max=np.pi, n_samples=200
):
    """Find geodesic radius where h(q, v=0) = 0 for a BCBF.

    Since the safety function is rotationally symmetric around x_unsafe,
    h(q, 0) depends only on the geodesic distance from x_unsafe.
    We sample along a great circle and find the zero crossing.
    """
    xu = (x_unsafe_emb / torch.norm(x_unsafe_emb)).detach()

    # Pick a tangent direction at xu
    if abs(xu[2].item()) < 0.9:
        perp = torch.cross(xu, torch.tensor([0.0, 0.0, 1.0], dtype=xu.dtype))
    else:
        perp = torch.cross(xu, torch.tensor([1.0, 0.0, 0.0], dtype=xu.dtype))
    perp = perp / torch.norm(perp)

    # Sample h(q, 0) at various geodesic distances
    dists = np.linspace(r_unsafe + 1e-4, r_max, n_samples)
    for d in dists:
        # Point on S^2 at geodesic distance d from xu
        x_emb = np.cos(d) * xu.numpy() + np.sin(d) * perp.numpy()
        x_emb_t = torch.tensor(x_emb, dtype=xu.dtype)

        # Convert to chart coords
        p = S2DoubleIntegrator.emb_to_chart_north(x_emb_t)

        # Compute h(q, v=0) = h0(q) - eps/2 * ||kappa(q)||^2_g
        h0_val = bcbf.h0(p).item()
        kappa = bcbf._compute_kappa(p).detach()
        g = bcbf._get_metric(p)
        kappa_norm_sq = (kappa @ g @ kappa).item()
        h_val = h0_val - bcbf.epsilon / 2.0 * kappa_norm_sq

        if h_val >= 0:
            # Zero crossing is between previous distance and this one
            # Refine with bisection
            d_lo, d_hi = dists[max(0, np.searchsorted(dists, d) - 1)], d
            for _ in range(50):
                d_mid = (d_lo + d_hi) / 2
                x_mid = np.cos(d_mid) * xu.numpy() + np.sin(d_mid) * perp.numpy()
                p_mid = S2DoubleIntegrator.emb_to_chart_north(
                    torch.tensor(x_mid, dtype=xu.dtype)
                )
                h0_m = bcbf.h0(p_mid).item()
                kappa_m = bcbf._compute_kappa(p_mid).detach()
                g_m = bcbf._get_metric(p_mid)
                h_m = h0_m - bcbf.epsilon / 2.0 * (kappa_m @ g_m @ kappa_m).item()
                if h_m < 0:
                    d_lo = d_mid
                else:
                    d_hi = d_mid
            return (d_lo + d_hi) / 2
    return None  # no zero crossing found


def _plot_bcbf_boundary(ax, x_unsafe, radius, color, label, ls="--", lw=1.5):
    """Draw a dashed circle on the sphere at geodesic distance `radius` from x_unsafe."""
    xu = (x_unsafe / torch.norm(x_unsafe)).detach().cpu().numpy()

    # Build orthonormal frame at obstacle center (same as plot_obstacle)
    if abs(xu[2]) < 0.9:
        v1 = np.cross(xu, [0, 0, 1])
    else:
        v1 = np.cross(xu, [1, 0, 0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(xu, v1)

    n_theta = 100
    theta = np.linspace(0, 2 * np.pi, n_theta)
    ring = np.array(
        [
            np.cos(radius) * xu + np.sin(radius) * (np.cos(t) * v1 + np.sin(t) * v2)
            for t in theta
        ]
    )
    ax.plot(
        ring[:, 0],
        ring[:, 1],
        ring[:, 2],
        color=color,
        linewidth=lw,
        linestyle=ls,
        label=label,
    )


def _create_trivial_pbds_tasks():
    """Trivial PBDS: zero potential, zero damping on embedding R^3.

    The chart-to-embedding task map is handled by the manifold tree.
    With no task-space forces, the only coordinate acceleration comes
    from the Hessian of the task map, which injects the Christoffel
    correction purely from geometry.
    """
    _ensure_pbds_imports()
    dmp = DampingPBDSTask(
        f=lambda x: x.flatten(),
        name="Trivial",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=1.0,
        damping_factor=0.0,
    )
    return [dmp]


def _create_pbds_tasks(goal_emb):
    _ensure_pbds_imports()
    gn = goal_emb / torch.norm(goal_emb)
    att = AttractorPBDSTask(
        f=lambda x: torch.norm(x.flatten() - gn).view(1),
        name="Attr",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=1.0,
    )
    dmp = DampingPBDSTask(
        f=lambda x: x.flatten(),
        name="Damp",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=1.0,
        damping_factor=4.0,
    )
    return [att, dmp]


def _make_ecbf_task(sys, x_unsafe, r_unsafe, kappa):
    _ensure_pbds_imports()
    xn = x_unsafe / torch.norm(x_unsafe)

    def h(s):
        return geodesic_distance(sys._chart_to_emb(s[:2]), xn) - r_unsafe

    f, g = sys.get_chart_ecbf_dynamics_fns()
    ecbf = ControlBarrierFunction(h=h, f=f, g=g, relative_degree=2, Kappa=kappa)
    return CLFCBFTask(
        f=lambda s: s.flatten(),
        control_fn=ecbf,
        name="ECBF",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )


def _make_bcbf_task(
    sys, x_unsafe, r_unsafe, eps, delta, metric_fn=None, christoffel_fn=None
):
    _ensure_pbds_imports()
    xn = x_unsafe / torch.norm(x_unsafe)

    def h0(p):
        return geodesic_distance(sys._chart_to_emb(p), xn) - r_unsafe

    bcbf = BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        n_dims=2,
        epsilon=eps,
        delta=delta,
    )
    return CLFCBFTask(
        f=lambda s: s.flatten(),
        control_fn=bcbf,
        name="BCBF",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )


def _run_pbds(
    chart,
    goal,
    x_init,
    v_init,
    dt,
    n_steps,
    x_unsafe,
    r_unsafe,
    cbf_tasks=None,
    dynamics_type=DynamicsType.EUCLIDEAN,
):
    _ensure_pbds_imports()
    sys = S2DoubleIntegrator(
        dt=dt,
        chart_type=chart,
        goal_emb=goal,
        integrator="rk4",
        dynamics_type=dynamics_type,
    )
    sys.reset(x_init.clone(), v_init.clone())
    tasks = _create_pbds_tasks(goal)
    pbds = PBDS(
        tasks,
        internal_manifold_info=sys.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks or [],
    )
    return run_pbds_trajectory(sys, pbds, n_steps, x_unsafe, r_unsafe), sys


# ============================================================================
# Paper figure generators (--scenario)
# ============================================================================


def generate_fig_scenario0(params, dt, duration, b, out_dir):
    """Fig 3: Scenario 0 - Flat vs Proper SMCS + Trivial PBDS, 2-panel figure*.

    Free motion (F=0) with nonzero initial velocity:
    - Proper SMCS: ddot_y + Gamma(v,v) = 0  -->  geodesic (great circle)
    - Flat: ddot_y = 0  -->  straight line in chart coords (NOT a geodesic)
    - Trivial PBDS: zero task-space forces, flat integration.  The task map
      Hessian injects the Christoffel correction  -->  matches proper SMCS.

    Proper SMCS and trivial PBDS trajectories are chart-invariant great circles.
    Flat trajectories are chart-dependent and leave the geodesic.
    """
    _ensure_pbds_imports()
    print("  Generating Fig 3 (Scenario 0)...")

    v_init_sc0 = torch.tensor([0.0, 0.5, 0.3], dtype=DTYPE)

    n = int(duration / dt)
    direct_configs = [
        ("(a) Proper, North", DynamicsType.SMCS, ChartType.STEREO_NORTH, "#1f77b4"),
        ("(b) Flat, North", DynamicsType.EUCLIDEAN, ChartType.STEREO_NORTH, "#ff7f0e"),
        ("(c) Proper, South", DynamicsType.SMCS, ChartType.STEREO_SOUTH, "#2ca02c"),
        ("(d) Flat, South", DynamicsType.EUCLIDEAN, ChartType.STEREO_SOUTH, "#d62728"),
    ]

    # Zero force function
    def zero_force(p, v):
        return torch.zeros_like(p)

    results = {}
    for label, dyn, chart, color in direct_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=dyn,
        )
        sys.reset(params["x_init"].clone(), v_init_sc0.clone())
        r = run_direct_trajectory(sys, zero_force, n)
        results[label] = (r, color)

    # Trivial PBDS: zero forces on embedding, flat integration.
    # The Hessian of the chart-to-embedding task map injects Christoffel symbols.
    pbds_configs = [
        ("(e) PBDS, North", ChartType.STEREO_NORTH, "#9467bd"),
        ("(f) PBDS, South", ChartType.STEREO_SOUTH, "#8c564b"),
    ]
    for label, chart, color in pbds_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        sys.reset(params["x_init"].clone(), v_init_sc0.clone())
        tasks = _create_trivial_pbds_tasks()
        pbds = PBDS(tasks, internal_manifold_info=sys.get_internal_manifold_info())
        r = run_pbds_trajectory(sys, pbds, n)
        results[label] = (r, color)

    # The four geometric curves -- (a) Proper N, (c) Proper S, (e) PBDS N,
    # (f) PBDS S -- all follow the same great circle and overlap exactly,
    # so stacking them as solid lines hides three of the four.  We draw
    # (a) as a solid base line and overlay (c), (e), (f) as sparse marker
    # scatters at staggered offsets along the trajectory, so each is
    # individually visible.  The flat curves (b), (d) diverge from the
    # geodesic and remain solid lines.
    line_styles = {
        "(a) Proper, North": ("-", 3.0),
        "(b) Flat, North": ("-", 2.5),
        "(d) Flat, South": ("-", 2.5),
    }
    # marker, stride, offset
    marker_styles = {
        "(c) Proper, South": ("o", 90, 0),
        "(e) PBDS, North": ("s", 90, 30),
        "(f) PBDS, South": ("D", 90, 60),
    }
    line_order = ["(a) Proper, North", "(b) Flat, North", "(d) Flat, South"]
    marker_order = ["(c) Proper, South", "(e) PBDS, North", "(f) PBDS, South"]

    # Combined two-panel figure with a single shared legend on top.  This
    # guarantees the panels render at the same height in LaTeX and avoids
    # duplicating the legend.  Layout (figure-coord y, top-down):
    #   [0.84, 1.00]  shared legend
    #   [0.18, 0.78]  panels (a) and (b) side by side
    #   [0.00, 0.10]  subfloat labels (a) (b)
    fig = plt.figure(figsize=(13, 6.5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)

    # --- Panel (a): 3D trajectories on S^2 ---
    plot_sphere_wireframe(ax1, alpha=0.08)
    for label in line_order:
        r, c = results[label]
        ls, lw = line_styles[label]
        _plot_traj_3d(ax1, r["positions"], c, label, lw=lw, ls=ls)
    for label in marker_order:
        r, c = results[label]
        marker, stride, offset = marker_styles[label]
        t = _traj_np(r["positions"])[offset::stride]
        ax1.scatter(
            t[:, 0],
            t[:, 1],
            t[:, 2],
            c=c,
            marker=marker,
            s=80,
            alpha=0.95,
            label=label,
            edgecolors="white",
            linewidths=0.8,
            zorder=10,
        )
    x_init_n = params["x_init"] / torch.norm(params["x_init"])
    ax1.scatter(
        *x_init_n.numpy(),
        color="green",
        s=180,
        marker="*",
        label="Start",
        edgecolors="black",
        linewidths=0.8,
        zorder=12,
    )
    ax1.set_box_aspect([1, 1, 1])
    ax1.view_init(elev=SPHERE_ELEV, azim=SPHERE_AZIM)
    try:
        ax1.set_proj_type("ortho")
    except Exception:
        pass
    ax1.set_axis_off()
    ax1.set_xlim([-1, 1])
    ax1.set_ylim([-1, 1])
    ax1.set_zlim([-1, 1])
    # Anchor the sphere axes in the left half [0.0, 0.5] x [0.10, 0.80],
    # then oversize to crop empty cube corners around the unit sphere.
    ax1.set_position([-0.05, 0.05, 0.60, 0.80])
    try:
        ax1.dist = 6.5
    except Exception:
        pass

    # --- Panel (b): embedding speed vs. time ---
    for label in line_order:
        r, c = results[label]
        ls, lw = line_styles[label]
        speeds = np.array([torch.norm(v).item() for v in r["velocities"]])
        t = np.arange(len(speeds)) * dt
        ax2.plot(t, speeds, color=c, lw=lw, ls=ls)  # no label: shared legend
    for label in marker_order:
        r, c = results[label]
        marker, stride, offset = marker_styles[label]
        speeds = np.array([torch.norm(v).item() for v in r["velocities"]])
        t = np.arange(len(speeds)) * dt
        ax2.scatter(
            t[offset::stride],
            speeds[offset::stride],
            c=c,
            marker=marker,
            s=60,
            alpha=0.95,
            edgecolors="white",
            linewidths=0.7,
            zorder=10,
        )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("$\\|\\dot{x}\\|$ (embedding speed)")
    ax2.grid(True, alpha=0.3)
    # Place panel (b) in the right half with margin for axis labels.
    ax2.set_position([0.58, 0.20, 0.39, 0.60])

    # Subfloat-style labels below each panel.  Positioned below the
    # x-axis label in panel (b) so they don't collide.
    fig.text(0.27, 0.02, "(a)", ha="center", fontsize=26)
    fig.text(0.77, 0.02, "(b)", ha="center", fontsize=26)

    # Single shared legend across the top spanning both panels.
    fig.legend(
        fontsize=22,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.99),
        frameon=True,
        handlelength=1.8,
        columnspacing=1.5,
        labelspacing=0.3,
        handletextpad=0.5,
        borderaxespad=0.4,
    )
    _save_or_show(fig, out_dir, "fig_scenario0_combined.pdf")


def generate_fig_scenario1_cbf(params, dt, duration, b, out_dir):
    """Fig 4: Scenario 1 - ECBF/BCBF metric dependence, direct SMCS.

    (a) ECBF, round metric
    (b) ECBF, flat metric
    (c) BCBF, round metric
    (d) BCBF, flat metric
    """
    print("  Generating Fig 4 (Scenario 1 CBF)...")
    n = int(duration / dt)
    xu = params["x_unsafe"]
    ru = 0.5
    goal = params["goal_emb"]
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    eps, delta = 1.0, 0.1
    N = ChartType.STEREO_NORTH
    round_m, round_c = s2_metric_tensor_torch, s2_christoffel_torch

    def _run(cbf_maker):
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=N,
            goal_emb=goal,
            integrator="rk4",
            dynamics_type=DynamicsType.SMCS,
        )
        sys.reset(params["x_init"].clone(), params["v_init"].clone())
        cbf = cbf_maker(sys)
        ff = make_direct_force_fn(sys, goal, b, True)
        return run_direct_trajectory(
            sys, ff, n, cbf=cbf, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru, goal_emb=goal
        )

    colors = {
        "(a) ECBF round": "#1f77b4",
        "(b) ECBF flat": "#ff7f0e",
        "(c) BCBF round": "#2ca02c",
        "(d) BCBF flat": "#d62728",
    }
    results = {}
    print("    Runs (a)-(d)...")
    results["(a) ECBF round"] = _run(lambda s: _make_chart_ecbf(s, xu, ru, kappa))
    results["(b) ECBF flat"] = _run(lambda s: _make_chart_ecbf(s, xu, ru, kappa))
    results["(c) BCBF round"] = _run(
        lambda s: _make_chart_bcbf(s, xu, ru, eps, delta, round_m, round_c)
    )
    results["(d) BCBF flat"] = _run(
        lambda s: _make_chart_bcbf(s, xu, ru, eps, delta, None, None)
    )

    # Panel (a): Combined ECBF + BCBF on one sphere
    fig_a = plt.figure(figsize=(6, 5.5), layout="constrained")
    ax1 = fig_a.add_subplot(111, projection="3d")
    plot_sphere_wireframe(ax1, alpha=0.06)
    plot_obstacle(ax1, xu, ru)
    for label in ["(a) ECBF round", "(b) ECBF flat", "(c) BCBF round", "(d) BCBF flat"]:
        _plot_traj_3d(ax1, results[label]["positions"], colors[label], label)

    plot_start_goal(ax1, params["x_init"], goal)
    ax1.legend(fontsize=8, loc="upper left")
    _finish_sphere(ax1)
    _save_or_show(fig_a, out_dir, "fig_scenario1_cbf_a.pdf")

    # Panel (b): h0(t)
    fig_b = plt.figure(figsize=(6, 4), layout="constrained")
    ax2 = fig_b.add_subplot(111)
    for label in ["(a) ECBF round", "(b) ECBF flat"]:
        _plot_h0(
            ax2, results[label]["barrier_values"], dt, colors[label], label, lw=1.5
        )
    for label in ["(c) BCBF round", "(d) BCBF flat"]:
        _plot_h0(
            ax2,
            results[label]["barrier_values"],
            dt,
            colors[label],
            label,
            lw=1.5,
            ls="--",
        )
    ax2.legend(fontsize=10, loc="upper right")
    _finish_h0(ax2)
    _save_or_show(fig_b, out_dir, "fig_scenario1_cbf_b.pdf")


def generate_fig_scenario2a(params, dt, duration, out_dir):
    """Fig 6: Scenario 2A - PBDS metric-agnosticism, 2-panel figure."""
    print("  Generating Fig 6 (Scenario 2A)...")
    _ensure_pbds_imports()
    n = int(duration / dt)
    _xu, _ru = params["x_unsafe"], params["r_unsafe"]
    configs = [
        ("(a) Flat, North", ChartType.STEREO_NORTH, DynamicsType.EUCLIDEAN, "#1f77b4"),
        ("(b) Proper, North", ChartType.STEREO_NORTH, DynamicsType.SMCS, "#ff7f0e"),
        ("(c) Flat, South", ChartType.STEREO_SOUTH, DynamicsType.EUCLIDEAN, "#2ca02c"),
    ]
    results = {}
    accel_data = {}
    for label, chart, dyn, color in configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=dyn,
        )
        sys.reset(params["x_init"].clone(), params["v_init"].clone())
        tasks = _create_pbds_tasks(params["goal_emb"])
        pbds = PBDS(tasks, internal_manifold_info=sys.get_internal_manifold_info())

        is_smcs = dyn == DynamicsType.SMCS
        positions, accels = [], []

        def accel_fn(p, v, _pbds=pbds, _smcs=is_smcs):
            dd = _pbds.compute_ddot_sigma_via_qp(
                p, v, suppress_qp_failure=True
            ).flatten()
            if _smcs:
                G = s2_christoffel_torch(p)
                dd_ctrl = dd + torch.einsum("kij,i,j->k", G, v, v)
                return dd_ctrl
            return dd

        a = accel_fn(sys.get_sigma(), sys.get_sigma_dot())
        for _ in range(n):
            x, v = sys.get_state()
            positions.append(x.clone())
            # Store the PBDS ddot_sigma (before compensation)
            dd = pbds.compute_ddot_sigma_via_qp(
                sys.get_sigma(), sys.get_sigma_dot(), suppress_qp_failure=True
            ).flatten()
            accels.append(dd.detach().clone())
            x_new, v_new, a = sys.step(a, accel_fn)
            pbds.clear_cache()
        results[label] = {"positions": positions, "color": color}
        accel_data[label] = accels

    # Panel (a): Trajectories
    fig_a = plt.figure(figsize=(6, 5.5), layout="constrained")
    ax1 = fig_a.add_subplot(111, projection="3d")
    plot_sphere_wireframe(ax1, alpha=0.08)
    for label, rd in results.items():
        _plot_traj_3d(ax1, rd["positions"], rd["color"], label)
    plot_start_goal(ax1, params["x_init"], params["goal_emb"])
    ax1.legend(fontsize=10, loc="upper left")
    _finish_sphere(ax1)
    _save_or_show(fig_a, out_dir, "fig_scenario2a_a.pdf")

    # Panel (b): ||ddot_sigma_flat - ddot_sigma_SMCS||
    fig_b = plt.figure(figsize=(6, 4), layout="constrained")
    ax2 = fig_b.add_subplot(111)
    labels_list = list(accel_data.keys())
    a_flat = accel_data[labels_list[0]]
    a_smcs = accel_data[labels_list[1]]
    diffs = [torch.norm(a1 - a2).item() for a1, a2 in zip(a_flat, a_smcs)]
    t = np.arange(len(diffs)) * dt
    ax2.plot(t, diffs, color="#1f77b4", lw=1.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel(
        "$\\|\\ddot{\\sigma}_{\\mathrm{flat}} - \\ddot{\\sigma}_{\\mathrm{SMCS}}\\|$"
    )
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(axis="y", style="scientific", scilimits=(-2, 2))
    _save_or_show(fig_b, out_dir, "fig_scenario2a_b.pdf")


def _compute_scenario2b_data(params, dt, duration):
    """Run all PBDS sims for Figure 2 panels (a) and (b).  Returns a dict
    suitable for caching with torch.save and feeding to the plotter."""
    _ensure_pbds_imports()
    # Longer duration for on-geodesic obstacle (same as steered action)
    n = int(max(duration, 30.0) / dt)
    # Scene matches steered action (Scenario 4): obstacle on start--goal geodesic
    x_init_raw = params["x_init"] / torch.norm(params["x_init"])
    goal = params["goal_emb"] / torch.norm(params["goal_emb"])
    xu = (x_init_raw + goal) / 2
    xu = xu / torch.norm(xu)
    ru = 0.5
    v_init = torch.zeros(3, dtype=DTYPE)
    # Small perpendicular offset to break symmetry (same as steered action)
    start_to_goal_dir = goal - (goal @ x_init_raw) * x_init_raw
    start_to_goal_dir = start_to_goal_dir / torch.norm(start_to_goal_dir)
    perp_emb = torch.linalg.cross(x_init_raw, start_to_goal_dir)
    perp_emb = perp_emb / torch.norm(perp_emb)
    x_init = x_init_raw + 0.08 * perp_emb
    x_init = x_init / torch.norm(x_init)
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    eps, delta = 1.0, 0.1
    N = ChartType.STEREO_NORTH
    SW = ChartType.SWITCHING
    round_m, round_c = s2_metric_tensor_torch, s2_christoffel_torch

    def _run_pbds(chart, cbf_task_maker, x_init_override=None, v_init_override=None):
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=goal,
            integrator="rk4",
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        x0 = x_init_override if x_init_override is not None else x_init.clone()
        v0 = v_init_override if v_init_override is not None else v_init.clone()
        sys.reset(x0, v0)
        tasks = _create_pbds_tasks(goal)
        cbf_task = cbf_task_maker(sys)
        pbds = PBDS(
            tasks,
            internal_manifold_info=sys.get_internal_manifold_info(),
            clf_cbf_tasks_list=[cbf_task],
        )
        return run_pbds_trajectory(sys, pbds, n, xu, ru, goal_emb=goal)

    # Run all 7 autonomous configurations in (i)..(vii) order.
    print("    Metric comparison (i)-(iii)...")
    res = {}
    res["i"] = _run_pbds(N, lambda s: _make_ecbf_task(s, xu, ru, kappa))
    res["ii"] = _run_pbds(
        N, lambda s: _make_bcbf_task(s, xu, ru, eps, delta, round_m, round_c)
    )
    res["iii"] = _run_pbds(
        N, lambda s: _make_bcbf_task(s, xu, ru, eps, delta, None, None)
    )

    print("    Chart switching (iv), (v)...")
    res["iv"] = _run_pbds(SW, lambda s: _make_ecbf_task(s, xu, ru, kappa))
    # Run (i) is also the fixed-chart reference for chart switching; we don't
    # re-run/re-plot it (it would just overlay the metric run with same color).
    res["v"] = _run_pbds(
        SW, lambda s: _make_bcbf_task(s, xu, ru, eps, delta, round_m, round_c)
    )

    print("    Recovery (vi), (vii)...")
    # Point 0.25 rad from obstacle center toward original start (inside r=0.5 boundary)
    tangent = x_init - (x_init @ xu) * xu
    tangent = tangent / torch.norm(tangent)
    x_recovery = xu * np.cos(0.25) + tangent * np.sin(0.25)
    # Distinct real eigenvalues at -3 and -8 (avoids the double-root case
    # where numerical eigendecomposition produces tiny complex residuals).
    kappa_rec = torch.tensor([24.0, 11.0], dtype=DTYPE)
    res["vi"] = _run_pbds(
        N,
        lambda s: _make_ecbf_task(s, xu, ru, kappa_rec),
        x_init_override=x_recovery.clone(),
    )
    res["vii"] = _run_pbds(
        N,
        lambda s: _make_bcbf_task(s, xu, ru, eps, delta, round_m, round_c),
        x_init_override=x_recovery.clone(),
    )

    return {
        "res": res,
        "x_init": x_init,
        "goal": goal,
        "xu": xu,
        "ru": ru,
        "x_recovery": x_recovery,
        "dt": dt,
    }


def generate_fig_scenario2b(params, dt, duration, out_dir, cache_path=None):
    """Fig: PBDS + CBF metric comparison, chart switching, and recovery, combined figure*.

    Metric comparison runs (fixed north chart):
        (a) ECBF
        (b) BCBF, round metric
        (c) BCBF, flat metric

    Chart switching runs (same params, SWITCHING chart):
        (i) ECBF with chart switching
        (ii) ECBF north-only reference
        (iii) BCBF (round) with chart switching

    Recovery runs (starting inside the obstacle):
        ECBF recovery - demonstrates safe set recovery
        BCBF recovery - demonstrates recovery with velocity-dependent margin

    Pass cache_path to skip the simulation when a cached run is available
    (so visual iteration on fonts/markers/layout is fast).
    """
    print("  Generating PBDS + CBF figure (metric + chart switching)...")
    d = _load_or_compute(
        cache_path,
        lambda: _compute_scenario2b_data(params, dt, duration),
        label="scenario 2b sim",
    )
    res = d["res"]
    x_init = d["x_init"]
    goal = d["goal"]
    xu = d["xu"]
    ru = d["ru"]
    x_recovery = d["x_recovery"]
    dt = d["dt"]

    keys_safe = ("i", "ii", "iii", "iv", "v")
    keys_recovery = ("vi", "vii")
    keys_all = keys_safe + keys_recovery

    # Panel (a): Single sphere with all runs.  No legend in the panel itself
    # -- a unified legend across panels (a)/(b)/(c) lives in fig_s2_legend.pdf.
    # Chart-switch runs (iv), (v) are drawn as marker overlays on top of (i)
    # and (ii) so that both the line trajectory and the chart-switch sample
    # points are readable.
    with plt.rc_context(_FIG2_RC):
        fig_a = plt.figure(figsize=(2.3, 2.3), layout="constrained")
        ax1 = fig_a.add_subplot(111, projection="3d")
        plot_sphere_wireframe(ax1, alpha=0.06)
        plot_obstacle(ax1, xu, ru, alpha=0.18)
        # Lines first (skip marker runs), then marker overlays last so they
        # render on top.
        line_order_a = ("ii", "iii", "i", "vi", "vii")
        for k in line_order_a:
            lbl, c, ls, lw = STYLE_S2[k]
            zo = 10 if k in ("i", "vii") else None
            _plot_traj_3d(
                ax1,
                res[k]["positions"],
                c,
                lbl,
                ls=ls,
                lw=lw * _FIG2_LW_SCALE,
                zorder=zo,
            )
        for k in ("iv", "v"):
            lbl, c, marker, _ = STYLE_S2[k]
            _scatter_traj_3d(
                ax1,
                res[k]["positions"],
                c,
                lbl,
                marker=marker,
                stride=20,
                size=18 * _FIG2_MARKER_SCALE,
                alpha=0.55,
                zorder=12,
            )
        plot_start_goal(ax1, x_init, goal)
        # Mark unsafe-set start with a black filled dot.
        x_rec_np = x_recovery.detach().cpu().numpy()
        ax1.scatter(
            x_rec_np[0],
            x_rec_np[1],
            x_rec_np[2],
            color="black",
            s=80 * _FIG2_MARKER_SCALE,
            marker="o",
            zorder=20,
            edgecolors="white",
            linewidths=0.6,
        )
        _finish_sphere(ax1, elev=5, azim=50)
        _save_or_show(fig_a, out_dir, "fig_s2_cbf_3d.pdf", bbox_inches=None)

    # Panel (b): h0(t) on top, geodesic distance to goal on bottom.  No legend
    # (curves share styles with panel (a); see fig_s2_legend.pdf).
    goal_norm = goal / torch.norm(goal)

    def _goal_distances(rr):
        return [geodesic_distance(x, goal_norm).item() for x in rr["positions"]]

    line_keys_b = [k for k in keys_all if k not in MARKER_RUNS]
    marker_keys_b = [k for k in keys_all if k in MARKER_RUNS]

    with plt.rc_context(_FIG2_RC):
        fig_b, (ax2, ax3) = plt.subplots(2, 1, figsize=(2.3, 2.3), layout="constrained")
        for k in line_keys_b:
            lbl, c, ls, lw = STYLE_S2[k]
            _plot_h0(
                ax2, res[k]["barrier_values"], dt, c, lbl, lw=lw * _FIG2_LW_SCALE, ls=ls
            )
        for k in marker_keys_b:
            lbl, c, marker, _ = STYLE_S2[k]
            _scatter_h0(
                ax2,
                res[k]["barrier_values"],
                dt,
                c,
                lbl,
                marker=marker,
                stride=20,
                size=14 * _FIG2_MARKER_SCALE,
                alpha=0.55,
            )
        ax2.axhspan(ax2.get_ylim()[0], 0, alpha=0.08, color="red")
        _finish_h0(ax2)
        for k in line_keys_b:
            lbl, c, ls, lw = STYLE_S2[k]
            gd = _goal_distances(res[k])
            _plot_h0(ax3, gd, dt, c, lbl, lw=lw * _FIG2_LW_SCALE, ls=ls)
        for k in marker_keys_b:
            lbl, c, marker, _ = STYLE_S2[k]
            gd = _goal_distances(res[k])
            _scatter_h0(
                ax3,
                gd,
                dt,
                c,
                lbl,
                marker=marker,
                stride=20,
                size=14 * _FIG2_MARKER_SCALE,
                alpha=0.55,
            )
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("$d(x, x_{\\mathrm{goal}})$ (rad)")
        ax3.grid(True, alpha=0.3)
        _save_or_show(fig_b, out_dir, "fig_s2_cbf_h0.pdf")


def generate_fig_scenario3_recovery(params, dt, duration, out_dir):
    """Recovery from outside safe set: ECBF (p=5) + BCBF (eps=1.0).
    Large obstacle covers both start and goal. System must exit unsafe region
    and converge as close to goal as possible without re-entering.
    Single figure: 1 sphere + 1 h0 panel, 2 runs."""
    print("  Generating recovery figure...")
    _ensure_pbds_imports()
    n = int(duration / dt)

    # Large obstacle centered between start and goal, covering both
    x_init = params["x_init"] / torch.norm(params["x_init"])
    goal = params["goal_emb"] / torch.norm(params["goal_emb"])
    xu_recovery = (x_init + goal) / 2
    xu_recovery = xu_recovery / torch.norm(xu_recovery)
    ru_recovery = 1.2  # covers both start (d~1.05) and goal (d~1.05)

    v_init = params["v_init"].clone()
    delta = 0.1

    results = {}

    # ECBF: p=5
    p = 5.0
    kappa = torch.tensor([p * p, 2 * p], dtype=DTYPE)
    sys = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.STEREO_SOUTH,
        goal_emb=goal,
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    sys.reset(x_init.clone(), v_init.clone())
    tasks = _create_pbds_tasks(goal)
    cbf_task = _make_ecbf_task(sys, xu_recovery, ru_recovery, kappa)
    pbds = PBDS(
        tasks,
        internal_manifold_info=sys.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task],
    )
    r = run_pbds_trajectory(sys, pbds, n, xu_recovery, ru_recovery)
    results["ECBF $p=5$"] = (r, "#1f77b4", "-")

    # BCBF: eps=1.0
    eps = 1.0
    sys = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.STEREO_SOUTH,
        goal_emb=goal,
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    sys.reset(x_init.clone(), v_init.clone())
    tasks = _create_pbds_tasks(goal)
    cbf_task = _make_bcbf_task(
        sys,
        xu_recovery,
        ru_recovery,
        eps,
        delta,
        s2_metric_tensor_torch,
        s2_christoffel_torch,
    )
    pbds = PBDS(
        tasks,
        internal_manifold_info=sys.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task],
    )
    r = run_pbds_trajectory(sys, pbds, n, xu_recovery, ru_recovery)
    results["BCBF $\\varepsilon=1$"] = (r, "#d62728", "--")

    # Panel (a): Sphere
    fig_a = plt.figure(figsize=(6, 5.5), layout="constrained")
    ax1 = fig_a.add_subplot(111, projection="3d")
    plot_sphere_wireframe(ax1, alpha=0.06)
    plot_obstacle(ax1, xu_recovery, ru_recovery)
    for label, (r, c, ls) in results.items():
        _plot_traj_3d(ax1, r["positions"], c, label, ls=ls)
    plot_start_goal(ax1, x_init, goal)
    ax1.legend(fontsize=10, loc="upper left")
    _finish_sphere(ax1)
    _save_or_show(fig_a, out_dir, "fig_scenario3_a.pdf")

    # Panel (b): h0(t)
    fig_b = plt.figure(figsize=(6, 4), layout="constrained")
    ax2 = fig_b.add_subplot(111)
    for label, (r, c, ls) in results.items():
        _plot_h0(ax2, r["barrier_values"], dt, c, label, ls=ls)
    ax2.axhspan(ax2.get_ylim()[0], 0, alpha=0.08, color="red")
    ax2.legend(fontsize=10, loc="lower right")
    _finish_h0(ax2)
    _save_or_show(fig_b, out_dir, "fig_scenario3_b.pdf")


def _compute_scenario4_data(params, dt, duration):
    """Run all PBDS-with-action sims for Figure 2 panel (c) and h0 plot.
    Returns a dict suitable for caching with torch.save."""
    _ensure_pbds_imports()
    from safepbds.pbds.pbds_task import ActionTask

    # Allow longer runs for trajectories that fight the autonomous bias
    sc4_duration = max(duration, 30.0)
    max_steps = int(sc4_duration / dt)
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    goal_threshold = 0.05

    # ------------------------------------------------------------------
    # Local helper: run PBDS with an action until goal reached
    # ------------------------------------------------------------------
    def _run_pbds_with_action(
        chart,
        goal,
        x_init,
        v_init,
        dt,
        max_steps,
        x_unsafe,
        r_unsafe,
        kappa,
        action_value,
        action_weight,
    ):
        """Run PBDS trajectory with an ActionTask.

        action_value: (2,) tensor (constant chart-space action),
                      callable(x, dot_x) -> (2,) tensor (dynamic action),
                      or None (autonomous).
        Terminates when goal is reached (distance < goal_threshold and low speed).
        Returns dict matching run_pbds_trajectory format.
        """
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=goal,
            integrator="rk4",
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        sys.reset(x_init.clone(), v_init.clone())

        tasks = _create_pbds_tasks(goal)
        cbf_task = _make_ecbf_task(sys, x_unsafe, r_unsafe, kappa)

        is_callable = callable(action_value)
        has_action = action_value is not None and (
            is_callable or torch.norm(action_value) > 1e-12
        )

        action_tasks = []
        if has_action:
            # Weight by the pullback metric (round S^2 metric in either
            # stereographic chart) so the QP penalty is chart-invariant.
            # Without this, the chart-Euclidean identity weight would yield
            # different optimal accelerations in the north and south charts
            # for the same embedding-space action direction.
            action_task = ActionTask(
                f=lambda sigma: sigma.flatten(),
                name="S2Action",
                parent_manifold=S2ManifoldType.SIGMA_SPACE,
                w_function=lambda x, dot_x: (
                    action_weight * s2_metric_tensor_torch(x.flatten()[:2])
                ),
                n=2,
            )
            action_tasks = [action_task]

        pbds = PBDS(
            tasks,
            internal_manifold_info=sys.get_internal_manifold_info(),
            clf_cbf_tasks_list=[cbf_task],
            action_tasks_list=action_tasks,
        )

        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)
        goal_norm = goal / torch.norm(goal)
        positions, velocities, barrier_values = [], [], []
        chart_coords, accelerations, goal_distances = [], [], []
        action_active_log = []
        action_active = [has_action]  # mutable flag for closure

        def accel_fn(p, v):
            if action_active[0]:
                if is_callable:
                    ad = {"S2Action": action_value}
                else:
                    ad = {
                        "S2Action": action_value.detach().cpu().numpy().reshape(-1, 1)
                    }
                a = pbds.compute_ddot_sigma_via_qp(
                    p,
                    v,
                    actions_dict=ad,
                    suppress_qp_failure=True,
                )
            else:
                a = pbds.compute_ddot_sigma_via_qp(
                    p,
                    v,
                    suppress_qp_failure=True,
                    use_direct_qp=True,
                )
            return a.flatten()

        a = accel_fn(sys.get_sigma(), sys.get_sigma_dot())

        for _ in range(max_steps):
            x, v = sys.get_state()
            positions.append(x.clone())
            velocities.append(v.clone())
            chart_coords.append(sys.get_sigma().clone())
            accelerations.append(a.clone())
            action_active_log.append(action_active[0])

            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values.append(h_val)
            d_goal = geodesic_distance(x, goal_norm).item()
            d_obs = geodesic_distance(x, x_unsafe_norm).item()
            goal_distances.append(d_goal)

            # Turn off action once past the obstacle (closer to goal than obstacle)
            if action_active[0] and d_goal < d_obs:
                action_active[0] = False

            # Stop when goal is reached
            speed = torch.norm(v).item()
            if d_goal < goal_threshold and speed < goal_threshold:
                break

            x_new, v_new, a = sys.step(a, accel_fn)
            pbds.clear_cache()

        return {
            "positions": positions,
            "velocities": velocities,
            "barrier_values": barrier_values,
            "chart_coords": chart_coords,
            "accelerations": accelerations,
            "goal_distances": goal_distances,
            "action_active": action_active_log,
            "final_position": positions[-1] if positions else None,
            "min_barrier": min(barrier_values) if barrier_values else None,
        }

    # ==================================================================
    # Setup: slightly offset start so autonomous picks one homotopy class
    # ==================================================================
    x_init = params["x_init"] / torch.norm(params["x_init"])
    goal = params["goal_emb"] / torch.norm(params["goal_emb"])
    v_init_zero = torch.zeros(3, dtype=DTYPE)

    # Obstacle on the geodesic between start and goal
    x_unsafe_sym = (x_init + goal) / 2
    x_unsafe_sym = x_unsafe_sym / torch.norm(x_unsafe_sym)
    r_unsafe_sym = 0.5

    # Slight perpendicular offset to start so the autonomous system
    # breaks symmetry and consistently picks one homotopy class.
    start_to_goal_dir = goal - (goal @ x_init) * x_init
    start_to_goal_dir = start_to_goal_dir / torch.norm(start_to_goal_dir)
    perp_emb = torch.linalg.cross(x_init, start_to_goal_dir)
    perp_emb = perp_emb / torch.norm(perp_emb)
    offset_amount = 0.08
    x_init_offset = x_init + offset_amount * perp_emb
    x_init_offset = x_init_offset / torch.norm(x_init_offset)

    # ==================================================================
    # Dynamic action callables: defined in embedding space, chart-invariant.
    # Each computes the desired embedding-space direction at the current
    # position, then maps to chart coords via the local Jacobian pseudoinverse.
    # ==================================================================
    xu_sym_norm = x_unsafe_sym / torch.norm(x_unsafe_sym)
    goal_norm_action = goal / torch.norm(goal)

    def _emb_to_chart_action(sigma_2d, direction_emb, magnitude, chart_to_emb_fn):
        """Map a unit embedding-space tangent direction to a chart-space action.

        Chart invariance: if direction_emb is unit and tangent at the current
        point, J_pinv @ direction_emb has unit *pullback* norm in any chart.
        Normalizing in chart-Euclidean would break chart invariance because
        the chart-Euclidean and pullback norms differ by the chart metric.
        """
        sigma_q = sigma_2d.detach().clone().requires_grad_(True)
        emb_q = chart_to_emb_fn(sigma_q)
        J_local = torch.zeros(3, 2, dtype=DTYPE)
        for dim_i in range(3):
            gr = torch.autograd.grad(emb_q[dim_i], sigma_q, retain_graph=True)[0]
            J_local[dim_i] = gr
        J_local = J_local.detach()
        J_pinv_local = torch.linalg.pinv(J_local)
        u_chart = (J_pinv_local @ direction_emb).detach()
        return magnitude * u_chart

    def make_perp_action_fn(sign, magnitude, chart_type):
        """Create a dynamic perpendicular-to-geodesic action (chart-invariant)."""
        if chart_type in (ChartType.STEREO_NORTH, ChartType.SWITCHING):
            c2e = S2DoubleIntegrator.chart_north_to_emb
        else:
            c2e = S2DoubleIntegrator.chart_south_to_emb

        def action_fn(x, dot_x, **kwargs):
            sigma = x.flatten()[:2]
            emb_pos = c2e(sigma.detach())
            emb_n = emb_pos / torch.norm(emb_pos)
            # Tangent toward goal, then take perpendicular via cross product
            g_dir = goal_norm_action - (goal_norm_action @ emb_n) * emb_n
            g_dir = g_dir / torch.norm(g_dir)
            perp_dir = sign * torch.linalg.cross(emb_n, g_dir)
            perp_dir = perp_dir / torch.norm(perp_dir)
            return _emb_to_chart_action(sigma, perp_dir, magnitude, c2e)

        return action_fn

    def make_toward_obs_action_fn(magnitude, chart_type):
        """Create a dynamic toward-obstacle action (chart-invariant)."""
        if chart_type in (ChartType.STEREO_NORTH, ChartType.SWITCHING):
            c2e = S2DoubleIntegrator.chart_north_to_emb
        else:
            c2e = S2DoubleIntegrator.chart_south_to_emb

        def action_fn(x, dot_x, **kwargs):
            sigma = x.flatten()[:2]
            emb_pos = c2e(sigma.detach())
            emb_n = emb_pos / torch.norm(emb_pos)
            direction = xu_sym_norm - (xu_sym_norm @ emb_n) * emb_n
            direction = direction / torch.norm(direction)
            return _emb_to_chart_action(sigma, direction, magnitude, c2e)

        return action_fn

    action_weight = 1.0
    N = ChartType.STEREO_NORTH

    # 4 runs on the north chart: (viii) autonomous, (ix)/(x) +/- u_perp,
    # (xi) u_unsafe; plus (xii) which repeats (x) on the south chart.
    runs = {}

    print("    Autonomous run (viii)...")
    runs["viii"] = _run_pbds_with_action(
        N,
        goal,
        x_init_offset,
        v_init_zero,
        dt,
        max_steps,
        x_unsafe_sym,
        r_unsafe_sym,
        kappa,
        None,
        action_weight,
    )
    print("    +u_perp ||u_perp||=1.0  (ix)...")
    runs["ix"] = _run_pbds_with_action(
        N,
        goal,
        x_init_offset,
        v_init_zero,
        dt,
        max_steps,
        x_unsafe_sym,
        r_unsafe_sym,
        kappa,
        make_perp_action_fn(+1.0, 1.0, N),
        action_weight,
    )
    print("    -u_perp ||u_perp||=1.0  (x)...")
    runs["x"] = _run_pbds_with_action(
        N,
        goal,
        x_init_offset,
        v_init_zero,
        dt,
        max_steps,
        x_unsafe_sym,
        r_unsafe_sym,
        kappa,
        make_perp_action_fn(-1.0, 1.0, N),
        action_weight,
    )
    print("    u_toward ||u||=10 (dynamic)  (xi)...")
    runs["xi"] = _run_pbds_with_action(
        N,
        goal,
        x_init_offset,
        v_init_zero,
        dt,
        max_steps,
        x_unsafe_sym,
        r_unsafe_sym,
        kappa,
        make_toward_obs_action_fn(10.0, N),
        action_weight,
    )
    print("    Chart invariance (-u_perp, south chart) (xii)...")
    S = ChartType.STEREO_SOUTH
    runs["xii"] = _run_pbds_with_action(
        S,
        goal,
        x_init_offset,
        v_init_zero,
        dt,
        max_steps,
        x_unsafe_sym,
        r_unsafe_sym,
        kappa,
        make_perp_action_fn(-1.0, 1.0, S),
        action_weight,
    )

    return {
        "runs": runs,
        "x_init_offset": x_init_offset,
        "goal": goal,
        "x_unsafe_sym": x_unsafe_sym,
        "r_unsafe_sym": r_unsafe_sym,
        "dt": dt,
    }


def generate_fig_scenario4_steered_action(
    params, dt, duration, out_dir, cache_path=None
):
    """Fig: Scenario 4 - Steered actions on S^2.

    (a) 3D sphere: obstacle on geodesic, autonomous + 2 magnitudes per homotopy
        class, with action vector arrows along trajectories
    (b) h0(t) for all runs

    Pass cache_path to skip the simulation when a cached run is available.
    """
    print("  Generating Scenario 4 (Steered Action)...")
    d = _load_or_compute(
        cache_path,
        lambda: _compute_scenario4_data(params, dt, duration),
        label="scenario 4 sim",
    )
    runs = d["runs"]
    x_init_offset = d["x_init_offset"]
    goal = d["goal"]
    x_unsafe_sym = d["x_unsafe_sym"]
    r_unsafe_sym = d["r_unsafe_sym"]
    dt = d["dt"]
    xu_sym_norm = x_unsafe_sym / torch.norm(x_unsafe_sym)
    goal_norm_action = goal / torch.norm(goal)

    keys_steered = ("viii", "ix", "x", "xi", "xii")

    # Panel (a): 3D sphere with trajectories and action arrows.  No legend in
    # the panel itself; the unified legend lives in fig_s2_legend.pdf.
    # (xii) is the south-chart chart-invariance overlay -- drawn as markers
    # over (x) so the underlying (x) line and the (xii) sample points are
    # both readable.
    with plt.rc_context(_FIG2_RC):
        fig_a = plt.figure(figsize=(2.3, 2.3), layout="constrained")
        ax_a = fig_a.add_subplot(111, projection="3d")
        plot_sphere_wireframe(ax_a, alpha=0.06)
        plot_obstacle(ax_a, x_unsafe_sym, r_unsafe_sym)
        line_order_steered = ("xi", "ix", "x", "viii")
        for k in line_order_steered:
            lbl, c, ls, lw = STYLE_S2[k]
            zo = 10 if k == "viii" else None
            _plot_traj_3d(
                ax_a,
                runs[k]["positions"],
                c,
                lbl,
                ls=ls,
                lw=lw * _FIG2_LW_SCALE,
                zorder=zo,
            )
        # (xii) marker overlay on (x).
        lbl_xii, c_xii, marker_xii, _ = STYLE_S2["xii"]
        _scatter_traj_3d(
            ax_a,
            runs["xii"]["positions"],
            c_xii,
            lbl_xii,
            marker=marker_xii,
            stride=20,
            size=18 * _FIG2_MARKER_SCALE,
            alpha=0.55,
            zorder=12,
        )
        plot_start_goal(ax_a, x_init_offset, goal)

        # Draw action arrows along each steered trajectory where action is active.
        arrow_interval = 80
        arrow_scale = 0.18
        arrow_alpha = 0.4

        def _draw_arrows(ax, key, direction_fn, active_frac=1.0):
            c = STYLE_S2[key][1]
            rr = runs[key]
            traj = rr["positions"]
            active_log = rr["action_active"]
            total_active = sum(active_log)
            cutoff = int(active_frac * total_active)
            drawn = 0
            for idx in range(0, len(traj), arrow_interval):
                if not active_log[idx]:
                    continue
                drawn += arrow_interval
                if drawn > cutoff:
                    break
                pos = traj[idx].detach()
                pos_norm = pos / torch.norm(pos)
                d = direction_fn(pos_norm)
                d_np = d.cpu().numpy()
                p_np = pos.cpu().numpy()
                ax.quiver(
                    p_np[0],
                    p_np[1],
                    p_np[2],
                    d_np[0] * arrow_scale,
                    d_np[1] * arrow_scale,
                    d_np[2] * arrow_scale,
                    color=c,
                    arrow_length_ratio=0.3,
                    linewidth=1.5 * _FIG2_LW_SCALE,
                    alpha=arrow_alpha,
                )

        def _perp_dir(pos_norm, sign):
            g_dir = goal_norm_action - (goal_norm_action @ pos_norm) * pos_norm
            g_dir = g_dir / torch.norm(g_dir)
            p = sign * torch.linalg.cross(pos_norm, g_dir)
            return p / torch.norm(p)

        def _toward_obs_dir(pos_norm):
            d = xu_sym_norm - (xu_sym_norm @ pos_norm) * pos_norm
            return d / torch.norm(d)

        _draw_arrows(ax_a, "ix", lambda pn: _perp_dir(pn, +1.0))
        _draw_arrows(ax_a, "x", lambda pn: _perp_dir(pn, -1.0))
        _draw_arrows(ax_a, "xi", _toward_obs_dir, active_frac=0.55)
        # No (xii) arrows: (xii) is the chart-invariance overlay of (x); arrows
        # would double-stamp on the same points.

        _finish_sphere(ax_a, elev=5, azim=50)
        _save_or_show(fig_a, out_dir, "fig_s2_steered_3d.pdf", bbox_inches=None)

    # Panel (h0): no legend (see fig_s2_legend.pdf).
    fig_b = plt.figure(figsize=(6, 4), layout="constrained")
    ax_b = fig_b.add_subplot(111)
    for k in keys_steered:
        if k in MARKER_RUNS:
            continue
        lbl, c, ls, lw = STYLE_S2[k]
        _plot_h0(ax_b, runs[k]["barrier_values"], dt, c, lbl, lw=lw, ls=ls)
    for k in keys_steered:
        if k not in MARKER_RUNS:
            continue
        lbl, c, marker, _ = STYLE_S2[k]
        _scatter_h0(
            ax_b,
            runs[k]["barrier_values"],
            dt,
            c,
            lbl,
            marker=marker,
            stride=20,
            size=22,
        )
    _finish_h0(ax_b)
    _save_or_show(fig_b, out_dir, "fig_s2_steered_h0.pdf")


def generate_fig_s2_legend(out_dir):
    """Generate fig_s2_legend.pdf -- a unified legend for figure 2 in the
    paper.  Lays out one swatch per Table II run (i)..(xii) (plus Start,
    Goal, Unsafe start markers), which is shared across panels (a), (b),
    and (c) so the individual panels can drop their internal legends.
    """
    print("  Generating unified legend (figure 2)...")

    handles = []
    for k in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"):
        lbl, c, ls_or_marker, lw = STYLE_S2[k]
        if k in MARKER_RUNS:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=ls_or_marker,
                    color=c,
                    ls="",
                    markersize=5,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    label=lbl,
                )
            )
        else:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=c,
                    ls=ls_or_marker,
                    lw=lw * _FIG2_LW_SCALE,
                    label=lbl,
                )
            )
    # Markers
    handles.append(
        Line2D([0], [0], marker="o", color="green", markersize=6, ls="", label="Start")
    )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="gold",
            markersize=9,
            ls="",
            markeredgecolor="black",
            markeredgewidth=0.5,
            label="Goal",
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="black",
            markersize=6,
            ls="",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="Unsafe start",
        )
    )

    # 5 columns x 3 rows fits 15 entries cleanly.  Sized for IEEE \textwidth
    # (~7.16 in) at native scale; text at 6 pt sits below the caption
    # (\footnotesize, 8 pt) and matches the panel tick-label size.
    with plt.rc_context(_FIG2_RC):
        fig = plt.figure(figsize=(7.0, 0.55), layout="constrained")
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.legend(
            handles=handles,
            loc="center",
            ncol=5,
            fontsize=6,
            frameon=True,
            framealpha=0.95,
            handlelength=2.0,
            columnspacing=1.5,
            handletextpad=0.4,
            labelspacing=0.3,
            borderpad=0.3,
        )
        _save_or_show(fig, out_dir, "fig_s2_legend.pdf")


# ============================================================================
# Metrics experiment (from run_s2_experiments.py)
# ============================================================================


def _run_metrics_scenario0(params):
    """Compute max trajectory divergence for chart invariance (Scenario 0)."""
    _ensure_pbds_imports()

    print("=" * 60)
    print("Scenario 0: Chart Invariance Metrics")
    print("=" * 60)

    dt = 0.01
    n = int(5.0 / dt)
    v_init = torch.tensor([0.0, 0.5, 0.3], dtype=DTYPE)

    def zero_force(p, v):
        return torch.zeros_like(p)

    direct_configs = [
        ("(a) Proper, North", DynamicsType.SMCS, ChartType.STEREO_NORTH),
        ("(b) Flat, North", DynamicsType.EUCLIDEAN, ChartType.STEREO_NORTH),
        ("(c) Proper, South", DynamicsType.SMCS, ChartType.STEREO_SOUTH),
        ("(d) Flat, South", DynamicsType.EUCLIDEAN, ChartType.STEREO_SOUTH),
    ]

    results = {}
    for label, dyn, chart in direct_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=dyn,
        )
        sys.reset(params["x_init"].clone(), v_init.clone())
        r = run_direct_trajectory(sys, zero_force, n)
        results[label] = r
        print(f"  Ran {label}: {len(r['positions'])} steps")

    # Trivial PBDS runs
    pbds_configs = [
        ("(e) PBDS, North", ChartType.STEREO_NORTH),
        ("(f) PBDS, South", ChartType.STEREO_SOUTH),
    ]
    for label, chart in pbds_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        sys.reset(params["x_init"].clone(), v_init.clone())
        tasks = _create_trivial_pbds_tasks()
        pbds = PBDS(tasks, internal_manifold_info=sys.get_internal_manifold_info())
        r = run_pbds_trajectory(sys, pbds, n)
        results[label] = r
        print(f"  Ran {label}: {len(r['positions'])} steps")

    proper_diff = trajectory_diff(
        results["(a) Proper, North"]["positions"],
        results["(c) Proper, South"]["positions"],
    )
    flat_diff = trajectory_diff(
        results["(b) Flat, North"]["positions"], results["(d) Flat, South"]["positions"]
    )
    pbds_diff = trajectory_diff(
        results["(e) PBDS, North"]["positions"], results["(f) PBDS, South"]["positions"]
    )
    pbds_vs_proper = trajectory_diff(
        results["(e) PBDS, North"]["positions"],
        results["(a) Proper, North"]["positions"],
    )

    print()
    print("Results:")
    print(f"  Proper SMCS  (a) vs (c): max ||emb_N - emb_S|| = {proper_diff:.4e}")
    print(f"  Flat         (b) vs (d): max ||emb_N - emb_S|| = {flat_diff:.4e}")
    print(f"  Trivial PBDS (e) vs (f): max ||emb_N - emb_S|| = {pbds_diff:.4e}")
    print(f"  PBDS vs SMCS (e) vs (a): max ||emb||            = {pbds_vs_proper:.4e}")
    print()
    return proper_diff, flat_diff, pbds_diff, pbds_vs_proper


def _run_metrics_scenario1(params):
    """Compute min h_0(t) for each of the 10 CBF runs (Scenario 1)."""
    from safepbds.utils.s2_experiment_utils import (
        make_chart_ecbf,
        make_chart_bcbf,
    )

    print("=" * 60)
    print("Scenario 1: ECBF / BCBF Conservatism Metrics")
    print("=" * 60)

    dt = params["dt"]
    n = int(params["duration"] / dt)
    b = params["b"]
    xu, ru = params["x_unsafe"], params["r_unsafe"]
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    eps, delta = 1.0, 0.1

    ecbf_configs = [
        ("(a) chart,N", ChartType.STEREO_NORTH),
        ("(b) chart,S", ChartType.STEREO_SOUTH),
        ("(c) emb,N", ChartType.STEREO_NORTH),
        ("(d) emb,S", ChartType.STEREO_SOUTH),
    ]
    ecbf_res = {}
    for label, chart in ecbf_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.SMCS,
        )
        sys.reset(params["x_init"].clone(), params["v_init"].clone())
        cbf = make_chart_ecbf(sys, xu, ru, kappa)
        ff = make_direct_force_fn(sys, params["goal_emb"], b, True)
        ecbf_res[label] = run_direct_trajectory(
            sys, ff, n, cbf=cbf, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru
        )
        print(f"  Ran ECBF {label}")

    bcbf_configs = [
        (
            "(e) round,N",
            ChartType.STEREO_NORTH,
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        ),
        (
            "(f) round,S",
            ChartType.STEREO_SOUTH,
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        ),
        ("(g) flat,N", ChartType.STEREO_NORTH, None, None),
        ("(h) flat,S", ChartType.STEREO_SOUTH, None, None),
        (
            "(i) emb,N",
            ChartType.STEREO_NORTH,
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        ),
        (
            "(j) emb,S",
            ChartType.STEREO_SOUTH,
            s2_metric_tensor_torch,
            s2_christoffel_torch,
        ),
    ]
    bcbf_res = {}
    for label, chart, mfn, cfn in bcbf_configs:
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.SMCS,
        )
        sys.reset(params["x_init"].clone(), params["v_init"].clone())
        cbf = make_chart_bcbf(
            sys,
            xu,
            ru,
            eps,
            delta,
            mfn,
            cfn,
            dynamics_christoffel_fn=s2_christoffel_torch,
        )
        ff = make_direct_force_fn(sys, params["goal_emb"], b, True)
        bcbf_res[label] = run_direct_trajectory(
            sys, ff, n, cbf=cbf, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru
        )
        print(f"  Ran BCBF {label}")

    print()
    print("Results: min h_0(t) for each CBF run")
    print("-" * 50)
    print(f"  {'Run':<20s} {'Type':<8s} {'Metric':<12s} {'min h_0':>12s}")
    print("-" * 50)

    all_min_h0 = {}
    for label, r in ecbf_res.items():
        min_h = min(r["barrier_values"])
        all_min_h0[label] = min_h
        print(f"  {label:<20s} {'ECBF':<8s} {'---':<12s} {min_h:>12.6f}")

    for label, r in bcbf_res.items():
        min_h = min(r["barrier_values"])
        all_min_h0[label] = min_h
        if "round" in label:
            metric_str = "Round"
        elif "flat" in label:
            metric_str = "Flat"
        elif "emb" in label:
            metric_str = "Euclidean"
        else:
            metric_str = "---"
        print(f"  {label:<20s} {'BCBF':<8s} {metric_str:<12s} {min_h:>12.6f}")

    print("-" * 50)
    print()
    return all_min_h0


def run_metrics_experiment(args):
    """Run Scenario 0 + Scenario 1 quantitative metrics."""
    params = get_default_scenario_params()
    proper_diff, flat_diff, pbds_diff, pbds_vs_proper = _run_metrics_scenario0(params)
    all_min_h0 = _run_metrics_scenario1(params)

    print("=" * 60)
    print("Summary for evaluation.tex")
    print("=" * 60)
    print()
    print("Scenario 0 (chart invariance):")
    print(f"  Proper SMCS max divergence:  {proper_diff:.2e}")
    print(f"  Flat max divergence:          {flat_diff:.2e}")
    print(f"  Trivial PBDS max divergence:  {pbds_diff:.2e}")
    print(f"  PBDS vs Proper max divergence:{pbds_vs_proper:.2e}")
    print()
    print("Scenario 1 (ECBF/BCBF conservatism):")
    for label, val in all_min_h0.items():
        print(f"  {label}: min h_0 = {val:.6f}")
    print()
    print("Done.")


# ============================================================================
# Chart-switch experiment (from run_s2_experiments.py)
# ============================================================================


def _get_chart_switch_params():
    """Scenario parameters: trajectory passes near north pole, forcing chart switching."""
    x_init = torch.tensor([0.3, 0.3, -0.5], dtype=DTYPE)
    x_init = x_init / torch.norm(x_init)

    goal_emb = torch.tensor([-0.3, 0.3, 0.8], dtype=DTYPE)
    goal_emb = goal_emb / torch.norm(goal_emb)

    x_unsafe = torch.tensor([0.0, 0.5, 0.3], dtype=DTYPE)
    x_unsafe = x_unsafe / torch.norm(x_unsafe)

    v_init = torch.tensor([0.0, 0.2, 0.5], dtype=DTYPE)

    return {
        "x_init": x_init,
        "v_init": v_init,
        "goal_emb": goal_emb,
        "x_unsafe": x_unsafe,
        "r_unsafe": 0.3,
        "b": 4.0,
    }


def _run_direct_with_chart_tracking(
    system, force_fn, num_steps, cbf=None, cbf_n_dims=2, x_unsafe=None, r_unsafe=0.0
):
    """Run direct trajectory, recording chart identity at each step."""
    from safepbds.systems.sphere_double_integrator import S2DoubleIntegrator as _S

    positions = []
    velocities = []
    barrier_values = []
    chart_coords = []
    accelerations = []
    chart_history = []
    chart_coords_north = []
    chart_coords_south = []

    x_unsafe_norm = None
    if x_unsafe is not None:
        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def accel_fn(p, v):
        u_nominal = force_fn(p, v)
        if cbf is not None:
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
        chart_history.append(system._current_chart)

        p_south = _S.emb_to_chart_south(x)
        p_north = _S.emb_to_chart_north(x)
        chart_coords_south.append(p_south.clone())
        chart_coords_north.append(p_north.clone())

        if x_unsafe_norm is not None:
            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values.append(h_val)

        x_new, v_new, a = system.step(a, accel_fn)

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "chart_coords": chart_coords,
        "accelerations": accelerations,
        "chart_history": chart_history,
        "chart_coords_south": chart_coords_south,
        "chart_coords_north": chart_coords_north,
        "final_position": positions[-1] if positions else None,
        "min_barrier": min(barrier_values) if barrier_values else None,
    }


def _run_pbds_with_chart_tracking(system, pbds, num_steps, x_unsafe=None, r_unsafe=0.0):
    """Run PBDS trajectory, recording chart identity at each step."""
    from safepbds.systems.sphere_double_integrator import S2DoubleIntegrator as _S

    positions = []
    velocities = []
    barrier_values = []
    chart_coords = []
    accelerations = []
    chart_history = []
    chart_coords_north = []
    chart_coords_south = []

    x_unsafe_norm = None
    if x_unsafe is not None:
        x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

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
        chart_history.append(system._current_chart)

        p_south = _S.emb_to_chart_south(x)
        p_north = _S.emb_to_chart_north(x)
        chart_coords_south.append(p_south.clone())
        chart_coords_north.append(p_north.clone())

        if x_unsafe_norm is not None:
            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values.append(h_val)

        x_new, v_new, a = system.step(a, accel_fn)
        pbds.clear_cache()

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "chart_coords": chart_coords,
        "accelerations": accelerations,
        "chart_history": chart_history,
        "chart_coords_south": chart_coords_south,
        "chart_coords_north": chart_coords_north,
        "final_position": positions[-1] if positions else None,
        "min_barrier": min(barrier_values) if barrier_values else None,
    }


def _compute_overlap_consistency(result):
    """Max embedding divergence between north and south chart representations."""
    from safepbds.systems.sphere_double_integrator import S2DoubleIntegrator as _S

    max_div = 0.0
    for p_s, p_n in zip(result["chart_coords_south"], result["chart_coords_north"]):
        x_from_south = _S.chart_south_to_emb(p_s)
        x_from_north = _S.chart_north_to_emb(p_n)
        div = torch.norm(x_from_south - x_from_north).item()
        if div > max_div:
            max_div = div
    return max_div


def _find_switch_indices(chart_history):
    """Find step indices where chart transitions occur."""
    switches = []
    for i in range(1, len(chart_history)):
        if chart_history[i] != chart_history[i - 1]:
            switches.append(i)
    return switches


def _cs_create_pbds_tasks(goal_emb):
    """Create attractor + damping PBDS tasks for S^2 chart switching."""
    from safepbds.utils.s2_experiment_utils import ensure_pbds_imports, get_pbds_classes

    ensure_pbds_imports()
    _, AttractorPBDSTask_, DampingPBDSTask_, _, S2ManifoldType_ = get_pbds_classes()
    gn = goal_emb / torch.norm(goal_emb)
    att = AttractorPBDSTask_(
        f=lambda x: torch.norm(x.flatten() - gn).view(1),
        name="Attr",
        parent_manifold=S2ManifoldType_.EMBEDDING_SPACE,
        w_scale=1.0,
    )
    dmp = DampingPBDSTask_(
        f=lambda x: x.flatten(),
        name="Damp",
        parent_manifold=S2ManifoldType_.EMBEDDING_SPACE,
        w_scale=1.0,
        damping_factor=4.0,
    )
    return [att, dmp]


def _cs_make_ecbf_clf_task(sys, x_unsafe, r_unsafe, kappa):
    """Wrap an ECBF as a CLFCBFTask for use in a PBDS tree."""
    from safepbds.utils.s2_experiment_utils import (
        ensure_pbds_imports,
        get_pbds_classes,
        make_chart_ecbf,
    )

    ensure_pbds_imports()
    _, _, _, CLFCBFTask_, S2ManifoldType_ = get_pbds_classes()
    ecbf = make_chart_ecbf(sys, x_unsafe, r_unsafe, kappa)
    return CLFCBFTask_(
        f=lambda s: s.flatten(),
        control_fn=ecbf,
        name="ECBF",
        parent_manifold=S2ManifoldType_.SIGMA_SPACE,
    )


def _cs_make_bcbf_clf_task(
    sys, x_unsafe, r_unsafe, eps, delta, metric_fn=None, christoffel_fn=None
):
    """Wrap a BCBF as a CLFCBFTask for use in a PBDS tree."""
    from safepbds.utils.s2_experiment_utils import (
        ensure_pbds_imports,
        get_pbds_classes,
        make_chart_bcbf,
    )

    ensure_pbds_imports()
    _, _, _, CLFCBFTask_, S2ManifoldType_ = get_pbds_classes()
    bcbf = make_chart_bcbf(
        sys, x_unsafe, r_unsafe, eps, delta, metric_fn, christoffel_fn
    )
    return CLFCBFTask_(
        f=lambda s: s.flatten(),
        control_fn=bcbf,
        name="BCBF",
        parent_manifold=S2ManifoldType_.SIGMA_SPACE,
    )


def _generate_fig_scenario1_chart_switch(params, dt, n, out_dir):
    """Generate fig_scenario1_chart_switch.pdf (direct SMCS, Sec V.B.3)."""
    from safepbds.utils.s2_experiment_utils import (
        make_chart_ecbf,
        make_chart_bcbf,
        finish_sphere,
        finish_h0,
        plot_h0,
        plot_traj_3d,
        traj_np,
    )

    print("  Generating fig_scenario1_chart_switch.pdf ...")
    xu, ru = params["x_unsafe"], params["r_unsafe"]
    b = params["b"]
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    eps, delta = 1.0, 0.1

    colors = {"(a)": "#1f77b4", "(b)": "#ff7f0e", "(c)": "#2ca02c"}

    sys_a = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.SWITCHING,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.SMCS,
    )
    sys_a.reset(params["x_init"].clone(), params["v_init"].clone())
    cbf_a = make_chart_ecbf(sys_a, xu, ru, kappa)
    ff_a = make_direct_force_fn(sys_a, params["goal_emb"], b, True)
    res_a = _run_direct_with_chart_tracking(
        sys_a, ff_a, n, cbf=cbf_a, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru
    )

    sys_b = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.STEREO_NORTH,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.SMCS,
    )
    sys_b.reset(params["x_init"].clone(), params["v_init"].clone())
    cbf_b = make_chart_ecbf(sys_b, xu, ru, kappa)
    ff_b = make_direct_force_fn(sys_b, params["goal_emb"], b, True)
    res_b = _run_direct_with_chart_tracking(
        sys_b, ff_b, n, cbf=cbf_b, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru
    )

    sys_c = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.SWITCHING,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.SMCS,
    )
    sys_c.reset(params["x_init"].clone(), params["v_init"].clone())
    cbf_c = make_chart_bcbf(
        sys_c, xu, ru, eps, delta, s2_metric_tensor_torch, s2_christoffel_torch
    )
    ff_c = make_direct_force_fn(sys_c, params["goal_emb"], b, True)
    res_c = _run_direct_with_chart_tracking(
        sys_c, ff_c, n, cbf=cbf_c, cbf_n_dims=2, x_unsafe=xu, r_unsafe=ru
    )

    oc_ecbf = _compute_overlap_consistency(res_a)
    oc_bcbf = _compute_overlap_consistency(res_c)
    switches_a = _find_switch_indices(res_a["chart_history"])
    switches_c = _find_switch_indices(res_c["chart_history"])

    print(f"    ECBF switches at steps: {switches_a}")
    print(f"    BCBF switches at steps: {switches_c}")
    print(f"    Overlap consistency ECBF (Sec V.B): {oc_ecbf:.2e}")
    print(f"    Overlap consistency BCBF (Sec V.B): {oc_bcbf:.2e}")

    fig = plt.figure(figsize=(16, 4.0))

    ax1 = fig.add_subplot(141, projection="3d")
    plot_sphere_wireframe(ax1, alpha=0.06)
    plot_obstacle(ax1, xu, ru)
    plot_traj_3d(ax1, res_a["positions"], colors["(a)"], "(a) ECBF switch")
    plot_traj_3d(ax1, res_c["positions"], colors["(c)"], "(c) BCBF switch", ls="--")
    plot_start_goal(ax1, params["x_init"], params["goal_emb"])
    traj_a_np = traj_np(res_a["positions"])
    for si in switches_a:
        if si < len(traj_a_np):
            ax1.scatter(
                traj_a_np[si, 0],
                traj_a_np[si, 1],
                traj_a_np[si, 2],
                color="red",
                s=60,
                marker="D",
                zorder=10,
            )
    traj_c_np = traj_np(res_c["positions"])
    for si in switches_c:
        if si < len(traj_c_np):
            ax1.scatter(
                traj_c_np[si, 0],
                traj_c_np[si, 1],
                traj_c_np[si, 2],
                color="darkred",
                s=40,
                marker="s",
                zorder=10,
            )
    ax1.legend(fontsize=5, loc="upper left")
    finish_sphere(ax1, "(a) Trajectories with switch points")

    ax2 = fig.add_subplot(142)
    t_arr = np.arange(n) * dt
    norms_south_a = [torch.norm(p).item() for p in res_a["chart_coords_south"]]
    norms_north_a = [torch.norm(p).item() for p in res_a["chart_coords_north"]]
    ax2.plot(t_arr, norms_south_a, color="#1f77b4", lw=1.5, label="$\\|y_S(t)\\|$ (a)")
    ax2.plot(t_arr, norms_north_a, color="#ff7f0e", lw=1.5, label="$\\|y_N(t)\\|$ (a)")
    for si in switches_a:
        ax2.axvline(si * dt, color="red", ls=":", lw=1.0, alpha=0.7)
    ax2.set_xlabel("Time (s)", fontsize=9)
    ax2.set_ylabel("Chart coordinate norm", fontsize=9)
    ax2.set_title("(b) Chart norms and switch events", fontsize=10)
    ax2.legend(fontsize=6)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(143)
    plot_h0(ax3, res_a["barrier_values"], dt, colors["(a)"], "(a) ECBF switch")
    plot_h0(ax3, res_b["barrier_values"], dt, colors["(b)"], "(b) ECBF north")
    plot_h0(ax3, res_c["barrier_values"], dt, colors["(c)"], "(c) BCBF switch")
    ax3.legend(fontsize=6)
    finish_h0(ax3, "(c) $h_0(t)$ -- all safe")

    max_emb_diff = trajectory_diff(res_a["positions"], res_b["positions"])
    print(f"    Max embedding diff (a) vs (b): {max_emb_diff:.2e}")

    ax4 = fig.add_subplot(144)
    ax4.axis("off")
    ax4.set_title("(d) Switching vs reference", fontsize=10)
    ax4.text(
        0.5,
        0.6,
        "Max embedding difference\n(a) ECBF switch vs (b) ECBF north:",
        ha="center",
        va="center",
        fontsize=9,
        transform=ax4.transAxes,
    )
    ax4.text(
        0.5,
        0.35,
        f"{max_emb_diff:.2e}",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#1f77b4",
        transform=ax4.transAxes,
    )
    ax4.text(
        0.5,
        0.15,
        "(chart-invariant: should be near machine eps)",
        ha="center",
        va="center",
        fontsize=7,
        color="gray",
        transform=ax4.transAxes,
    )

    plt.tight_layout()
    path = os.path.join(out_dir, "fig_scenario1_chart_switch.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")
    return oc_ecbf, oc_bcbf


def _generate_fig_scenario2c_chart_switch(params, dt, n, out_dir):
    """Generate fig_scenario2c_chart_switch.pdf (PBDS + CBF chart switching)."""
    from safepbds.utils.s2_experiment_utils import (
        ensure_pbds_imports,
        get_pbds_classes,
        finish_sphere,
        finish_h0,
        plot_h0,
        plot_traj_3d,
        traj_np,
    )

    print("  Generating fig_scenario2c_chart_switch.pdf ...")
    ensure_pbds_imports()
    PBDS_, _, _, _, _ = get_pbds_classes()

    xu, ru = params["x_unsafe"], params["r_unsafe"]
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)
    eps, delta = 1.0, 0.1

    colors = {"(i)": "#1f77b4", "(ii)": "#ff7f0e", "(iii)": "#2ca02c"}

    # (i) ECBF with chart switching
    sys_i = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.SWITCHING,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    sys_i.reset(params["x_init"].clone(), params["v_init"].clone())
    tasks_i = _cs_create_pbds_tasks(params["goal_emb"])
    cbf_task_i = _cs_make_ecbf_clf_task(sys_i, xu, ru, kappa)
    pbds_i = PBDS_(
        tasks_i,
        internal_manifold_info=sys_i.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task_i],
    )
    res_i = _run_pbds_with_chart_tracking(sys_i, pbds_i, n, x_unsafe=xu, r_unsafe=ru)

    # (ii) ECBF north pole only (reference)
    sys_ii = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.STEREO_NORTH,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    sys_ii.reset(params["x_init"].clone(), params["v_init"].clone())
    tasks_ii = _cs_create_pbds_tasks(params["goal_emb"])
    cbf_task_ii = _cs_make_ecbf_clf_task(sys_ii, xu, ru, kappa)
    pbds_ii = PBDS_(
        tasks_ii,
        internal_manifold_info=sys_ii.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task_ii],
    )
    res_ii = _run_pbds_with_chart_tracking(sys_ii, pbds_ii, n, x_unsafe=xu, r_unsafe=ru)

    # (iii) BCBF (round metric) with chart switching
    sys_iii = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.SWITCHING,
        goal_emb=params["goal_emb"],
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    sys_iii.reset(params["x_init"].clone(), params["v_init"].clone())
    tasks_iii = _cs_create_pbds_tasks(params["goal_emb"])
    cbf_task_iii = _cs_make_bcbf_clf_task(
        sys_iii, xu, ru, eps, delta, s2_metric_tensor_torch, s2_christoffel_torch
    )
    pbds_iii = PBDS_(
        tasks_iii,
        internal_manifold_info=sys_iii.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task_iii],
    )
    res_iii = _run_pbds_with_chart_tracking(
        sys_iii, pbds_iii, n, x_unsafe=xu, r_unsafe=ru
    )

    oc_ecbf = _compute_overlap_consistency(res_i)
    oc_bcbf = _compute_overlap_consistency(res_iii)
    switches_i = _find_switch_indices(res_i["chart_history"])
    switches_iii = _find_switch_indices(res_iii["chart_history"])

    print(f"    ECBF switches at steps: {switches_i}")
    print(f"    BCBF switches at steps: {switches_iii}")
    print(f"    Overlap consistency ECBF: {oc_ecbf:.2e}")
    print(f"    Overlap consistency BCBF: {oc_bcbf:.2e}")

    fig = plt.figure(figsize=(16, 4.0), layout="constrained")
    subfigs = fig.subfigures(1, 4, width_ratios=[1, 1, 1, 0.6])

    ax1 = subfigs[0].add_subplot(111, projection="3d")
    plot_sphere_wireframe(ax1, alpha=0.06)
    plot_obstacle(ax1, xu, ru)
    plot_traj_3d(ax1, res_i["positions"], colors["(i)"], "(i) ECBF switch")
    plot_traj_3d(
        ax1, res_iii["positions"], colors["(iii)"], "(iii) BCBF switch", ls="--"
    )
    plot_start_goal(ax1, params["x_init"], params["goal_emb"])
    traj_i_np = traj_np(res_i["positions"])
    for si in switches_i:
        if si < len(traj_i_np):
            ax1.scatter(
                traj_i_np[si, 0],
                traj_i_np[si, 1],
                traj_i_np[si, 2],
                color="red",
                s=60,
                marker="D",
                zorder=10,
            )
    traj_iii_np = traj_np(res_iii["positions"])
    for si in switches_iii:
        if si < len(traj_iii_np):
            ax1.scatter(
                traj_iii_np[si, 0],
                traj_iii_np[si, 1],
                traj_iii_np[si, 2],
                color="darkred",
                s=40,
                marker="s",
                zorder=10,
            )
    ax1.legend(fontsize=5, loc="upper left")
    finish_sphere(ax1, "(a) PBDS trajectories with switches")

    ax2 = subfigs[1].add_subplot(111)
    t_arr = np.arange(len(res_i["accelerations"])) * dt
    t_arr_ii = np.arange(len(res_ii["accelerations"])) * dt
    accel_norms_i = [torch.norm(a).item() for a in res_i["accelerations"]]
    accel_norms_ii = [torch.norm(a).item() for a in res_ii["accelerations"]]
    ax2.plot(t_arr, accel_norms_i, color=colors["(i)"], lw=1.5, label="(i) ECBF switch")
    ax2.plot(
        t_arr_ii,
        accel_norms_ii,
        color=colors["(ii)"],
        lw=1.5,
        label="(ii) ECBF north",
        ls="--",
    )
    for si in switches_i:
        ax2.axvline(si * dt, color="red", ls=":", lw=1.0, alpha=0.7)
    ax2.set_xlabel("Time (s)", fontsize=9)
    ax2.set_ylabel("$\\|\\ddot{\\sigma}\\|$", fontsize=9)
    ax2.set_title("(b) PBDS acceleration continuity", fontsize=10)
    ax2.legend(fontsize=6)
    ax2.grid(True, alpha=0.3)

    ax3 = subfigs[2].add_subplot(111)
    plot_h0(ax3, res_i["barrier_values"], dt, colors["(i)"], "(i) ECBF switch")
    plot_h0(ax3, res_ii["barrier_values"], dt, colors["(ii)"], "(ii) ECBF north")
    plot_h0(ax3, res_iii["barrier_values"], dt, colors["(iii)"], "(iii) BCBF switch")
    for si in switches_i:
        ax3.axvline(si * dt, color="red", ls=":", lw=0.8, alpha=0.5)
    ax3.legend(fontsize=6)
    finish_h0(ax3, "(c) $h_0(t)$ across transitions")

    max_emb_diff = trajectory_diff(res_i["positions"], res_ii["positions"])
    print(f"    Max embedding diff (i) vs (ii): {max_emb_diff:.2e}")

    ax4 = subfigs[3].add_subplot(111)
    ax4.axis("off")
    ax4.set_title("(d) Switch vs reference", fontsize=10)
    ax4.text(
        0.5,
        0.6,
        "Max embedding difference\n(i) switch vs (ii) north:",
        ha="center",
        va="center",
        fontsize=9,
        transform=ax4.transAxes,
    )
    ax4.text(
        0.5,
        0.35,
        f"{max_emb_diff:.2e}",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#1f77b4",
        transform=ax4.transAxes,
    )
    ax4.text(
        0.5,
        0.15,
        "(chart-invariant: should be near machine eps)",
        ha="center",
        va="center",
        fontsize=7,
        color="gray",
        transform=ax4.transAxes,
    )

    path = os.path.join(out_dir, "fig_scenario2c_chart_switch.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")
    return oc_ecbf, oc_bcbf


def run_chart_switch_experiment(args):
    """Run S^2 chart-switching experiments (direct SMCS + PBDS + CBF)."""
    params = _get_chart_switch_params()
    dt = args.dt
    n = int(args.duration / dt)

    print(f"Generating S^2 chart-switching figures -> {args.output_dir}")
    print(f"  dt={dt}, duration={args.duration}")

    _generate_fig_scenario1_chart_switch(params, dt, n, args.output_dir)

    oc_ecbf, oc_bcbf = _generate_fig_scenario2c_chart_switch(
        params, dt, n, args.output_dir
    )

    print()
    print("  Overlap consistency (PBDS + CBF):")
    print(f"    ECBF: {oc_ecbf:.2e}")
    print(f"    BCBF: {oc_bcbf:.2e}")


# ============================================================================
# BCBF recovery experiment (from run_s2_experiments.py)
# ============================================================================


def _create_damping_only_tasks():
    """Create a task list with only damping (no attractor)."""
    from safepbds.utils.s2_experiment_utils import ensure_pbds_imports, get_pbds_classes

    ensure_pbds_imports()
    _, _, DampingPBDSTask_, _, S2ManifoldType_ = get_pbds_classes()
    dmp = DampingPBDSTask_(
        f=lambda x: x.flatten(),
        name="Damp",
        parent_manifold=S2ManifoldType_.EMBEDDING_SPACE,
        w_scale=1.0,
        damping_factor=4.0,
    )
    return [dmp]


def _make_bcbf_clf_task_round(sys, x_unsafe, r_unsafe, eps, delta):
    """Create a BCBF CLFCBFTask with round metric (for recovery experiment)."""
    from safepbds.utils.s2_experiment_utils import ensure_pbds_imports, get_pbds_classes

    ensure_pbds_imports()
    PBDS_, _, _, CLFCBFTask_, S2ManifoldType_ = get_pbds_classes()
    xn = x_unsafe / torch.norm(x_unsafe)

    def h0(p):
        return geodesic_distance(sys._chart_to_emb(p), xn) - r_unsafe

    bcbf = BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=s2_metric_tensor_torch,
        christoffel_fn=s2_christoffel_torch,
        n_dims=2,
        epsilon=eps,
        delta=delta,
        dynamics_christoffel_fn=s2_christoffel_torch,
    )
    return CLFCBFTask_(
        f=lambda s: s.flatten(),
        control_fn=bcbf,
        name="BCBF",
        parent_manifold=S2ManifoldType_.SIGMA_SPACE,
    )


def run_bcbf_recovery_experiment(args):
    """Run BCBF recovery from outside the safe set (Sec V.D)."""
    from safepbds.utils.s2_experiment_utils import (
        ensure_pbds_imports,
        get_pbds_classes,
        finish_sphere,
        finish_h0,
        plot_h0,
        plot_traj_3d,
    )

    ensure_pbds_imports()
    PBDS_, _, _, _, _ = get_pbds_classes()

    params = get_default_scenario_params()
    dt = args.dt
    n_steps = int(args.duration / dt)
    xu, ru = params["x_unsafe"], params["r_unsafe"]
    xn = xu / torch.norm(xu)
    x_init_unsafe = xn.clone()
    v_init = torch.tensor([0.0, 0.1, 0.0], dtype=DTYPE)

    eps_values = [0.1, 1.0, 5.0, 10.0]
    colors = {0.1: "#1f77b4", 1.0: "#ff7f0e", 5.0: "#2ca02c", 10.0: "#d62728"}
    delta = 0.1

    print(f"Generating S^2 BCBF recovery figure -> {args.output_dir}")
    print(f"  dt={dt}, duration={args.duration}")

    results = {}
    for eps in eps_values:
        print(f"    Running eps={eps}...")
        sys = S2DoubleIntegrator(
            dt=dt,
            chart_type=ChartType.STEREO_SOUTH,
            goal_emb=params["goal_emb"],
            integrator="rk4",
            dynamics_type=DynamicsType.EUCLIDEAN,
        )
        sys.reset(x_init_unsafe.clone(), v_init.clone())
        tasks = _create_damping_only_tasks()
        cbf_task = _make_bcbf_clf_task_round(sys, xu, ru, eps, delta)
        pbds = PBDS_(
            tasks,
            internal_manifold_info=sys.get_internal_manifold_info(),
            clf_cbf_tasks_list=[cbf_task],
        )
        r = run_pbds_trajectory(sys, pbds, n_steps, xu, ru)
        label = r"$\varepsilon={}$".format(eps)
        results[label] = (r, colors[eps])

    fig = plt.figure(figsize=(10, 4.5))

    ax1 = fig.add_subplot(121)
    for label, (r, c) in results.items():
        plot_h0(ax1, r["barrier_values"], dt, c, label)
    ax1.axhspan(-0.5, 0, alpha=0.1, color="red")
    ax1.legend(fontsize=8)
    finish_h0(ax1, "(a) $h_0(t)$: recovery from $h_0 < 0$")

    ax2 = fig.add_subplot(122, projection="3d")
    plot_sphere_wireframe(ax2, alpha=0.08)
    plot_obstacle(ax2, xu, ru)
    for label, (r, c) in results.items():
        plot_traj_3d(ax2, r["positions"], c, label)
    ax2.legend(fontsize=7, loc="upper left")
    finish_sphere(ax2, "(b) Trajectories on $\\mathbb{S}^2$")

    plt.tight_layout()
    path = os.path.join(args.output_dir, "fig_scenario3a_bcbf_recovery.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")


# ============================================================================
# Validation: pullback_cbf (from run_s2_pullback_cbf_direct.py)
# ============================================================================


def _val_create_chart_ecbf(system, x_unsafe, r_unsafe, kappa):
    """Create ECBF in chart coordinates."""
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def h(state):
        p = state[:2]
        x_emb = system._chart_to_emb(p)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()
    return ControlBarrierFunction(h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa)


def _val_create_embedding_ecbf(system, x_unsafe, r_unsafe, kappa):
    """Create ECBF with embedding representation."""
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def h(state):
        p = state[:2]
        x_emb = system._chart_to_emb(p)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()

    return ControlBarrierFunction(h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa)


def _val_create_chart_bcbf(
    system, x_unsafe, r_unsafe, epsilon, delta, metric_fn=None, christoffel_fn=None
):
    """Create BCBF in chart coordinates with specified metric."""
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def h0(p):
        x_emb = system._chart_to_emb(p)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    dynamics_christoffel_fn = s2_christoffel_torch

    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        n_dims=2,
        epsilon=epsilon,
        delta=delta,
        dynamics_christoffel_fn=dynamics_christoffel_fn,
    )


def _val_create_embedding_bcbf(system, x_unsafe, r_unsafe, epsilon, delta):
    """Create BCBF with embedding representation (Euclidean metric on R^3)."""
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def h0(p):
        x_emb = system._chart_to_emb(p)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    def pullback_metric(p):
        J = torch.autograd.functional.jacobian(lambda pp: system._chart_to_emb(pp), p)
        return J.T @ J

    def pullback_christoffel(p):
        n = 2
        p_d = p.detach().clone()
        g_val = pullback_metric(p_d)
        g_inv_val = torch.linalg.inv(g_val)

        eps_fd = 1e-7
        dg = torch.zeros(n, n, n, dtype=p.dtype)
        for k in range(n):
            p_plus = p_d.clone()
            p_plus[k] += eps_fd
            p_minus = p_d.clone()
            p_minus[k] -= eps_fd
            dg[:, :, k] = (pullback_metric(p_plus) - pullback_metric(p_minus)) / (
                2 * eps_fd
            )

        Gamma = torch.zeros(n, n, n, dtype=p.dtype)
        for k_idx in range(n):
            for i in range(n):
                for j in range(n):
                    val = 0.0
                    for l_idx in range(n):
                        val += (
                            0.5
                            * g_inv_val[k_idx, l_idx]
                            * (dg[l_idx, i, j] + dg[l_idx, j, i] - dg[i, j, l_idx])
                        )
                    Gamma[k_idx, i, j] = val
        return Gamma

    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=pullback_metric,
        christoffel_fn=pullback_christoffel,
        n_dims=2,
        epsilon=epsilon,
        delta=delta,
        dynamics_christoffel_fn=s2_christoffel_torch,
    )


def _val_run_ecbf_experiments(params, dt, duration, b, kappa, integrator, verbose):
    """Run 4 ECBF configurations."""
    from safepbds.utils.s2_experiment_utils import (
        make_direct_force_fn,
        run_direct_trajectory,
    )

    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    configs = [
        ("(a) ECBF chart, North", ChartType.STEREO_NORTH, "chart"),
        ("(b) ECBF chart, South", ChartType.STEREO_SOUTH, "chart"),
        ("(c) ECBF emb, North", ChartType.STEREO_NORTH, "embedding"),
        ("(d) ECBF emb, South", ChartType.STEREO_SOUTH, "embedding"),
    ]

    results = {}
    for label, chart_type, cbf_space in configs:
        if verbose:
            print(f"  {label}...", end="", flush=True)

        system = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart_type,
            goal_emb=goal_emb,
            integrator=integrator,
            dynamics_type=DynamicsType.SMCS,
        )
        system.reset(x_init.clone(), v_init.clone())

        force_fn = make_direct_force_fn(system, goal_emb, b, use_round_metric=True)

        if cbf_space == "chart":
            cbf = _val_create_chart_ecbf(system, x_unsafe, r_unsafe, kappa)
        else:
            cbf = _val_create_embedding_ecbf(system, x_unsafe, r_unsafe, kappa)
        cbf_state_fn = None
        cbf_n_dims = 2

        result = run_direct_trajectory(
            system,
            force_fn,
            num_steps,
            cbf=cbf,
            cbf_state_fn=cbf_state_fn,
            cbf_n_dims=cbf_n_dims,
            x_unsafe=x_unsafe,
            r_unsafe=r_unsafe,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            fp = result["final_position"].detach().numpy()
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(
                f" min_h={mh:.4f} {safe}, final=[{fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}]"
            )

    return results


def _val_run_bcbf_experiments(
    params, dt, duration, b, epsilon, delta, integrator, verbose
):
    """Run 6 BCBF configurations."""
    from safepbds.utils.s2_experiment_utils import (
        make_direct_force_fn,
        run_direct_trajectory,
    )

    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    configs = [
        ("(e) BCBF round, North", ChartType.STEREO_NORTH, "chart_round"),
        ("(f) BCBF round, South", ChartType.STEREO_SOUTH, "chart_round"),
        ("(g) BCBF flat, North", ChartType.STEREO_NORTH, "chart_flat"),
        ("(h) BCBF flat, South", ChartType.STEREO_SOUTH, "chart_flat"),
        ("(i) BCBF emb, North", ChartType.STEREO_NORTH, "embedding"),
        ("(j) BCBF emb, South", ChartType.STEREO_SOUTH, "embedding"),
    ]

    results = {}
    for label, chart_type, cbf_type in configs:
        if verbose:
            print(f"  {label}...", end="", flush=True)

        system = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart_type,
            goal_emb=goal_emb,
            integrator=integrator,
            dynamics_type=DynamicsType.SMCS,
        )
        system.reset(x_init.clone(), v_init.clone())

        force_fn = make_direct_force_fn(system, goal_emb, b, use_round_metric=True)

        if cbf_type == "chart_round":
            cbf = _val_create_chart_bcbf(
                system,
                x_unsafe,
                r_unsafe,
                epsilon,
                delta,
                metric_fn=s2_metric_tensor_torch,
                christoffel_fn=s2_christoffel_torch,
            )
        elif cbf_type == "chart_flat":
            cbf = _val_create_chart_bcbf(
                system,
                x_unsafe,
                r_unsafe,
                epsilon,
                delta,
                metric_fn=None,
                christoffel_fn=None,
            )
        else:  # embedding
            cbf = _val_create_embedding_bcbf(
                system,
                x_unsafe,
                r_unsafe,
                epsilon,
                delta,
            )
        cbf_state_fn = None
        cbf_n_dims = 2

        result = run_direct_trajectory(
            system,
            force_fn,
            num_steps,
            cbf=cbf,
            cbf_state_fn=cbf_state_fn,
            cbf_n_dims=cbf_n_dims,
            x_unsafe=x_unsafe,
            r_unsafe=r_unsafe,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            fp = result["final_position"].detach().numpy()
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(
                f" min_h={mh:.4f} {safe}, final=[{fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}]"
            )

    return results


def _val_run_scenario1(
    dt: float = 0.01,
    duration: float = 5.0,
    b: float = 4.0,
    epsilon: float = 1.0,
    delta: float = 0.1,
    integrator: str = "rk4",
    verbose: bool = True,
) -> Dict:
    """Run all Scenario 1 experiments."""
    params = get_default_scenario_params()
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)

    if verbose:
        x_init_norm = params["x_init"] / torch.norm(params["x_init"])
        goal_norm = params["goal_emb"] / torch.norm(params["goal_emb"])
        x_unsafe_norm = params["x_unsafe"] / torch.norm(params["x_unsafe"])
        print("Scenario 1: Pullback CBF without PBDS")
        print("=" * 60)
        print(f"dt={dt}, duration={duration}, integrator={integrator}, b={b}")
        print(f"Start: {x_init_norm.numpy()}")
        print(f"Goal:  {goal_norm.numpy()}")
        print(f"Obstacle: center={x_unsafe_norm.numpy()}, r={params['r_unsafe']:.2f}")
        print(f"ECBF kappa={kappa.numpy()}, BCBF epsilon={epsilon}, delta={delta}")
        print()

    # ECBF experiments
    if verbose:
        print("ECBF experiments (4 runs):")
        print("-" * 60)
    ecbf_results = _val_run_ecbf_experiments(
        params, dt, duration, b, kappa, integrator, verbose
    )

    # BCBF experiments
    if verbose:
        print()
        print("BCBF experiments (6 runs):")
        print("-" * 60)
    bcbf_results = _val_run_bcbf_experiments(
        params, dt, duration, b, epsilon, delta, integrator, verbose
    )

    all_results = {**ecbf_results, **bcbf_results}

    # Verification
    if verbose:
        print()
        print("Verification")
        print("-" * 60)

        # ECBF: all 4 should be identical
        ecbf_labels = list(ecbf_results.keys())
        ecbf_diffs = {}
        for i, l1 in enumerate(ecbf_labels):
            for l2 in ecbf_labels[i + 1 :]:
                d = trajectory_diff(
                    ecbf_results[l1]["positions"],
                    ecbf_results[l2]["positions"],
                )
                ecbf_diffs[f"{l1} vs {l2}"] = d
        max_ecbf_diff = max(ecbf_diffs.values())
        print(f"  ECBF: max pairwise diff = {max_ecbf_diff:.2e}")

        # BCBF: round(N)=round(S), emb(N)=emb(S), flat(N)!=flat(S)
        bcbf_labels = list(bcbf_results.keys())
        round_inv = trajectory_diff(
            bcbf_results[bcbf_labels[0]]["positions"],
            bcbf_results[bcbf_labels[1]]["positions"],
        )
        flat_dep = trajectory_diff(
            bcbf_results[bcbf_labels[2]]["positions"],
            bcbf_results[bcbf_labels[3]]["positions"],
        )
        emb_inv = trajectory_diff(
            bcbf_results[bcbf_labels[4]]["positions"],
            bcbf_results[bcbf_labels[5]]["positions"],
        )

        round_vs_flat = trajectory_diff(
            bcbf_results[bcbf_labels[0]]["positions"],
            bcbf_results[bcbf_labels[2]]["positions"],
        )
        round_vs_emb = trajectory_diff(
            bcbf_results[bcbf_labels[0]]["positions"],
            bcbf_results[bcbf_labels[4]]["positions"],
        )

        print(f"  BCBF round(N) vs round(S):   {round_inv:.2e}")
        print(f"  BCBF emb(N) vs emb(S):       {emb_inv:.2e}")
        print(
            f"  BCBF flat(N) vs flat(S):     {flat_dep:.2e}"
            f"  {'(chart dependent)' if flat_dep > 0.01 else ''}"
        )
        print(f"  BCBF round vs flat:          {round_vs_flat:.2e}")
        print(f"  BCBF round vs emb:           {round_vs_emb:.2e}")

        # Safety check
        print()
        print("  Safety check (all runs):")
        for label, result in all_results.items():
            mh = result["min_barrier"]
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(f"    {label:<30} min_h={mh:.4f} {safe}")

    return {
        "ecbf_results": ecbf_results,
        "bcbf_results": bcbf_results,
        "all_results": all_results,
        "params": params,
    }


def _val_visualize_scenario1(data: Dict, save_path=None, dt=0.01):
    """Create 3-panel figure for Scenario 1."""
    from safepbds.utils.s2_experiment_utils import (
        plot_sphere_wireframe,
        plot_obstacle,
        plot_trajectories_3d,
        plot_barrier_timeseries,
        plot_start_goal,
        save_or_show,
    )

    params = data["params"]
    ecbf = data["ecbf_results"]
    bcbf = data["bcbf_results"]

    fig = plt.figure(figsize=(18, 6))

    ax1 = fig.add_subplot(131, projection="3d")
    plot_sphere_wireframe(ax1)
    plot_obstacle(ax1, params["x_unsafe"], params["r_unsafe"])
    plot_trajectories_3d(ax1, ecbf)
    plot_start_goal(ax1, params["x_init"], params["goal_emb"])
    ax1.set_title("ECBF: chart/metric independent")
    ax1.legend(loc="upper left", fontsize=6)

    ax2 = fig.add_subplot(132, projection="3d")
    plot_sphere_wireframe(ax2)
    plot_obstacle(ax2, params["x_unsafe"], params["r_unsafe"])
    plot_trajectories_3d(ax2, bcbf)
    plot_start_goal(ax2, params["x_init"], params["goal_emb"])
    ax2.set_title("BCBF: metric dependent")
    ax2.legend(loc="upper left", fontsize=6)

    ax3 = fig.add_subplot(133)
    all_results = {**ecbf, **bcbf}
    plot_barrier_timeseries(ax3, all_results, dt)
    ax3.set_title("$h_0(t)$ -- all runs maintain safety")
    ax3.legend(loc="upper right", fontsize=5)

    plt.tight_layout()
    save_or_show(fig, save_path)


def run_validation_pullback_cbf(args):
    """Validation: Pullback CBF without PBDS (Scenario 1)."""
    data = _val_run_scenario1(
        dt=args.dt,
        duration=args.duration,
        b=4.0,
        epsilon=args.epsilon,
        delta=args.delta,
        integrator=args.integrator,
        verbose=not args.quiet,
    )
    if args.visualize or args.save_path:
        _val_visualize_scenario1(data, save_path=args.save_path, dt=args.dt)


# ============================================================================
# Validation: pbds_full (from run_s2_pbds_full.py)
# ============================================================================


def _val_create_pbds_tasks(
    goal_emb, attractor_weight=1.0, damping_weight=1.0, damping_factor=4.0
):
    """Create attractor + damping tasks in embedding space."""
    _ensure_pbds_imports()
    goal_emb = goal_emb / torch.norm(goal_emb)

    def f_distance(x):
        return torch.norm(x.flatten() - goal_emb).view(1)

    attractor = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    def f_identity(x):
        return x.flatten()

    damping = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )

    return [attractor, damping]


def _val_create_cbf_task(variant, system, x_unsafe, r_unsafe, kappa, epsilon, delta):
    """Create a CLFCBFTask for the given CBF variant.

    Variants:
        'ecbf_chart': Chart-space ECBF
        'ecbf_emb':   Embedding-space ECBF
        'bcbf_round': Chart-space BCBF with round metric
        'bcbf_flat':  Chart-space BCBF with flat metric
        'bcbf_emb':   Embedding-space BCBF (Euclidean)
    """
    _ensure_pbds_imports()
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)
    dynamics_christoffel = (
        s2_christoffel_torch if system.dynamics_type == DynamicsType.SMCS else None
    )

    if variant == "ecbf_chart":

        def h(state):
            uv = state[:2]
            x_emb = system._chart_to_emb(uv)
            return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()
        ecbf = ControlBarrierFunction(
            h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa
        )

        def f_cbf(sigma):
            return sigma.flatten()

        return CLFCBFTask(
            f=f_cbf,
            control_fn=ecbf,
            name="ChartECBF",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )

    elif variant == "ecbf_emb":

        def h(state):
            uv = state[:2]
            x_emb = system._chart_to_emb(uv)
            return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()
        ecbf = ControlBarrierFunction(
            h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa
        )

        def f_cbf(sigma):
            return sigma.flatten()

        return CLFCBFTask(
            f=f_cbf,
            control_fn=ecbf,
            name="EmbECBF",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )

    elif variant == "bcbf_round":

        def h0(uv):
            x_emb = system._chart_to_emb(uv)
            return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=s2_metric_tensor_torch,
            christoffel_fn=s2_christoffel_torch,
            n_dims=2,
            epsilon=epsilon,
            delta=delta,
            dynamics_christoffel_fn=dynamics_christoffel,
        )

        def f_cbf(sigma):
            return sigma.flatten()

        return CLFCBFTask(
            f=f_cbf,
            control_fn=bcbf,
            name="ChartBCBF_Round",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )

    elif variant == "bcbf_flat":

        def h0(uv):
            x_emb = system._chart_to_emb(uv)
            return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=epsilon,
            delta=delta,
            dynamics_christoffel_fn=dynamics_christoffel,
        )

        def f_cbf(sigma):
            return sigma.flatten()

        return CLFCBFTask(
            f=f_cbf,
            control_fn=bcbf,
            name="ChartBCBF_Flat",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )

    elif variant == "bcbf_emb":

        def h0(x_emb):
            x_norm = x_emb.flatten() / torch.norm(x_emb.flatten())
            return geodesic_distance(x_norm, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=3,
            epsilon=epsilon,
            delta=delta,
        )

        def f_cbf(sigma):
            return sigma.flatten()

        return CLFCBFTask(
            f=f_cbf,
            control_fn=bcbf,
            name="EmbBCBF",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        )

    else:
        raise ValueError(f"Unknown variant: {variant}")


def _val_run_single_pbds(
    chart_type,
    dynamics_type,
    goal_emb,
    x_init,
    v_init,
    dt,
    num_steps,
    x_unsafe,
    r_unsafe,
    cbf_variant=None,
    kappa=None,
    epsilon=1.0,
    delta=0.1,
    integrator="rk4",
    attractor_weight=1.0,
    damping_weight=1.0,
    damping_factor=4.0,
):
    """Run a single PBDS experiment."""
    _ensure_pbds_imports()
    system = S2DoubleIntegrator(
        dt=dt,
        chart_type=chart_type,
        goal_emb=goal_emb,
        integrator=integrator,
        dynamics_type=dynamics_type,
    )
    system.reset(x_init.clone(), v_init.clone())

    pbds_tasks = _val_create_pbds_tasks(
        goal_emb, attractor_weight, damping_weight, damping_factor
    )

    cbf_tasks = []
    if cbf_variant is not None:
        task = _val_create_cbf_task(
            cbf_variant, system, x_unsafe, r_unsafe, kappa, epsilon, delta
        )
        cbf_tasks = [task]

    pbds_obj = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    is_smcs = dynamics_type == DynamicsType.SMCS

    positions = []
    velocities = []
    barrier_values = []
    chart_coords = []
    accelerations = []

    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe) if x_unsafe is not None else None

    def accel_fn(p, v):
        ddot_sigma = pbds_obj.compute_ddot_sigma_via_qp(
            p, v, suppress_qp_failure=True
        ).flatten()
        if is_smcs:
            Gamma = s2_christoffel_torch(p)
            Gamma_vv = torch.einsum("kij,i,j->k", Gamma, v, v)
            return ddot_sigma + Gamma_vv
        return ddot_sigma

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

        x_new, v_new, a = system.step(a, accel_fn)
        pbds_obj.clear_cache()

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "chart_coords": chart_coords,
        "accelerations": accelerations,
        "final_position": positions[-1] if positions else None,
        "min_barrier": min(barrier_values) if barrier_values else None,
    }


def _val_run_scenario2a(params, dt, duration, integrator, verbose):
    """PBDS metric-agnosticism: Flat(N) = Proper(N) = Flat(S)."""
    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    configs = [
        ("(a) Flat, North", DynamicsType.EUCLIDEAN, ChartType.STEREO_NORTH),
        ("(b) Proper, North", DynamicsType.SMCS, ChartType.STEREO_NORTH),
        ("(c) Flat, South", DynamicsType.EUCLIDEAN, ChartType.STEREO_SOUTH),
    ]

    if verbose:
        print("Scenario 2A: PBDS metric-agnosticism on M")
        print("-" * 60)

    results = {}
    for label, dyn, chart in configs:
        if verbose:
            print(f"  {label}...", end="", flush=True)

        result = _val_run_single_pbds(
            chart,
            dyn,
            goal_emb,
            x_init,
            v_init,
            dt,
            num_steps,
            x_unsafe,
            r_unsafe,
            integrator=integrator,
        )
        results[label] = result

        if verbose:
            fp = result["final_position"].detach().numpy()
            print(f" final=[{fp[0]:.4f},{fp[1]:.4f},{fp[2]:.4f}]")

    # Verify
    labels = list(results.keys())
    ab_diff = trajectory_diff(
        results[labels[0]]["positions"], results[labels[1]]["positions"]
    )
    ac_diff = trajectory_diff(
        results[labels[0]]["positions"], results[labels[2]]["positions"]
    )

    if verbose:
        print(
            f"\n  Flat(N) vs Proper(N): {ab_diff:.2e}"
            f"  {'PASS' if ab_diff < 1e-6 else 'FAIL'} (metric-agnostic)"
        )
        print(
            f"  Flat(N) vs Flat(S):   {ac_diff:.2e}"
            f"  {'PASS' if ac_diff < 1e-6 else 'FAIL'} (chart invariant)"
        )

    return results


def _val_run_scenario2b(
    params, dt, duration, kappa, epsilon, delta, integrator, verbose
):
    """PBDS + pullback CBF."""
    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    configs = [
        ("(a) ECBF chart, North", "ecbf_chart", ChartType.STEREO_NORTH),
        ("(b) ECBF emb, North", "ecbf_emb", ChartType.STEREO_NORTH),
        ("(c) ECBF chart, South", "ecbf_chart", ChartType.STEREO_SOUTH),
        ("(d) BCBF round, North", "bcbf_round", ChartType.STEREO_NORTH),
        ("(e) BCBF emb, North", "bcbf_emb", ChartType.STEREO_NORTH),
        ("(f) BCBF flat, North", "bcbf_flat", ChartType.STEREO_NORTH),
        ("(g) BCBF round, South", "bcbf_round", ChartType.STEREO_SOUTH),
    ]

    if verbose:
        print("\nScenario 2B: PBDS + pullback CBF")
        print("-" * 60)

    results = {}
    for label, cbf_var, chart in configs:
        if verbose:
            print(f"  {label}...", end="", flush=True)

        result = _val_run_single_pbds(
            chart,
            DynamicsType.EUCLIDEAN,
            goal_emb,
            x_init,
            v_init,
            dt,
            num_steps,
            x_unsafe,
            r_unsafe,
            cbf_variant=cbf_var,
            kappa=kappa,
            epsilon=epsilon,
            delta=delta,
            integrator=integrator,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            fp = result["final_position"].detach().numpy()
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(
                f" min_h={mh:.4f} {safe}, final=[{fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}]"
            )

    # Verify
    labels = list(results.keys())
    if verbose:
        print()
        ab = trajectory_diff(
            results[labels[0]]["positions"], results[labels[1]]["positions"]
        )
        ac = trajectory_diff(
            results[labels[0]]["positions"], results[labels[2]]["positions"]
        )
        print(f"  ECBF chart(N) vs emb(N):   {ab:.2e}")
        print(f"  ECBF chart(N) vs chart(S): {ac:.2e}")

        dg = trajectory_diff(
            results[labels[3]]["positions"], results[labels[6]]["positions"]
        )
        de = trajectory_diff(
            results[labels[3]]["positions"], results[labels[4]]["positions"]
        )
        df = trajectory_diff(
            results[labels[3]]["positions"], results[labels[5]]["positions"]
        )
        print(f"  BCBF round(N) vs round(S): {dg:.2e}")
        print(f"  BCBF round vs emb:         {de:.2e}")
        print(f"  BCBF round vs flat:        {df:.2e}")

        print("\n  Safety check:")
        for lbl, res in results.items():
            mh = res["min_barrier"]
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(f"    {lbl:<30} min_h={mh:.4f} {safe}")

    return results


def _val_run_scenario2(
    dt=0.01, duration=5.0, epsilon=1.0, delta=0.1, integrator="rk4", verbose=True
):
    """Run all Scenario 2 experiments."""
    params = get_default_scenario_params()
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)

    if verbose:
        x_init_norm = params["x_init"] / torch.norm(params["x_init"])
        goal_norm = params["goal_emb"] / torch.norm(params["goal_emb"])
        print("Scenario 2: Full PBDS")
        print("=" * 60)
        print(f"dt={dt}, duration={duration}, integrator={integrator}")
        print(f"Start: {x_init_norm.numpy()}")
        print(f"Goal:  {goal_norm.numpy()}")
        print()

    results_2a = _val_run_scenario2a(params, dt, duration, integrator, verbose)
    results_2b = _val_run_scenario2b(
        params, dt, duration, kappa, epsilon, delta, integrator, verbose
    )

    return {
        "results_2a": results_2a,
        "results_2b": results_2b,
        "params": params,
    }


def _val_visualize_scenario2(data, save_path=None, dt=0.01):
    """Create figure for Scenario 2."""
    from safepbds.utils.s2_experiment_utils import (
        plot_sphere_wireframe,
        plot_obstacle,
        plot_trajectories_3d,
        plot_barrier_timeseries,
        plot_start_goal,
        save_or_show,
    )

    params = data["params"]
    r2a = data["results_2a"]
    r2b = data["results_2b"]

    fig = plt.figure(figsize=(18, 6))

    ax1 = fig.add_subplot(131, projection="3d")
    plot_sphere_wireframe(ax1)
    plot_trajectories_3d(ax1, r2a)
    plot_start_goal(ax1, params["x_init"], params["goal_emb"])
    ax1.set_title("2A: PBDS metric-agnosticism\n(Flat=Proper, both charts)")
    ax1.legend(loc="upper left", fontsize=6)

    ax2 = fig.add_subplot(132, projection="3d")
    plot_sphere_wireframe(ax2)
    plot_obstacle(ax2, params["x_unsafe"], params["r_unsafe"])
    plot_trajectories_3d(ax2, r2b)
    plot_start_goal(ax2, params["x_init"], params["goal_emb"])
    ax2.set_title("2B: PBDS + CBF")
    ax2.legend(loc="upper left", fontsize=5)

    ax3 = fig.add_subplot(133)
    plot_barrier_timeseries(ax3, r2b, dt)
    ax3.set_title("2B: $h_0(t)$ safety maintained")
    ax3.legend(loc="upper right", fontsize=5)

    plt.tight_layout()
    save_or_show(fig, save_path)


def run_validation_pbds_full(args):
    """Validation: Full PBDS framework (Scenario 2)."""
    data = _val_run_scenario2(
        dt=args.dt,
        duration=args.duration,
        epsilon=args.epsilon,
        delta=args.delta,
        integrator=args.integrator,
        verbose=not args.quiet,
    )
    if args.visualize or args.save_path:
        _val_visualize_scenario2(data, save_path=args.save_path, dt=args.dt)


# ============================================================================
# Validation: cbf_comparison (from run_s2_ecbf_bcbf_comparison.py)
# ============================================================================

_VAL_COMP_VARIANT_NAMES = {
    1: "Chart BCBF (correct metric)",
    2: "Chart BCBF (Euclidean metric)",
    3: "Chart ECBF",
    4: "Embedding BCBF",
    5: "Embedding ECBF",
}

_VAL_COMP_VARIANT_SHORT_NAMES = {
    1: "Ch-BCBF-correct",
    2: "Ch-BCBF-euclid",
    3: "Ch-ECBF",
    4: "Emb-BCBF",
    5: "Emb-ECBF",
}

_VAL_COMP_VARIANT_COLORS = {
    1: "blue",
    2: "red",
    3: "green",
    4: "purple",
    5: "orange",
}


def _val_comp_geodesic_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Geodesic (great circle) distance between two points on S^2."""
    x1_flat = x1.flatten()
    x2_flat = x2.flatten()
    dot_product = torch.clamp(torch.dot(x1_flat, x2_flat), -1.0, 1.0)
    return torch.acos(dot_product)


def _val_comp_create_pbds_tasks(
    goal_emb: torch.Tensor,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
) -> List:
    """Create standard attractor + damping tasks in embedding space."""
    _ensure_pbds_imports()
    goal_emb = goal_emb / torch.norm(goal_emb)

    def f_distance(x: torch.Tensor) -> torch.Tensor:
        return torch.norm(x.flatten() - goal_emb).view(1)

    attractor = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    def f_identity(x: torch.Tensor) -> torch.Tensor:
        return x.flatten()

    damping = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )

    return [attractor, damping]


def _val_comp_create_cbf_tasks(
    variant: int,
    system: S2DoubleIntegrator,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    kappa: torch.Tensor,
    epsilon: float,
    delta: float,
) -> List:
    """Create CBF tasks for the given variant number."""
    _ensure_pbds_imports()
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    dynamics_christoffel = (
        s2_christoffel_torch if system.dynamics_type == DynamicsType.SMCS else None
    )

    if variant == 1:
        sys = system

        def h0_v1(uv: torch.Tensor) -> torch.Tensor:
            x_emb = sys._chart_to_emb(uv)
            return _val_comp_geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0_v1,
            metric_fn=s2_metric_tensor_torch,
            christoffel_fn=s2_christoffel_torch,
            n_dims=2,
            epsilon=epsilon,
            delta=delta,
            dynamics_christoffel_fn=dynamics_christoffel,
        )

        def f_cbf_v1(sigma: torch.Tensor) -> torch.Tensor:
            return sigma.flatten()

        task = CLFCBFTask(
            f=f_cbf_v1,
            control_fn=bcbf,
            name="ChartBCBF_Correct",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )
        return [task]

    elif variant == 2:
        sys = system

        def h0_v2(uv: torch.Tensor) -> torch.Tensor:
            x_emb = sys._chart_to_emb(uv)
            return _val_comp_geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0_v2,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=2,
            epsilon=epsilon,
            delta=delta,
            dynamics_christoffel_fn=dynamics_christoffel,
        )

        def f_cbf_v2(sigma: torch.Tensor) -> torch.Tensor:
            return sigma.flatten()

        task = CLFCBFTask(
            f=f_cbf_v2,
            control_fn=bcbf,
            name="ChartBCBF_Euclidean",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )
        return [task]

    elif variant == 3:
        sys = system

        def h_v3(state: torch.Tensor) -> torch.Tensor:
            uv = state[:2]
            x_emb = sys._chart_to_emb(uv)
            return _val_comp_geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

        f_dyn_v3, g_dyn_v3 = system.get_chart_ecbf_dynamics_fns()

        ecbf = ControlBarrierFunction(
            h=h_v3,
            f=f_dyn_v3,
            g=g_dyn_v3,
            relative_degree=2,
            Kappa=kappa,
        )

        def f_cbf_v3(sigma: torch.Tensor) -> torch.Tensor:
            return sigma.flatten()

        task = CLFCBFTask(
            f=f_cbf_v3,
            control_fn=ecbf,
            name="ChartECBF",
            parent_manifold=S2ManifoldType.SIGMA_SPACE,
        )
        return [task]

    elif variant == 4:

        def h0_v4(x_emb: torch.Tensor) -> torch.Tensor:
            x_norm = x_emb.flatten() / torch.norm(x_emb.flatten())
            return _val_comp_geodesic_distance(x_norm, x_unsafe_norm) - r_unsafe

        bcbf = BacksteppingControlBarrierFunction(
            h0=h0_v4,
            metric_fn=None,
            christoffel_fn=None,
            n_dims=3,
            epsilon=epsilon,
            delta=delta,
        )

        def f_cbf_v4(sigma: torch.Tensor) -> torch.Tensor:
            return sigma.flatten()

        task = CLFCBFTask(
            f=f_cbf_v4,
            control_fn=bcbf,
            name="EmbeddingBCBF",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        )
        return [task]

    elif variant == 5:

        def h_v5(state: torch.Tensor) -> torch.Tensor:
            x_emb = state[:3].flatten()
            x_norm = x_emb / torch.norm(x_emb)
            return _val_comp_geodesic_distance(x_norm, x_unsafe_norm) - r_unsafe

        def f_dyn_v5(state: torch.Tensor) -> torch.Tensor:
            state = state.flatten()
            return torch.cat([state[3:6], torch.zeros(3, dtype=DTYPE)]).view(-1, 1)

        def g_dyn_v5(state: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [
                    torch.zeros(3, 3, dtype=DTYPE),
                    torch.eye(3, dtype=DTYPE),
                ],
                dim=0,
            )

        ecbf = ControlBarrierFunction(
            h=h_v5,
            f=f_dyn_v5,
            g=g_dyn_v5,
            relative_degree=2,
            Kappa=kappa,
        )

        def f_cbf_v5(sigma: torch.Tensor) -> torch.Tensor:
            return sigma.flatten()

        task = CLFCBFTask(
            f=f_cbf_v5,
            control_fn=ecbf,
            name="EmbeddingECBF",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        )
        return [task]

    else:
        raise ValueError(f"Unknown variant: {variant}")


def _val_comp_run_trajectory(
    system: S2DoubleIntegrator,
    pbds,
    num_steps: int,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float]]:
    """Run a trajectory and collect positions, velocities, barrier values."""
    positions = []
    velocities = []
    barrier_values = []
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def accel_fn(p, v):
        a = pbds.compute_ddot_sigma_via_qp(p, v, suppress_qp_failure=True)
        return a.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())

        h_val = _val_comp_geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
        barrier_values.append(h_val)

        x_new, v_new, a = system.step(a, accel_fn)
        pbds.clear_cache()

    return positions, velocities, barrier_values


POLE_MARGIN = 0.3


def _val_comp_get_trajectory_z_range(
    positions: List[torch.Tensor],
) -> Tuple[float, float]:
    """Get (min_z, max_z) from a trajectory of embedding-space positions."""
    z_vals = [pos[2].item() for pos in positions]
    return min(z_vals), max(z_vals)


def _val_comp_select_safe_charts(z_min: float, z_max: float) -> List[ChartType]:
    """Select charts that are safe for the given z-range."""
    safe = [ChartType.SWITCHING]
    if z_max < 1.0 - POLE_MARGIN:
        safe.append(ChartType.STEREO_NORTH)
    if z_min > -1.0 + POLE_MARGIN:
        safe.append(ChartType.STEREO_SOUTH)
    return safe


def _val_comp_run_single_variant(
    variant: int,
    chart_type: ChartType,
    x_init: torch.Tensor,
    v_init: torch.Tensor,
    goal_emb: torch.Tensor,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    dt: float,
    time_duration: float,
    attractor_weight: float,
    damping_weight: float,
    damping_factor: float,
    kappa: torch.Tensor,
    epsilon: float,
    delta: float,
    integrator: str = "rk4",
    dynamics_type: DynamicsType = DynamicsType.EUCLIDEAN,
) -> Dict:
    """Run a single variant with a specific chart type."""
    _ensure_pbds_imports()
    num_steps = int(time_duration / dt)

    system = S2DoubleIntegrator(
        dt=dt,
        chart_type=chart_type,
        goal_emb=goal_emb,
        integrator=integrator,
        dynamics_type=dynamics_type,
    )
    system.reset(x_init.clone(), v_init.clone())

    pbds_tasks = _val_comp_create_pbds_tasks(
        goal_emb, attractor_weight, damping_weight, damping_factor
    )
    cbf_tasks = _val_comp_create_cbf_tasks(
        variant, system, x_unsafe, r_unsafe, kappa, epsilon, delta
    )

    pbds_obj = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    positions, velocities, barrier_values = _val_comp_run_trajectory(
        system, pbds_obj, num_steps, x_unsafe, r_unsafe
    )

    return {
        "positions": positions,
        "velocities": velocities,
        "barrier_values": barrier_values,
        "final_position": positions[-1],
        "min_barrier": min(barrier_values),
    }


def _val_comp_trajectory_diff(
    traj1: List[torch.Tensor],
    traj2: List[torch.Tensor],
) -> float:
    """Total position difference between two trajectories."""
    return sum(torch.norm(x1 - x2).item() for x1, x2 in zip(traj1, traj2))


def _val_comp_run_comparison(
    dt: float = 0.05,
    time_duration: float = 5.0,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
    epsilon: float = 1.0,
    delta: float = 0.1,
    tolerance: float = 1e-3,
    verbose: bool = True,
    integrator: str = "rk4",
    dynamics_type: DynamicsType = DynamicsType.EUCLIDEAN,
) -> Dict:
    """Run all 5 variants and compare."""
    x_init = torch.tensor([-1.0, 1.0, 0.3], dtype=DTYPE)
    v_init = torch.tensor([0.3, 0.2, 0.0], dtype=DTYPE)
    goal_emb = torch.tensor([1.0, -1.0, -0.3], dtype=DTYPE)
    x_unsafe = torch.tensor([0.0, 1.0, 0.1], dtype=DTYPE)
    r_unsafe = 0.3
    kappa = torch.tensor([1.0, 2.0], dtype=DTYPE)

    x_init_norm = x_init / torch.norm(x_init)
    goal_norm = goal_emb / torch.norm(goal_emb)
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    if verbose:
        print("S^2 CBF Comparison: 5 Variants")
        print("=" * 60)
        print(f"Dynamics: {dynamics_type.value}, Integrator: {integrator}")
        print(f"Time step: {dt}, Duration: {time_duration}")
        print(f"Start: {x_init_norm.numpy()}")
        print(f"Goal:  {goal_norm.numpy()}")
        print(f"Obstacle: center={x_unsafe_norm.numpy()}, r={r_unsafe:.2f}")
        print(f"BCBF params: epsilon={epsilon}, delta={delta}")
        print(f"ECBF params: kappa={kappa.numpy()}")
        print()

    common_kwargs = dict(
        x_init=x_init,
        v_init=v_init,
        goal_emb=goal_emb,
        x_unsafe=x_unsafe,
        r_unsafe=r_unsafe,
        dt=dt,
        time_duration=time_duration,
        attractor_weight=attractor_weight,
        damping_weight=damping_weight,
        damping_factor=damping_factor,
        kappa=kappa,
        epsilon=epsilon,
        delta=delta,
        integrator=integrator,
        dynamics_type=dynamics_type,
    )

    all_results = {}

    if verbose:
        print("Phase 1: Running SWITCHING chart for all variants")
        print("-" * 60)

    global_z_min = float("inf")
    global_z_max = float("-inf")
    for variant in range(1, 6):
        if verbose:
            print(
                f"  V{variant} {_VAL_COMP_VARIANT_SHORT_NAMES[variant]}...",
                end="",
                flush=True,
            )

        result = _val_comp_run_single_variant(
            variant=variant, chart_type=ChartType.SWITCHING, **common_kwargs
        )
        all_results.setdefault(variant, {})[ChartType.SWITCHING] = result

        z_min, z_max = _val_comp_get_trajectory_z_range(result["positions"])
        global_z_min = min(global_z_min, z_min)
        global_z_max = max(global_z_max, z_max)

        if verbose:
            fp = result["final_position"].detach().numpy()
            mh = result["min_barrier"]
            print(
                f" min_h={mh:.4f},"
                f" final=[{fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}],"
                f" z=[{z_min:.3f},{z_max:.3f}]"
            )

    if verbose:
        print(f"\n  Global z-range: [{global_z_min:.3f}, {global_z_max:.3f}]")

    safe_charts = _val_comp_select_safe_charts(global_z_min, global_z_max)

    if verbose:
        safe_names = [c.value for c in safe_charts]
        print(f"  Safe charts (margin={POLE_MARGIN}): {safe_names}")
        print()

    fixed_charts = [c for c in safe_charts if c != ChartType.SWITCHING]
    if fixed_charts and verbose:
        print("Phase 2: Running safe fixed charts")
        print("-" * 60)

    for variant in range(1, 6):
        for chart_type in fixed_charts:
            if verbose:
                print(
                    f"  V{variant} {_VAL_COMP_VARIANT_SHORT_NAMES[variant]}"
                    f" ({chart_type.value})...",
                    end="",
                    flush=True,
                )

            result = _val_comp_run_single_variant(
                variant=variant, chart_type=chart_type, **common_kwargs
            )
            all_results[variant][chart_type] = result

            if verbose:
                fp = result["final_position"].detach().numpy()
                mh = result["min_barrier"]
                print(f" min_h={mh:.4f}, final=[{fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}]")

    if verbose:
        print()

    if global_z_max <= 0:
        matching_chart = ChartType.STEREO_NORTH
    else:
        matching_chart = ChartType.STEREO_SOUTH

    if verbose:
        print("Chart Invariance Analysis")
        print(f"(safe charts only, pole margin={POLE_MARGIN})")
        print(
            f"(Switching matches {matching_chart.value} for z in [{global_z_min:.2f},{global_z_max:.2f}])"
        )
        print("-" * 60)

    chart_invariance = {}
    for variant in range(1, 6):
        variant_charts = list(all_results[variant].keys())
        pair_diffs = {}
        for i, c1 in enumerate(variant_charts):
            for c2 in variant_charts[i + 1 :]:
                diff = _val_comp_trajectory_diff(
                    all_results[variant][c1]["positions"],
                    all_results[variant][c2]["positions"],
                )
                pair_key = f"{c1.value}_vs_{c2.value}"
                pair_diffs[pair_key] = diff

        if matching_chart in all_results[variant]:
            match_diff = _val_comp_trajectory_diff(
                all_results[variant][ChartType.SWITCHING]["positions"],
                all_results[variant][matching_chart]["positions"],
            )
        else:
            match_diff = 0.0

        passed = match_diff < tolerance
        chart_invariance[variant] = {
            "pair_diffs": pair_diffs,
            "match_diff": match_diff,
            "invariant": passed,
        }

        if verbose:
            name = _VAL_COMP_VARIANT_SHORT_NAMES[variant]
            p = "PASS" if passed else "FAIL"
            parts = " ".join(
                f"{k.split('_vs_')[0][:5]}v{k.split('_vs_')[1][:5]}={v:.2e}"
                for k, v in pair_diffs.items()
            )
            print(
                f"  {name:<22} Sw={matching_chart.value[7:]}:{match_diff:.2e} {p}  ({parts})"
            )

    if verbose:
        print()

    ref_chart = ChartType.SWITCHING

    if verbose:
        print("Cross-Variant Trajectory Differences (SWITCHING chart)")
        print("-" * 60)

    cross_diffs = {}
    for v1 in range(1, 6):
        for v2 in range(v1 + 1, 6):
            key = f"V{v1}_vs_V{v2}"
            diff = _val_comp_trajectory_diff(
                all_results[v1][ref_chart]["positions"],
                all_results[v2][ref_chart]["positions"],
            )
            cross_diffs[key] = diff
            if verbose:
                n1 = _VAL_COMP_VARIANT_SHORT_NAMES[v1]
                n2 = _VAL_COMP_VARIANT_SHORT_NAMES[v2]
                print(f"  {n1} vs {n2}: {diff:.4f}")

    if verbose:
        print()

    if verbose:
        print("Safety Analysis (SWITCHING chart)")
        print("-" * 60)
        for variant in range(1, 6):
            result = all_results[variant][ref_chart]
            always_safe = all(h >= -1e-6 for h in result["barrier_values"])
            mh = result["min_barrier"]
            fd = torch.norm(result["final_position"] - goal_norm).item()
            p = "SAFE" if always_safe else "VIOLATED"
            name = _VAL_COMP_VARIANT_SHORT_NAMES[variant]
            print(f"  {name:<20} min_h={mh:>8.4f}  goal_dist={fd:>6.4f}  {p}")

    return {
        "all_results": all_results,
        "chart_invariance": chart_invariance,
        "cross_variant_diffs": cross_diffs,
        "safe_charts": safe_charts,
        "z_range": (global_z_min, global_z_max),
        "x_init": x_init,
        "v_init": v_init,
        "goal_emb": goal_emb,
        "x_unsafe": x_unsafe,
        "r_unsafe": r_unsafe,
    }


def _val_comp_visualize_comparison(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize the 5-variant comparison."""
    ref_chart = ChartType.SWITCHING
    goal_emb = results["goal_emb"] / torch.norm(results["goal_emb"])
    x_unsafe = results["x_unsafe"] / torch.norm(results["x_unsafe"])
    r_unsafe = results["r_unsafe"]

    fig = plt.figure(figsize=(16, 5))

    ax1 = fig.add_subplot(131, projection="3d")
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacle boundary
    x_unsafe_np = x_unsafe.numpy()
    theta = np.linspace(0, 2 * np.pi, 50)
    if abs(x_unsafe_np[2]) < 0.9:
        v1 = np.cross(x_unsafe_np, [0, 0, 1])
    else:
        v1 = np.cross(x_unsafe_np, [1, 0, 0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(x_unsafe_np, v1)
    cos_r = np.cos(r_unsafe)
    sin_r = np.sin(r_unsafe)
    boundary_pts = np.array(
        [cos_r * x_unsafe_np + sin_r * (np.cos(t) * v1 + np.sin(t) * v2) for t in theta]
    )
    ax1.plot(
        boundary_pts[:, 0],
        boundary_pts[:, 1],
        boundary_pts[:, 2],
        color="red",
        linewidth=2,
        label="Obstacle",
    )
    ax1.scatter(*x_unsafe_np, color="red", s=30, marker="x")

    for variant in range(1, 6):
        result = results["all_results"][variant][ref_chart]
        traj = np.array([x.detach().cpu().numpy() for x in result["positions"]])
        ax1.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            color=_VAL_COMP_VARIANT_COLORS[variant],
            linewidth=2,
            alpha=0.7,
            label=_VAL_COMP_VARIANT_SHORT_NAMES[variant],
        )

    start = results["all_results"][1][ref_chart]["positions"][0].detach().numpy()
    ax1.scatter(*start, color="green", s=100, marker="o", label="Start")
    ax1.scatter(*goal_emb.numpy(), color="gold", s=150, marker="*", label="Goal")

    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.set_title("Trajectories on $S^2$")
    ax1.set_box_aspect([1, 1, 1])
    ax1.legend(loc="upper left", fontsize=6)

    ax2 = fig.add_subplot(132)
    for variant in range(1, 6):
        result = results["all_results"][variant][ref_chart]
        bv = result["barrier_values"]
        t = np.arange(len(bv)) * dt
        ax2.plot(
            t,
            bv,
            color=_VAL_COMP_VARIANT_COLORS[variant],
            linewidth=1.5,
            alpha=0.8,
            label=_VAL_COMP_VARIANT_SHORT_NAMES[variant],
        )

    ax2.axhline(y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Barrier Values")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(133)
    variants = list(range(1, 6))
    max_diffs = [results["chart_invariance"][v]["match_diff"] for v in variants]
    ax3.bar(
        [_VAL_COMP_VARIANT_SHORT_NAMES[v] for v in variants],
        max_diffs,
        color=[_VAL_COMP_VARIANT_COLORS[v] for v in variants],
        alpha=0.8,
    )
    ax3.axhline(y=1e-3, color="black", linestyle="--", linewidth=1.5, label="Tolerance")
    ax3.set_ylabel("Chart invariance error (match diff)")
    ax3.set_title("Chart Invariance")
    ax3.set_yscale("log")
    ax3.legend()
    ax3.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def run_validation_cbf_comparison(args):
    """Validation: 5-variant CBF comparison."""
    results = _val_comp_run_comparison(
        dt=args.dt,
        time_duration=args.duration,
        epsilon=args.epsilon,
        delta=args.delta,
        tolerance=args.tolerance,
        verbose=not args.quiet,
        integrator=args.integrator,
    )

    if args.visualize or args.save_path:
        _val_comp_visualize_comparison(results, save_path=args.save_path, dt=args.dt)

    all_invariant = all(r["invariant"] for r in results["chart_invariance"].values())

    if not args.quiet:
        print()
        if all_invariant:
            print("All variants are chart-invariant.")
        else:
            failed = [
                v for v, r in results["chart_invariance"].items() if not r["invariant"]
            ]
            print(f"Chart invariance FAILED for variants: {failed}")


# ============================================================================
# Validation: consistency (from run_s2_geometric_consistency_test.py)
# ============================================================================


def _val_cons_create_tasks(
    goal_emb: torch.Tensor,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
) -> List:
    """Create the PBDS tasks for the S^2 consistency test."""
    _ensure_pbds_imports()
    goal_emb = goal_emb / torch.norm(goal_emb)

    def f_distance(x: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten()
        return torch.norm(x_flat - goal_emb).view(1)

    attractor_task = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    def f_identity(x: torch.Tensor) -> torch.Tensor:
        return x.flatten()

    damping_task = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )

    return [attractor_task, damping_task]


def _val_cons_run_trajectory(
    system: S2DoubleIntegrator,
    pbds,
    num_steps: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Run a trajectory simulation."""
    positions = []
    velocities = []

    def accel_fn(p, v):
        a = pbds.compute_ddot_sigma(p, v)
        return a.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())

        x_new, v_new, a = system.step(a, accel_fn)
        pbds.clear_cache()

    return positions, velocities


def _val_cons_compute_trajectory_difference(
    traj1: List[torch.Tensor],
    traj2: List[torch.Tensor],
) -> float:
    """Compute the total difference between two trajectories."""
    total_diff = 0.0
    for x1, x2 in zip(traj1, traj2):
        total_diff += torch.norm(x1 - x2).item()
    return total_diff


def _val_cons_run_consistency_test(
    dt: float = 0.01,
    time_duration: float = 15.0,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
    tolerance: float = 1e-2,
    verbose: bool = True,
    integrator: str = "rk4",
) -> Dict:
    """Run the geometric consistency test."""
    _ensure_pbds_imports()
    num_steps = int(time_duration / dt)

    x_init = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    x_init = x_init / torch.norm(x_init)

    v_init = torch.tensor([2.0, 1.0, 1.0], dtype=torch.float64)

    goal_emb = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
    goal_emb = goal_emb / torch.norm(goal_emb)

    if verbose:
        print("S^2 Geometric Consistency Test")
        print("=" * 50)
        print(f"Integrator: {integrator}")
        print(f"Time step: {dt}")
        print(f"Duration: {time_duration}")
        print(f"Steps: {num_steps}")
        print(f"Initial position: {x_init.numpy()}")
        print(f"Initial velocity: {v_init.numpy()}")
        print(f"Goal: {goal_emb.numpy()}")
        print()

    trajectories = {}
    final_positions = {}

    for chart_type in [
        ChartType.STEREO_NORTH,
        ChartType.STEREO_SOUTH,
        ChartType.SWITCHING,
    ]:
        if verbose:
            print(f"Running with chart: {chart_type.value}...")

        system = S2DoubleIntegrator(
            dt=dt,
            chart_type=chart_type,
            goal_emb=goal_emb,
            integrator=integrator,
        )
        system.reset(x_init.clone(), v_init.clone())

        tasks = _val_cons_create_tasks(
            goal_emb=goal_emb,
            attractor_weight=attractor_weight,
            damping_weight=damping_weight,
            damping_factor=damping_factor,
        )
        pbds_obj = PBDS(
            tasks,
            internal_manifold_info=system.get_internal_manifold_info(),
        )

        positions, velocities = _val_cons_run_trajectory(system, pbds_obj, num_steps)
        trajectories[chart_type] = positions
        final_positions[chart_type] = positions[-1]

        if verbose:
            print(f"  Final position: {positions[-1].detach().numpy()}")
            distance_to_goal = torch.norm(positions[-1] - goal_emb).item()
            print(f"  Distance to goal: {distance_to_goal:.6f}")

    if verbose:
        print()
        print("Computing trajectory differences...")

    diff_north_south = _val_cons_compute_trajectory_difference(
        trajectories[ChartType.STEREO_NORTH],
        trajectories[ChartType.STEREO_SOUTH],
    )
    diff_south_switching = _val_cons_compute_trajectory_difference(
        trajectories[ChartType.STEREO_SOUTH],
        trajectories[ChartType.SWITCHING],
    )
    diff_switching_north = _val_cons_compute_trajectory_difference(
        trajectories[ChartType.SWITCHING],
        trajectories[ChartType.STEREO_NORTH],
    )

    total_diff = diff_north_south + diff_south_switching + diff_switching_north

    if verbose:
        print(
            f"Cumulative position difference over {len(trajectories[ChartType.SWITCHING])} states"
        )
        print(f"  North vs South: {diff_north_south:.2e}")
        print(f"  South vs Switching: {diff_south_switching:.2e}")
        print(f"  Switching vs North: {diff_switching_north:.2e}")
        print(f"  Total difference: {total_diff:.2e}")
        print()

    goal_tolerance = 5e-2
    converged = all(
        torch.norm(pos - goal_emb).item() < goal_tolerance
        for pos in final_positions.values()
    )

    consistent = total_diff < tolerance

    if verbose:
        print("Results:")
        print(
            f"  Geometric consistency: {'PASS' if consistent else 'FAIL'} (diff={total_diff:.2e}, tol={tolerance:.2e})"
        )
        print(
            f"  Goal convergence: {'PASS' if converged else 'FAIL'} (tol={goal_tolerance:.2e})"
        )

    return {
        "trajectories": trajectories,
        "final_positions": final_positions,
        "diff_north_south": diff_north_south,
        "diff_south_switching": diff_south_switching,
        "diff_switching_north": diff_switching_north,
        "total_diff": total_diff,
        "consistent": consistent,
        "converged": converged,
        "tolerance": tolerance,
        "goal_tolerance": goal_tolerance,
    }


def _val_cons_visualize_trajectories(
    trajectories: Dict,
    goal_emb: torch.Tensor,
    save_path: str = None,
):
    """Visualize the trajectories on the sphere."""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")

    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    colors = {
        ChartType.STEREO_NORTH: "blue",
        ChartType.STEREO_SOUTH: "red",
        ChartType.SWITCHING: "purple",
    }
    labels = {
        ChartType.STEREO_NORTH: "North Chart",
        ChartType.STEREO_SOUTH: "South Chart",
        ChartType.SWITCHING: "Switching",
    }

    for chart_type, traj in trajectories.items():
        positions = np.array([x.detach().cpu().numpy() for x in traj])
        ax.plot(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            color=colors[chart_type],
            label=labels[chart_type],
            linewidth=2,
            alpha=0.7,
        )

    start = trajectories[ChartType.STEREO_NORTH][0].detach().cpu().numpy()
    goal = goal_emb.detach().cpu().numpy()
    ax.scatter(*start, color="green", s=100, label="Start", marker="o")
    ax.scatter(*goal, color="red", s=100, label="Goal", marker="*")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("$S^2$ Geometric Consistency Test")
    ax.legend()

    ax.set_box_aspect([1, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()

    plt.close()


def run_validation_consistency(args):
    """Validation: Geometric consistency test."""
    results = _val_cons_run_consistency_test(
        dt=args.dt,
        time_duration=args.duration,
        tolerance=args.tolerance,
        verbose=not args.quiet,
        integrator=args.integrator,
    )

    if args.visualize or args.save_path:
        goal_emb = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
        goal_emb = goal_emb / torch.norm(goal_emb)
        _val_cons_visualize_trajectories(
            results["trajectories"],
            goal_emb,
            save_path=args.save_path,
        )


# ============================================================================
# Validation: sensitivity (from run_s2_robustness_sensitivity.py)
# ============================================================================


def _val_sens_create_pbds_tasks(
    goal_emb, attractor_weight=1.0, damping_weight=1.0, damping_factor=4.0
):
    _ensure_pbds_imports()
    goal_emb = goal_emb / torch.norm(goal_emb)

    def f_distance(x):
        return torch.norm(x.flatten() - goal_emb).view(1)

    attractor = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    def f_identity(x):
        return x.flatten()

    damping = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )
    return [attractor, damping]


def _val_sens_make_ecbf_task(system, x_unsafe, r_unsafe, poles):
    """Create ECBF CLFCBFTask with given pole placement p1=p2=poles."""
    _ensure_pbds_imports()
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)
    kappa = torch.tensor([poles * poles, 2.0 * poles], dtype=DTYPE)

    def h(state):
        uv = state[:2]
        x_emb = system._chart_to_emb(uv)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    f_dyn, g_dyn = system.get_chart_ecbf_dynamics_fns()
    ecbf = ControlBarrierFunction(h=h, f=f_dyn, g=g_dyn, relative_degree=2, Kappa=kappa)

    def f_cbf(sigma):
        return sigma.flatten()

    return CLFCBFTask(
        f=f_cbf,
        control_fn=ecbf,
        name=f"ECBF_p{poles}",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )


def _val_sens_make_bcbf_task(system, x_unsafe, r_unsafe, epsilon, delta):
    """Create BCBF CLFCBFTask with given epsilon."""
    _ensure_pbds_imports()
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def h0(uv):
        x_emb = system._chart_to_emb(uv)
        return geodesic_distance(x_emb, x_unsafe_norm) - r_unsafe

    bcbf = BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=s2_metric_tensor_torch,
        christoffel_fn=s2_christoffel_torch,
        n_dims=2,
        epsilon=epsilon,
        delta=delta,
    )

    def f_cbf(sigma):
        return sigma.flatten()

    return CLFCBFTask(
        f=f_cbf,
        control_fn=bcbf,
        name=f"BCBF_eps{epsilon}",
        parent_manifold=S2ManifoldType.SIGMA_SPACE,
    )


def _val_sens_run_pbds_with_cbf(
    goal_emb,
    x_init,
    v_init,
    x_unsafe,
    r_unsafe,
    dt,
    num_steps,
    cbf_task,
    integrator="rk4",
):
    """Run PBDS with a single CBF task."""
    _ensure_pbds_imports()
    system = S2DoubleIntegrator(
        dt=dt,
        chart_type=ChartType.STEREO_SOUTH,
        goal_emb=goal_emb,
        integrator=integrator,
        dynamics_type=DynamicsType.EUCLIDEAN,
    )
    system.reset(x_init.clone(), v_init.clone())

    pbds_tasks = _val_sens_create_pbds_tasks(goal_emb)
    cbf_task_instance = cbf_task(system)

    pbds_obj = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=[cbf_task_instance],
    )

    return run_pbds_trajectory(system, pbds_obj, num_steps, x_unsafe, r_unsafe)


def _val_sens_run_scenario3a(params, dt, duration, integrator, verbose):
    """ECBF recovery from h0 < 0 with three pole placements."""
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)
    x_init_unsafe = x_unsafe_norm * 1.0
    v_init = torch.tensor([0.0, 0.1, 0.0], dtype=DTYPE)

    pole_values = [1.0, 5.0, 10.0]

    if verbose:
        h0_init = (
            geodesic_distance(
                x_init_unsafe / torch.norm(x_init_unsafe), x_unsafe_norm
            ).item()
            - r_unsafe
        )
        print("Scenario 3A: Recovery from outside safe set")
        print("-" * 60)
        print(f"  Initial h0 = {h0_init:.4f} (inside obstacle)")

    results = {}
    for poles in pole_values:
        label = f"p={poles}"
        if verbose:
            print(f"  {label}...", end="", flush=True)

        def make_cbf(system, _poles=poles):
            return _val_sens_make_ecbf_task(system, x_unsafe, r_unsafe, _poles)

        result = _val_sens_run_pbds_with_cbf(
            goal_emb,
            x_init_unsafe,
            v_init,
            x_unsafe,
            r_unsafe,
            dt,
            num_steps,
            make_cbf,
            integrator,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            final_h = result["barrier_values"][-1] if result["barrier_values"] else 0
            print(f" min_h={mh:.4f}, final_h={final_h:.4f}")

    return results


def _val_sens_run_scenario3b(params, dt, duration, integrator, verbose):
    """ECBF pole placement with safe initial condition."""
    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    pole_values = [0.5, 2.0, 10.0]

    if verbose:
        print("\nScenario 3B: ECBF pole placement sensitivity")
        print("-" * 60)

    results = {}
    for poles in pole_values:
        label = f"p={poles}"
        if verbose:
            print(f"  {label}...", end="", flush=True)

        def make_cbf(system, _poles=poles):
            return _val_sens_make_ecbf_task(system, x_unsafe, r_unsafe, _poles)

        result = _val_sens_run_pbds_with_cbf(
            goal_emb,
            x_init,
            v_init,
            x_unsafe,
            r_unsafe,
            dt,
            num_steps,
            make_cbf,
            integrator,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(f" min_h={mh:.4f} {safe}")

    return results


def _val_sens_run_scenario3c(params, dt, duration, integrator, verbose):
    """BCBF with varying epsilon."""
    x_init = params["x_init"]
    v_init = params["v_init"]
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)
    delta = 0.1

    epsilon_values = [0.01, 0.1, 1.0]

    if verbose:
        print("\nScenario 3C: BCBF epsilon sensitivity")
        print("-" * 60)

    results = {}
    for eps in epsilon_values:
        label = f"eps={eps}"
        if verbose:
            print(f"  {label}...", end="", flush=True)

        def make_cbf(system, _eps=eps):
            return _val_sens_make_bcbf_task(system, x_unsafe, r_unsafe, _eps, delta)

        result = _val_sens_run_pbds_with_cbf(
            goal_emb,
            x_init,
            v_init,
            x_unsafe,
            r_unsafe,
            dt,
            num_steps,
            make_cbf,
            integrator,
        )
        results[label] = result

        if verbose:
            mh = result["min_barrier"]
            safe = "SAFE" if mh >= -1e-6 else "VIOLATED"
            print(f" min_h={mh:.4f} {safe}")

    return results


def _val_sens_run_scenario3d(params, dt, duration, integrator, verbose):
    """Boundary initial conditions."""
    goal_emb = params["goal_emb"]
    x_unsafe = params["x_unsafe"]
    r_unsafe = params["r_unsafe"]
    num_steps = int(duration / dt)

    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    if verbose:
        print("\nScenario 3D: Boundary behavior")
        print("-" * 60)

    if abs(x_unsafe_norm[2].item()) < 0.9:
        t1 = torch.linalg.cross(
            x_unsafe_norm, torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
        )
    else:
        t1 = torch.linalg.cross(
            x_unsafe_norm, torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        )
    t1 = t1 / torch.norm(t1)
    t2 = torch.linalg.cross(x_unsafe_norm, t1)
    t2 = t2 / torch.norm(t2)

    x_boundary = (
        torch.cos(torch.tensor(r_unsafe)) * x_unsafe_norm
        + torch.sin(torch.tensor(r_unsafe)) * t1
    )

    results = {}

    # (a) ECBF: h0=0, velocity away from obstacle
    v_away = t1 * 0.3
    v_away = v_away - torch.dot(v_away, x_boundary) * x_boundary

    def make_ecbf_a(system):
        return _val_sens_make_ecbf_task(system, x_unsafe, r_unsafe, 2.0)

    if verbose:
        h0_a = geodesic_distance(x_boundary, x_unsafe_norm).item() - r_unsafe
        print(f"  (a) ECBF, h0={h0_a:.4f}, hdot>0...", end="", flush=True)

    result_a = _val_sens_run_pbds_with_cbf(
        goal_emb,
        x_boundary,
        v_away,
        x_unsafe,
        r_unsafe,
        dt,
        num_steps,
        make_ecbf_a,
        integrator,
    )
    results["(a) h0=0, away"] = result_a
    if verbose:
        print(f" min_h={result_a['min_barrier']:.4f}")

    # (b) ECBF: h0=0, velocity tangent to boundary
    v_tangent = t2 * 0.3
    v_tangent = v_tangent - torch.dot(v_tangent, x_boundary) * x_boundary

    if verbose:
        print("  (b) ECBF, h0~0, hdot=0...", end="", flush=True)

    result_b = _val_sens_run_pbds_with_cbf(
        goal_emb,
        x_boundary,
        v_tangent,
        x_unsafe,
        r_unsafe,
        dt,
        num_steps,
        make_ecbf_a,
        integrator,
    )
    results["(b) h0=0, tangent"] = result_b
    if verbose:
        print(f" min_h={result_b['min_barrier']:.4f}")

    # (c) BCBF: h0=0, zero velocity (e_x = 0)
    v_zero = torch.zeros(3, dtype=DTYPE)

    def make_bcbf_c(system):
        return _val_sens_make_bcbf_task(system, x_unsafe, r_unsafe, 1.0, 0.1)

    if verbose:
        print("  (c) BCBF, h0~0, v=0...", end="", flush=True)

    result_c = _val_sens_run_pbds_with_cbf(
        goal_emb,
        x_boundary,
        v_zero,
        x_unsafe,
        r_unsafe,
        dt,
        num_steps,
        make_bcbf_c,
        integrator,
    )
    results["(c) BCBF, h0=0, v=0"] = result_c
    if verbose:
        print(f" min_h={result_c['min_barrier']:.4f}")

    return results


def _val_sens_run_scenario3(
    dt=0.01, duration=5.0, integrator="rk4", verbose=True, sub=None
):
    params = get_default_scenario_params()

    if verbose:
        print("Scenario 3: Robustness and Parameter Sensitivity")
        print("=" * 60)

    results = {}

    if sub is None or sub == "3a":
        results["3a"] = _val_sens_run_scenario3a(
            params, dt, duration, integrator, verbose
        )
    if sub is None or sub == "3b":
        results["3b"] = _val_sens_run_scenario3b(
            params, dt, duration, integrator, verbose
        )
    if sub is None or sub == "3c":
        results["3c"] = _val_sens_run_scenario3c(
            params, dt, duration, integrator, verbose
        )
    if sub is None or sub == "3d":
        results["3d"] = _val_sens_run_scenario3d(
            params, dt, duration, integrator, verbose
        )

    return {"results": results, "params": params}


def _val_sens_visualize_scenario3(data, save_path=None, dt=0.01):
    from safepbds.utils.s2_experiment_utils import (
        plot_barrier_timeseries,
        save_or_show,
    )

    data["params"]
    results = data["results"]
    n_panels = len(results)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0
    for sub_key, sub_results in results.items():
        ax = axes[panel_idx]
        plot_barrier_timeseries(ax, sub_results, dt)
        ax.set_title(f"Scenario {sub_key.upper()}")
        ax.legend(fontsize=7)
        panel_idx += 1

    plt.tight_layout()
    save_or_show(fig, save_path)


def run_validation_sensitivity(args):
    """Validation: Robustness and parameter sensitivity (Scenario 3)."""
    data = _val_sens_run_scenario3(
        dt=args.dt,
        duration=args.duration,
        integrator=args.integrator,
        verbose=not args.quiet,
        sub=args.sub,
    )

    if args.visualize or args.save_path:
        _val_sens_visualize_scenario3(data, save_path=args.save_path, dt=args.dt)


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Generate all S^2 paper figures and run experiments"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=["0", "1", "2a", "2b", "3", "4", "legend", "all"],
        help="Generate paper figure for scenario",
    )
    group.add_argument(
        "--validation",
        type=str,
        default=None,
        choices=[
            "pullback_cbf",
            "pbds_full",
            "cbf_comparison",
            "consistency",
            "sensitivity",
            "all",
        ],
    )
    group.add_argument("--metrics", action="store_true")
    group.add_argument("--chart-switch", action="store_true")
    group.add_argument("--bcbf-recovery", action="store_true")

    # Shared args
    parser.add_argument("--output-dir", type=str, default="figures/")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show interactive matplotlib window instead of saving PDFs",
    )
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--duration", type=float, default=10.0)

    # Validation args
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument(
        "--sub",
        type=str,
        default=None,
        choices=["3a", "3b", "3c", "3d"],
        help="Sub-scenario for sensitivity validation",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--integrator", type=str, default="rk4", choices=["euler", "rk4", "dopri5"]
    )
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache PBDS sims for figure-2 scenarios so "
        "visual iteration skips re-simulation. "
        "Defaults to <output-dir>/_cache.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the sim cache and force re-simulation.",
    )

    args = parser.parse_args()

    global _INTERACTIVE
    if args.show:
        _INTERACTIVE = True

    os.makedirs(args.output_dir, exist_ok=True)

    # --scenario mode
    if args.scenario is not None:
        params = get_default_scenario_params()
        b = params["b"]

        if _INTERACTIVE:
            print("Generating S^2 experiment figures (interactive mode)")
        else:
            print(f"Generating S^2 experiment figures -> {args.output_dir}")
        print(f"  dt={args.dt}, duration={args.duration}")

        if args.scenario in ("0", "all"):
            generate_fig_scenario0(params, args.dt, args.duration, b, args.output_dir)
        if args.scenario in ("1", "all"):
            generate_fig_scenario1_cbf(
                params, args.dt, args.duration, b, args.output_dir
            )
        if args.scenario in ("2a", "all"):
            generate_fig_scenario2a(params, args.dt, args.duration, args.output_dir)
        cache_dir = (
            None
            if args.no_cache
            else (args.cache_dir or os.path.join(args.output_dir, "_cache"))
        )
        cache = lambda name: (
            None
            if cache_dir is None
            else os.path.join(cache_dir, f"fig_s2_{name}_data.pt")
        )
        if args.scenario in ("2b", "all"):
            generate_fig_scenario2b(
                params, args.dt, args.duration, args.output_dir, cache_path=cache("2b")
            )
        if args.scenario in ("3", "all"):
            generate_fig_scenario3_recovery(
                params, args.dt, args.duration, args.output_dir
            )
        if args.scenario in ("4", "all"):
            generate_fig_scenario4_steered_action(
                params, args.dt, args.duration, args.output_dir, cache_path=cache("4")
            )
        if args.scenario in ("legend", "all"):
            generate_fig_s2_legend(args.output_dir)

        print("Done!")

    # --validation mode
    elif args.validation is not None:
        validation_runners = {
            "pullback_cbf": run_validation_pullback_cbf,
            "pbds_full": run_validation_pbds_full,
            "cbf_comparison": run_validation_cbf_comparison,
            "consistency": run_validation_consistency,
            "sensitivity": run_validation_sensitivity,
        }

        if args.validation == "all":
            for name, runner in validation_runners.items():
                print("\n" + "=" * 70)
                print(f"Running validation: {name}")
                print("=" * 70)
                runner(args)
        else:
            validation_runners[args.validation](args)

    # --metrics mode
    elif args.metrics:
        run_metrics_experiment(args)

    # --chart-switch mode
    elif args.chart_switch:
        run_chart_switch_experiment(args)

    # --bcbf-recovery mode
    elif args.bcbf_recovery:
        run_bcbf_recovery_experiment(args)


if __name__ == "__main__":
    main()
