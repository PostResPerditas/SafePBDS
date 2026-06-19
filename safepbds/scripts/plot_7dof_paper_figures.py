"""Generate publication figures for the 7-DOF paper experiments.

Reads .npz data produced by run_7dof_paper_experiments.py and generates PDFs.

Usage:
    python safepbds/scripts/plot_7dof_paper_figures.py \
        --data-dir sim_results/ --fig-dir figures/
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "font.family": "serif",
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
    }
)
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from safepbds.scripts.run_7dof_paper_experiments import load_run_data


def _set_equal_scale_3d(ax, margin=0.08):
    """Set equal visual scale per unit on all axes without wasted space.

    Uses set_box_aspect so that 1 m in X, Y, Z all appear the same length
    on screen, but each axis only spans its data range (plus margin).
    """
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    ranges = limits[:, 1] - limits[:, 0]
    centers = limits.mean(axis=1)
    padded = ranges * (1 + margin)
    ax.set_xlim3d([centers[0] - padded[0] / 2, centers[0] + padded[0] / 2])
    ax.set_ylim3d([centers[1] - padded[1] / 2, centers[1] + padded[1] / 2])
    ax.set_zlim3d([centers[2] - padded[2] / 2, centers[2] + padded[2] / 2])
    ax.set_box_aspect(padded / padded.max())


def _draw_frame(ax, pos, quat_wxyz, scale=0.04, lw=1.5):
    """Draw a coordinate frame (RGB arrows for XYZ) at the given position."""
    q = quat_wxyz
    rot = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()  # wxyz -> xyzw
    colors = ["red", "green", "blue"]
    for i in range(3):
        d = rot[:, i] * scale
        ax.quiver(
            pos[0],
            pos[1],
            pos[2],
            d[0],
            d[1],
            d[2],
            color=colors[i],
            arrow_length_ratio=0.2,
            lw=lw,
        )


def plot_safety_figures(data_dir, fig_dir):
    """Safety figures using full pose (6-DOF) tracking.

    Panels:
      (a) 3D EE trajectories with obstacle and orientation frames
      (b) h_obs(t): full vs no_obs
    """
    d_full, c_full = load_run_data(os.path.join(data_dir, "pose_full.npz"))
    d_noobs, c_noobs = load_run_data(os.path.join(data_dir, "pose_no_obs.npz"))

    float(c_full["dt"])
    obs_pos = np.array(c_full["obstacle_pos"])
    obs_rad = float(c_full["obstacle_radius"])
    goal_quat = np.array(c_full["goal_quat"])  # wxyz
    goal_pos = np.array(c_full["goal_pos"])

    # --- (a) 3D trajectories (full pose tracking) ---
    frame_scale = 0.04

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")

    pos_full = d_full["ee_pos"]
    pos_noobs = d_noobs["ee_pos"]

    # Line-style convention: solid where h_obs >= 0 (safe), dashed where
    # h_obs < 0 (constraint violated).  Applies to ALL trajectories.  Each
    # trajectory has ONE color; the line style switches at the boundary
    # rather than being overlaid with a second color.
    # Colors are kept in sync with animate_safety_demo.py:PANEL_COLORS so
    # the paper figure and the demo video read as the same experiment.
    full_color = (0.55, 0.20, 0.75)  # purple
    no_obs_color = (0.85, 0.30, 0.30)  # red

    ax.plot(
        pos_full[:, 0],
        pos_full[:, 1],
        pos_full[:, 2],
        color=full_color,
        ls="-",
        lw=2.0,
        label="With obstacle CBF",
    )

    # Split the ablation trajectory into contiguous segments at the obstacle
    # boundary and plot each segment with the style that matches the sign of
    # h_obs along it (solid outside, dashed inside).
    dists = np.linalg.norm(pos_noobs - obs_pos, axis=1)
    inside = dists < obs_rad
    changes = np.diff(inside.astype(int))
    trans = np.where(changes != 0)[0] + 1  # first index of each new segment
    boundaries = [0] + list(trans) + [len(pos_noobs)]
    no_obs_lw = 1.8
    labeled = False
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if s >= e:
            continue
        # Extend by one sample on each side so adjacent segments visually
        # connect across the obstacle boundary.
        s_ext = max(0, s - 1)
        e_ext = min(len(pos_noobs), e + 1)
        seg = pos_noobs[s_ext:e_ext]
        is_inside = bool(inside[s])
        ax.plot(
            seg[:, 0],
            seg[:, 1],
            seg[:, 2],
            color=no_obs_color,
            ls="--" if is_inside else "-",
            lw=no_obs_lw,
            zorder=4 if is_inside else 2,
            label=None if labeled else "Without obstacle CBF",
        )
        labeled = True

    # Start and goal markers (frames to show pose, plus small markers for legend).
    # Match Figure 2's color scheme: green dot for start, yellow star for goal.
    start_quat = d_full["ee_quat"][0]
    _draw_frame(ax, pos_full[0], start_quat, scale=frame_scale * 1.5, lw=2.0)
    ax.scatter(*pos_full[0], c="green", s=80, marker="o", zorder=5, label="Start")
    ax.scatter(
        *goal_pos,
        c="gold",
        s=160,
        marker="*",
        zorder=5,
        edgecolors="black",
        linewidths=0.5,
        label="Goal",
    )

    # Orientation frames at equal arc-length intervals along both trajectories
    n_frames = 5
    for d in [d_full, d_noobs]:
        pos, quat = d["ee_pos"], d["ee_quat"]
        # Compute cumulative arc length
        diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(diffs)])
        # Sample at equal arc-length intervals (skip start and end)
        targets = np.linspace(0, arc[-1], n_frames + 2)[1:-1]
        for s in targets:
            idx = np.searchsorted(arc, s)
            idx = min(idx, len(pos) - 1)
            _draw_frame(ax, pos[idx], quat[idx], scale=frame_scale, lw=1.0)
    # Goal orientation frame (larger)
    _draw_frame(ax, goal_pos, goal_quat, scale=frame_scale * 1.5, lw=2.0)

    # Obstacle sphere (wireframe)
    u_s = np.linspace(0, 2 * np.pi, 20)
    v_s = np.linspace(0, np.pi, 12)
    xs = obs_pos[0] + obs_rad * np.outer(np.cos(u_s), np.sin(v_s))
    ys = obs_pos[1] + obs_rad * np.outer(np.sin(u_s), np.sin(v_s))
    zs = obs_pos[2] + obs_rad * np.outer(np.ones_like(u_s), np.cos(v_s))
    ax.plot_wireframe(xs, ys, zs, color="red", alpha=0.25, lw=0.5)

    ax.view_init(elev=25, azim=-140)
    # Tight zoom: minimal margin around data so the trajectory dominates.
    _set_equal_scale_3d(ax, margin=0.0)
    # Orthographic projection avoids perspective foreshortening and reduces
    # whitespace caused by the projection cube extending beyond the data.
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    # No 3D axes/labels: explicit axes/ticks add visual clutter without
    # reading well at 0.48\columnwidth.
    ax.set_axis_off()
    # Make the axes fill the figure so pdfcrop can trim the remaining margins.
    ax.set_position([0, 0, 1, 1])
    # Place the legend outside the data envelope so it never overlaps the
    # trajectories or obstacle.
    ax.legend(
        fontsize=20,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.0),
        handlelength=1.5,
        labelspacing=0.3,
        borderpad=0.3,
    )
    fig.subplots_adjust(bottom=0.0, left=0.0, right=1.0, top=1.0)
    plt.savefig(
        os.path.join(fig_dir, "fig_7dof_safety_3d.pdf"),
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close()

    print(f"Safety figures saved to {fig_dir}")


def _get_arm_skeleton(system, joint_pos):
    """Get 3D positions of arm link chain for a given joint config."""
    import mujoco as mj

    # Bodies: base(2), link1(3), link3(5), link4(6), link5(7), link7(9), EE(10)
    body_ids = [2, 3, 5, 6, 7, 9, 10]
    system.data.qpos[: system.nq] = joint_pos
    mj.mj_forward(system.model, system.data)
    return np.array([system.data.xpos[bid].copy() for bid in body_ids])


def plot_steering_figures(data_dir, fig_dir):
    """Steering + Homotopy figures (position-only R^3 tracking).

    Panels:
      (a) 3D arm silhouettes showing different configurations around obstacle
      (b) h_obs(t) for all homotopy runs
    """
    from safepbds.scripts.run_7dof_paper_experiments import _create_system

    d_auto, c_auto = load_run_data(os.path.join(data_dir, "homotopy_auto.npz"))
    d_left, c_left = load_run_data(os.path.join(data_dir, "homotopy_left.npz"))
    d_right, c_right = load_run_data(os.path.join(data_dir, "homotopy_right.npz"))

    dt = float(c_auto["dt"])
    obs_pos = np.array(c_auto["obstacle_pos"])
    obs_rad = float(c_auto["obstacle_radius"])
    goal_pos = np.array(c_auto["goal_pos"])

    system = _create_system(dt=dt)

    # --- (a) 3D arm silhouettes + EE trajectories ---
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")

    # EE trajectory (show one; they nearly overlap for position-only)
    ee_auto = d_auto["ee_pos"]
    ax.plot(
        ee_auto[:, 0],
        ee_auto[:, 1],
        ee_auto[:, 2],
        color="gray",
        lw=1.5,
        alpha=0.5,
        label="EE trajectory",
    )

    # Arm silhouettes at key timepoints for left and right
    # Show at t=20% (peak divergence during steering) and t=50% (converging)
    for d, color, label in [
        (d_left, "blue", r"Steer left ($+u$)"),
        (d_right, "red", r"Steer right ($-u$)"),
    ]:
        jp = d["joint_pos"]
        for i, frac in enumerate([0.20, 0.50]):
            idx = int(frac * (len(jp) - 1))
            skel = _get_arm_skeleton(system, jp[idx])
            alpha = 0.8 if frac == 0.20 else 0.35
            lw = 4.0 if frac == 0.20 else 2.5
            ax.plot(
                skel[:, 0],
                skel[:, 1],
                skel[:, 2],
                color=color,
                lw=lw,
                alpha=alpha,
                solid_capstyle="round",
                label=label if i == 0 else None,
            )
            ax.scatter(
                skel[1:-1, 0],
                skel[1:-1, 1],
                skel[1:-1, 2],
                color=color,
                s=25,
                alpha=alpha,
                zorder=5,
            )

    # Autonomous arm at t=20% (for comparison)
    jp_auto = d_auto["joint_pos"]
    idx_auto = int(0.20 * (len(jp_auto) - 1))
    skel_auto = _get_arm_skeleton(system, jp_auto[idx_auto])
    ax.plot(
        skel_auto[:, 0],
        skel_auto[:, 1],
        skel_auto[:, 2],
        color="black",
        lw=3.0,
        alpha=0.5,
        ls="--",
        label=r"Autonomous ($u=0$)",
    )

    # Start and goal markers
    ax.scatter(*ee_auto[0], c="green", s=80, marker="o", zorder=5, label="Start")
    ax.scatter(*goal_pos, c="green", s=120, marker="*", zorder=5, label="Goal")

    # Obstacle sphere (wireframe)
    u_s = np.linspace(0, 2 * np.pi, 20)
    v_s = np.linspace(0, np.pi, 12)
    xs = obs_pos[0] + obs_rad * np.outer(np.cos(u_s), np.sin(v_s))
    ys = obs_pos[1] + obs_rad * np.outer(np.sin(u_s), np.sin(v_s))
    zs = obs_pos[2] + obs_rad * np.outer(np.ones_like(u_s), np.cos(v_s))
    ax.plot_wireframe(xs, ys, zs, color="red", alpha=0.25, lw=0.5)

    ax.set_xlabel(r"$x$ (m)", labelpad=10)
    ax.set_ylabel(r"$y$ (m)", labelpad=10)
    ax.set_zlabel(r"$z$ (m)", labelpad=6)
    ax.view_init(elev=25, azim=-135)
    _set_equal_scale_3d(ax)
    ax.legend(fontsize=10, loc="upper left")
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_locator(plt.MaxNLocator(5))
        axis.set_tick_params(labelsize=10, pad=2)
    ax.grid(False)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("none")
    fig.subplots_adjust(bottom=0.05, left=0.05, right=0.95, top=0.95)
    plt.savefig(
        os.path.join(fig_dir, "fig_7dof_homotopy_3d.pdf"),
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close()

    # --- (b) h_obs(t) for homotopy ---
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for d, color, label in [
        (d_auto, "black", "Autonomous"),
        (d_left, "blue", "Steer left"),
        (d_right, "red", "Steer right"),
    ]:
        t = np.arange(len(d["obstacle_h"])) * dt
        h_min = np.min(d["obstacle_h"], axis=1)
        ax.plot(t, h_min, color=color, lw=1.5, label=label)
    ax.axhline(0, color="black", ls="--", lw=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\min_l h_{\mathrm{obs},l}(t)$")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.savefig(
        os.path.join(fig_dir, "fig_7dof_homotopy_h.pdf"), dpi=200, bbox_inches="tight"
    )
    plt.close()

    system.close()
    print(f"Steering figures saved to {fig_dir}")


def main():
    parser = argparse.ArgumentParser()
    default_data = os.path.join(os.path.dirname(__file__), "..", "..", "sim_results")
    default_figs = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
    parser.add_argument("--data-dir", default=default_data)
    parser.add_argument("--fig-dir", default=default_figs)
    args = parser.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    plot_safety_figures(args.data_dir, args.fig_dir)
    plot_steering_figures(args.data_dir, args.fig_dir)


if __name__ == "__main__":
    main()
