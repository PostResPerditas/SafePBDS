"""Demo-video animation of the 7-DOF homotopy steering experiment.

Renders the three homotopy trajectories (autonomous u=0, left u=+15, right
u=-15) side-by-side as a 3D MuJoCo animation, with the applied action u(t)
plotted underneath and a time cursor that sweeps the trajectory.

Companion to fig_7dof_homotopy_3d.png in the TRO25 paper.  The static figure
shows the three arms overlaid; this script unrolls them over time to
illustrate how the null-space steering torque on joint 1 drives the redundant
arm into distinct homotopy classes around the obstacle while the end-effector
converges to the same position goal.

Usage:
    MUJOCO_GL=egl python safepbds/scripts/animate_homotopy_demo.py \\
        --data-dir sim_results \\
        --output docs/homotopy_demo.mp4
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from safepbds.systems.mujoco_panda_pose import MuJoCoPandaPose

# Match the TRO25 manuscript (Times New Roman serif body text + STIX math).
# Liberation Serif / Nimbus Roman are metric-compatible fallbacks for
# systems without the proprietary Times New Roman file installed.
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Times",
    "DejaVu Serif",
]
matplotlib.rcParams["mathtext.fontset"] = "stix"

DTYPE = torch.float64

HOMOTOPY_STEER_DURATION_S = 3.5

# Manuscript (evaluation_sim.tex, sec:7dof_steered):
#   "the $+u$ arm (blue) passes on one side while the $-u$ arm (purple)
#    passes on the other"
# and Example~\ref{ex:7dof}:
#   "$u = \pm 15$ rad/s^2 for the first 3.5 s, then $u = 0$"
PANEL_TITLES = {
    "auto": r"Autonomous  ($u = 0$)",
    "left": r"$u = +15$ on joint 1",
    "right": r"$u = -15$ on joint 1",
}

ARM_COLORS = {
    "auto": np.array([0.80, 0.80, 0.80]),
    "left": np.array([0.40, 0.65, 1.00]),
    "right": np.array([0.85, 0.35, 1.00]),
}


def load_run_data(filepath):
    loaded = np.load(filepath, allow_pickle=True)
    config_keys = loaded["config_keys"]
    config = {}
    for k in config_keys:
        k_str = str(k)
        val = loaded[f"config_{k_str}"]
        config[k_str] = val.item() if val.ndim == 0 else val
    data = {
        k: loaded[k]
        for k in loaded.files
        if k != "config_keys" and not k.startswith("config_")
    }
    return data, config


def make_renderer(
    obs_pos, obs_rad, width, height, azimuth, elevation, distance, lookat
):
    import mujoco as mj

    system = MuJoCoPandaPose(
        dt=0.002,
        render_mode=None,
        safety_body_names=["panda-link4", "panda-link5", "panda-link6"],
        dtype=DTYPE,
    )
    system.set_obstacle(obs_pos, obs_rad)
    system.reset(keyframe="home")

    # Hide the floor / ground plane for a clean background.
    for gid in range(system.model.ngeom):
        if system.model.geom_type[gid] == mj.mjtGeom.mjGEOM_PLANE:
            system.model.geom_rgba[gid, 3] = 0.0

    system.model.vis.global_.offwidth = max(width, system.model.vis.global_.offwidth)
    system.model.vis.global_.offheight = max(height, system.model.vis.global_.offheight)
    renderer = mj.Renderer(system.model, height=height, width=width)

    camera = mj.MjvCamera()
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance
    camera.lookat[:] = lookat

    scene_option = mj.MjvOption()
    return system, renderer, camera, scene_option


def _make_axis_mat(direction):
    """Build a 3x3 rotation matrix whose +Z column points along `direction`."""
    z = np.asarray(direction, dtype=np.float64)
    z = z / (np.linalg.norm(z) + 1e-12)
    x = np.cross([1, 0, 0], z) if abs(z[0]) < 0.9 else np.cross([0, 1, 0], z)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _add_action_arc(system, scene, joint_idx, u_value, color):
    """Add curved-arrow scene geoms visualizing an action `u` on joint k.

    The arc lies in the plane perpendicular to the joint axis at the joint
    location and is swept in the +/- direction following sign(u).  Visualizes
    the manuscript's "$u$ injects an acceleration on joint 1" interface.
    """
    import mujoco as mj

    joint_id = mj.mj_name2id(
        system.model, mj.mjtObj.mjOBJ_JOINT, f"panda-joint{joint_idx + 1}"
    )
    joint_axis_local = system.model.jnt_axis[joint_id]
    body_id = system.model.jnt_bodyid[joint_id]
    body_rot = system.data.xmat[body_id].reshape(3, 3)
    axis_w = body_rot @ joint_axis_local
    axis_w = axis_w / np.linalg.norm(axis_w)

    parent_bid = max(0, body_id - 1)
    parent_pos = system.data.xpos[parent_bid].copy()
    body_pos = system.data.xpos[body_id].copy()
    center = 0.6 * body_pos + 0.4 * parent_pos

    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(axis_w, up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    u_basis = np.cross(axis_w, up)
    u_basis = u_basis / np.linalg.norm(u_basis)
    v_basis = np.cross(axis_w, u_basis)

    sign = 1.0 if u_value > 0 else -1.0
    arc_radius = 0.16
    arc_sweep = sign * np.pi * 1.2
    n_pts = 36
    bead_radius = 0.010
    # Offset the -u arc by 180° so its arrowhead lands on the camera-facing
    # side of the robot (mirroring the +u arrowhead).  With sweep > 180°,
    # without this offset the CW arrow tip ends up occluded behind the arm.
    start_angle = 0.0 if sign > 0 else np.pi
    angles = np.linspace(start_angle, start_angle + arc_sweep, n_pts)

    idx = scene.ngeom
    for k, a in enumerate(angles):
        if idx >= scene.maxgeom:
            break
        pt = center + arc_radius * (np.cos(a) * u_basis + np.sin(a) * v_basis)
        r = bead_radius * (0.45 + 0.55 * k / (n_pts - 1))
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([r, 0, 0]),
            pt,
            np.eye(3).flatten(),
            color,
        )
        idx += 1

    if idx < scene.maxgeom:
        a_end = angles[-1]
        p_end = center + arc_radius * (
            np.cos(a_end) * u_basis + np.sin(a_end) * v_basis
        )
        tangent = (-np.sin(a_end) * u_basis + np.cos(a_end) * v_basis) * sign
        arrow_mat = _make_axis_mat(tangent)
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_ARROW1,
            np.array([0.028, 0.028, 0.07]),
            p_end,
            arrow_mat.flatten(),
            color,
        )
        idx += 1

    scene.ngeom = idx


def render_frame(
    system,
    renderer,
    camera,
    scene_option,
    joint_pos,
    obs_pos,
    obs_rad,
    goal_pos,
    u_value=0.0,
    arc_color=None,
):
    import mujoco as mj

    system.data.qpos[: system.nq] = joint_pos
    mj.mj_forward(system.model, system.data)
    renderer.update_scene(system.data, camera, scene_option)
    scene = renderer._scene
    idx = scene.ngeom
    if idx < scene.maxgeom:
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([obs_rad, 0, 0]),
            obs_pos,
            np.eye(3).flatten(),
            np.array([1.0, 0.3, 0.3, 0.7]),
        )
        idx += 1
    if idx < scene.maxgeom:
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([0.018, 0, 0]),
            goal_pos,
            np.eye(3).flatten(),
            np.array([0.2, 0.9, 0.2, 0.95]),
        )
        idx += 1
    scene.ngeom = idx

    if abs(u_value) > 1e-9 and arc_color is not None:
        _add_action_arc(system, scene, joint_idx=0, u_value=u_value, color=arc_color)

    return renderer.render().copy()


def make_action_signals(runs, dt):
    """Reconstruct u(t) signals on a shared frame grid.

    The saved `commanded_action` arrays are sparse for short steer durations,
    but we want plotting to extend across the entire trajectory length.
    """
    signals = {}
    n_max = max(len(r["data"]["joint_pos"]) for r in runs.values())
    t = np.arange(n_max) * dt
    for name, run in runs.items():
        u = np.zeros(n_max)
        if "commanded_action" in run["data"]:
            u_run = run["data"]["commanded_action"].reshape(-1)
            n = min(len(u_run), n_max)
            u[:n] = u_run[:n]
        signals[name] = u
    return t, signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "sim_results"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(__file__), "..", "..", "docs", "homotopy_demo.mp4"
        ),
    )
    parser.add_argument("--fps", type=int, default=30, help="Output video frame rate.")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (1 = real-time).",
    )
    parser.add_argument("--azimuth", type=float, default=175.0)
    parser.add_argument("--elevation", type=float, default=-22.0)
    parser.add_argument("--distance", type=float, default=1.25)
    parser.add_argument(
        "--lookat",
        type=float,
        nargs=3,
        default=[0.20, 0.08, 0.40],
        help="Camera lookat point (x y z).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Output video width in pixels (16:9 default).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Output video height in pixels (16:9 default).",
    )
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--bitrate", type=int, default=6000)
    args = parser.parse_args()

    runs = {}
    for name in ["auto", "left", "right"]:
        path = os.path.join(args.data_dir, f"homotopy_{name}.npz")
        d, c = load_run_data(path)
        runs[name] = {"data": d, "config": c}

    cfg = runs["auto"]["config"]
    dt = float(cfg["dt"])
    obs_pos = np.array(cfg["obstacle_pos"])
    obs_rad = float(cfg["obstacle_radius"])
    goal_pos = np.array(cfg["goal_pos"])

    n_max = max(len(r["data"]["joint_pos"]) for r in runs.values())
    sim_duration = n_max * dt
    stride = max(1, int(round((1.0 / args.fps) * args.speed / dt)))
    frame_indices = list(range(0, n_max, stride))
    n_frames = len(frame_indices)
    print(
        f"[anim] sim duration: {sim_duration:.2f}s, "
        f"stride: {stride} (dt={dt}, fps={args.fps}, speed={args.speed}x), "
        f"frames: {n_frames}"
    )

    fig_w = args.width / args.dpi
    fig_h = args.height / args.dpi

    # Explicit per-axes positions (rather than gridspec) so the top-panel
    # left edges and the bottom-plot axes boxes are guaranteed to share
    # the same figure x.  The y-axis labels for the bottom plots live in
    # the figure margin to the LEFT of `panel_left`.
    # Center the VISIBLE content (panels + bottom-plot y-axis labels) in
    # the figure.  The bottom plots' y-tick labels and y-axis label live
    # in the figure margin to the left of `panel_left`; shifting the
    # plot box right by that label width keeps the whole content block
    # symmetrically inside the 16:9 frame.
    label_margin = 0.025
    panel_w_frac = 0.92
    panel_left = (1.0 + label_margin - panel_w_frac) / 2
    panel_right = (1.0 + label_margin + panel_w_frac) / 2
    panel_top = 0.96
    bot_bottom = 0.08  # room for x-axis tick labels and "Time t [s]"
    q_height = 0.14
    gap_inner = 0.02  # gap between u(t) and q_1(t)
    u_height = 0.14
    gap_outer = 0.04  # gap between top panels and u(t) plot
    top_bottom = bot_bottom + q_height + gap_inner + u_height + gap_outer
    wspace = 0.015

    # Top panels: split the [panel_left, panel_right] range into 3 equal
    # cells with `wspace` of inter-cell gap.
    total_w = panel_right - panel_left
    wsp_abs = wspace * total_w / 3  # matplotlib convention: fraction of axes w
    panel_w = (total_w - 2 * wsp_abs) / 3

    panel_render_w = int(round(panel_w * args.width))
    panel_render_h = int(round((panel_top - top_bottom) * args.height))

    system, renderer, camera, scene_option = make_renderer(
        obs_pos,
        obs_rad,
        panel_render_w,
        panel_render_h,
        args.azimuth,
        args.elevation,
        args.distance,
        args.lookat,
    )

    t_signal, u_signals = make_action_signals(runs, dt)

    # Joint 1 angle signals (units: radians).  Pad short runs by holding
    # the final value so all signals share the n_max frame grid.
    q1_signals = {}
    for name, run in runs.items():
        q1 = run["data"]["joint_pos"][:, 0].copy()
        if len(q1) < n_max:
            q1 = np.concatenate([q1, np.full(n_max - len(q1), q1[-1])])
        q1_signals[name] = q1

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=args.dpi)
    fig.patch.set_facecolor("black")

    # Arc colors are chosen for contrast with the obstacle (red) and the
    # white-tinted robot: cyan for +u, orange for -u.
    arc_colors = {
        "auto": None,
        "left": np.array([0.20, 0.85, 1.00, 0.95]),
        "right": np.array([1.00, 0.55, 0.10, 0.95]),
    }

    panel_axes = []
    panel_imgs = []
    for i, name in enumerate(["auto", "left", "right"]):
        panel_x = panel_left + i * (panel_w + wsp_abs)
        ax = fig.add_axes([panel_x, top_bottom, panel_w, panel_top - top_bottom])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
        for spine in ax.spines.values():
            spine.set_edgecolor(ARM_COLORS[name])
            spine.set_linewidth(2.0)
        ax.set_title(PANEL_TITLES[name], fontsize=16, color=ARM_COLORS[name], pad=6)

        joint_pos_0 = runs[name]["data"]["joint_pos"][0]
        u0 = u_signals[name][0]
        img0 = render_frame(
            system,
            renderer,
            camera,
            scene_option,
            joint_pos_0,
            obs_pos,
            obs_rad,
            goal_pos,
            u_value=u0,
            arc_color=arc_colors[name],
        )
        im = ax.imshow(img0, aspect="auto")
        panel_axes.append(ax)
        panel_imgs.append((name, im))

    def _style_time_axis(ax, ylabel, ymin, ymax):
        ax.set_facecolor("black")
        ax.set_ylabel(ylabel, fontsize=14, color="white")
        # Anchor both y-labels at the same axes-relative x so they line up
        # vertically with each other across the stacked plots, and keep
        # them close to the tick labels.
        ax.yaxis.set_label_coords(-0.022, 0.5)
        ax.set_xlim(0, sim_duration)
        ax.set_ylim(ymin, ymax)
        ax.axhline(0, color="0.4", lw=0.8, zorder=0)
        ax.grid(True, alpha=0.25, color="0.4")
        ax.tick_params(colors="white", labelsize=11)
        for spine in ax.spines.values():
            spine.set_edgecolor("0.6")

    # Stacked plots sharing the time axis: u(t) on top, q_1(t) underneath.
    u_bottom_y = bot_bottom + q_height + gap_inner
    ax_u = fig.add_axes([panel_left, u_bottom_y, panel_right - panel_left, u_height])
    u_min = min(s.min() for s in u_signals.values())
    u_max = max(s.max() for s in u_signals.values())
    u_pad = 0.20 * max(abs(u_min), abs(u_max), 1.0)
    _style_time_axis(ax_u, r"Action  $u$", u_min - u_pad, u_max + u_pad)
    # Yticks at the actual plateau values so they line up with the data.
    # Use ASCII '-' explicitly because matplotlib's default unicode minus
    # (U+2212) is missing or near-invisible in the Times serif fallbacks.
    u_peak = max(abs(u_min), abs(u_max))
    ax_u.set_yticks([-u_peak, u_peak])
    ax_u.set_yticklabels([f"-{u_peak:g}", f"{u_peak:g}"])
    ax_u.tick_params(labelbottom=False)  # x labels live on q_1 plot below

    ax_q = fig.add_axes(
        [panel_left, bot_bottom, panel_right - panel_left, q_height],
        sharex=ax_u,
    )
    q_min = min(s.min() for s in q1_signals.values())
    q_max = max(s.max() for s in q1_signals.values())
    q_pad = 0.10 * max(abs(q_min), abs(q_max), 1e-3)
    _style_time_axis(ax_q, r"Joint 1 [rad]", q_min - q_pad, q_max + q_pad)
    ax_q.set_xlabel(r"Time  $t$  [s]", fontsize=14, color="white", labelpad=2)

    # Panel titles identify each curve by color; no in-axes legend so the
    # curves are never occluded.
    for name in ["auto", "left", "right"]:
        ax_u.plot(t_signal, u_signals[name], color=ARM_COLORS[name], lw=2.8, zorder=2)
        t_q = np.arange(len(q1_signals[name])) * dt
        ax_q.plot(t_q, q1_signals[name], color=ARM_COLORS[name], lw=2.8, zorder=2)

    cursor_u = ax_u.axvline(0, color="white", lw=1.4, alpha=0.9, zorder=3)
    cursor_q = ax_q.axvline(0, color="white", lw=1.4, alpha=0.9, zorder=3)
    # Monospace family keeps every glyph the same width, so the auto-sized
    # bbox is byte-for-byte identical from frame to frame (the box stays
    # glued in place; only the digits inside change).
    time_text = ax_u.text(
        0.995,
        0.94,
        "",
        transform=ax_u.transAxes,
        fontsize=13,
        va="top",
        ha="right",
        color="white",
        family="monospace",
        bbox=dict(facecolor="0.08", edgecolor="0.5", alpha=0.85, pad=3),
    )

    def update(frame_i):
        step = frame_indices[frame_i]
        for name, im in panel_imgs:
            jp = runs[name]["data"]["joint_pos"]
            j = min(step, len(jp) - 1)
            u_t = u_signals[name][min(step, len(u_signals[name]) - 1)]
            img = render_frame(
                system,
                renderer,
                camera,
                scene_option,
                jp[j],
                obs_pos,
                obs_rad,
                goal_pos,
                u_value=u_t,
                arc_color=arc_colors[name],
            )
            im.set_data(img)
        t = step * dt
        cursor_u.set_xdata([t, t])
        cursor_q.set_xdata([t, t])
        time_text.set_text(f"t = {t:5.2f} s")
        if frame_i % 20 == 0:
            print(f"  frame {frame_i}/{n_frames}  t={t:.2f}s")
        return [im for _, im in panel_imgs] + [cursor_u, cursor_q, time_text]

    print(f"[anim] rendering {n_frames} frames...")
    anim = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        blit=False,
        interval=1000.0 / args.fps,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    writer = animation.FFMpegWriter(
        fps=args.fps,
        bitrate=args.bitrate,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p"],
    )
    anim.save(args.output, writer=writer, dpi=args.dpi)
    print(f"[anim] saved {args.output}")

    renderer.close()
    system.close()


if __name__ == "__main__":
    main()
