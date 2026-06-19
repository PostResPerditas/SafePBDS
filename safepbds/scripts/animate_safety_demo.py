"""Demo-video animation of the 7-DOF obstacle-CBF safety experiment.

Renders the two 6-DOF pose-tracking runs (full system vs.\ ablation without
the obstacle CBF) side-by-side as a 3D MuJoCo animation, with the per-frame
minimum signed obstacle clearance $h_\\mathrm{obs}(t)$ plotted underneath
and a time cursor that sweeps the trajectory.

Companion to fig_7dof_safety_3d.pdf in the TRO25 paper.  The static figure
overlays the end-effector trajectories; this script animates the joint
configurations so the deflection (full system) vs.\ penetration (ablation)
behavior is visible body-by-body.

Usage:
    MUJOCO_GL=glfw python safepbds/scripts/animate_safety_demo.py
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

# Manuscript (evaluation_sim.tex, sec on 6-DOF pose tracking):
#   "the full system (purple) deflecting around the obstacle, while the
#    ablation (red, dashed) passes through it"
# Penetration is highlighted in orange in the manuscript figure.
PANEL_TITLES = {
    "full": r"With obstacle CBF",
    "no_obs": r"Without obstacle CBF",
}

PANEL_COLORS = {
    "full": np.array([0.55, 0.20, 0.75]),  # purple
    "no_obs": np.array([0.85, 0.30, 0.30]),  # red
}

VIOLATION_COLOR = np.array([1.00, 0.55, 0.10])  # orange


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
    z = np.asarray(direction, dtype=np.float64)
    z = z / (np.linalg.norm(z) + 1e-12)
    x = np.cross([1, 0, 0], z) if abs(z[0]) < 0.9 else np.cross([0, 1, 0], z)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _quat_wxyz_to_mat(q):
    """wxyz quaternion -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _add_frame_axes(scene, pos, rot_mat, axis_len=0.07, axis_width=0.005, alpha=0.95):
    """Add three colored arrow geoms representing a coordinate frame."""
    import mujoco as mj

    colors = [
        np.array([1.0, 0.25, 0.25, alpha]),  # +X red
        np.array([0.25, 1.0, 0.25, alpha]),  # +Y green
        np.array([0.30, 0.45, 1.00, alpha]),  # +Z blue
    ]
    idx = scene.ngeom
    for axis_idx in range(3):
        if idx >= scene.maxgeom:
            break
        axis_dir = rot_mat[:, axis_idx]
        axis_mat = _make_axis_mat(axis_dir)
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_ARROW,
            np.array([axis_width, axis_width, axis_len]),
            pos,
            axis_mat.flatten(),
            colors[axis_idx],
        )
        idx += 1
    scene.ngeom = idx


def _add_trajectory_trace(scene, ee_positions, color, every=15, radius=0.004):
    """Add small sphere geoms tracing the EE trajectory up to the current step."""
    import mujoco as mj

    idx = scene.ngeom
    for k in range(0, len(ee_positions), every):
        if idx >= scene.maxgeom:
            break
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0]),
            ee_positions[k],
            np.eye(3).flatten(),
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
    goal_quat_wxyz,
    ee_trace=None,
    trace_color=None,
    obstacle_color=None,
    ee_quat_wxyz=None,
):
    import mujoco as mj

    system.data.qpos[: system.nq] = joint_pos
    mj.mj_forward(system.model, system.data)
    renderer.update_scene(system.data, camera, scene_option)
    scene = renderer._scene
    idx = scene.ngeom

    if idx < scene.maxgeom:
        rgba = (
            obstacle_color
            if obstacle_color is not None
            else np.array([1.0, 0.3, 0.3, 0.55])
        )
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([obs_rad, 0, 0]),
            obs_pos,
            np.eye(3).flatten(),
            rgba,
        )
        idx += 1

    if idx < scene.maxgeom:
        mj.mjv_initGeom(
            scene.geoms[idx],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([0.018, 0, 0]),
            goal_pos,
            np.eye(3).flatten(),
            np.array([0.85, 0.75, 0.10, 0.95]),  # gold (goal marker)
        )
        idx += 1
    scene.ngeom = idx

    # Goal orientation frame (always at goal_pos)
    goal_R = _quat_wxyz_to_mat(goal_quat_wxyz)
    _add_frame_axes(
        scene, goal_pos, goal_R, axis_len=0.09, axis_width=0.006, alpha=0.95
    )

    # Current EE frame (smaller, slightly transparent)
    if ee_quat_wxyz is not None:
        ee_pos = system.data.site_xpos[system.ee_site_id].copy()
        ee_R = _quat_wxyz_to_mat(ee_quat_wxyz)
        _add_frame_axes(scene, ee_pos, ee_R, axis_len=0.06, axis_width=0.004, alpha=0.8)

    # EE trajectory trace
    if ee_trace is not None and len(ee_trace) > 0 and trace_color is not None:
        _add_trajectory_trace(scene, ee_trace, trace_color)

    return renderer.render().copy()


def compute_min_h_obs(data):
    """Return per-step min over collision geoms of h_obs."""
    h = data["obstacle_h"]
    if h.ndim != 2 or h.shape[1] == 0:
        return np.zeros(len(data["joint_pos"]))
    return h.min(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "sim_results"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(__file__), "..", "..", "docs", "safety_demo.mp4"
        ),
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0)
    # Camera matched to the homotopy demo (azimuth=175, elevation=-22) so the
    # robot appears upright with the obstacle prominently in frame; lookat
    # nudged toward the safety obstacle/goal cluster.
    parser.add_argument("--azimuth", type=float, default=175.0)
    parser.add_argument("--elevation", type=float, default=-22.0)
    parser.add_argument("--distance", type=float, default=0.90)
    parser.add_argument("--lookat", type=float, nargs=3, default=[0.30, 0.12, 0.50])
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--bitrate", type=int, default=6000)
    args = parser.parse_args()

    runs = {}
    for name in ["full", "no_obs"]:
        path = os.path.join(args.data_dir, f"pose_{name}.npz")
        d, c = load_run_data(path)
        runs[name] = {"data": d, "config": c}

    cfg = runs["full"]["config"]
    dt = float(cfg["dt"])
    obs_pos = np.array(cfg["obstacle_pos"])
    obs_rad = float(cfg["obstacle_radius"])
    goal_pos = np.array(cfg["goal_pos"])
    goal_quat = np.array(cfg["goal_quat"])

    # Precompute per-step min-h_obs and trace colors
    h_signals = {name: compute_min_h_obs(r["data"]) for name, r in runs.items()}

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

    # Center the VISIBLE content (panels + bottom-plot y-axis labels) in
    # the figure.  The h_obs plot's y-tick and y-axis labels live in the
    # figure margin to the left of `panel_left`; shifting the plot box
    # right by that label width keeps the whole content block symmetric.
    # `label_margin` matches the wider clearance set via
    # ax_h.yaxis.set_label_coords below (h_obs tick labels are 4-5 chars).
    label_margin = 0.040
    panel_w_frac = 0.92
    panel_left = (1.0 + label_margin - panel_w_frac) / 2
    panel_right = (1.0 + label_margin + panel_w_frac) / 2
    panel_top = 0.96
    h_bottom = 0.10  # room for x-axis tick labels and "Time t [s]"
    h_height = 0.22  # height of the h_obs(t) plot
    gap_outer = 0.04  # gap between top panels and h_obs plot
    top_bottom = h_bottom + h_height + gap_outer
    wspace = 0.02

    total_w = panel_right - panel_left
    wsp_abs = wspace * total_w / 2  # gap between the 2 top panels
    panel_w = (total_w - wsp_abs) / 2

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

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=args.dpi)
    fig.patch.set_facecolor("black")

    panel_axes = []
    panel_imgs = []
    for i, name in enumerate(["full", "no_obs"]):
        panel_x = panel_left + i * (panel_w + wsp_abs)
        ax = fig.add_axes([panel_x, top_bottom, panel_w, panel_top - top_bottom])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
        for spine in ax.spines.values():
            spine.set_edgecolor(PANEL_COLORS[name])
            spine.set_linewidth(2.0)
        ax.set_title(PANEL_TITLES[name], fontsize=18, color=PANEL_COLORS[name], pad=6)

        jp0 = runs[name]["data"]["joint_pos"][0]
        eq0 = runs[name]["data"]["ee_quat"][0]
        img0 = render_frame(
            system,
            renderer,
            camera,
            scene_option,
            jp0,
            obs_pos,
            obs_rad,
            goal_pos,
            goal_quat,
            ee_trace=None,
            trace_color=None,
            obstacle_color=None,
            ee_quat_wxyz=eq0,
        )
        im = ax.imshow(img0, aspect="auto")
        panel_axes.append(ax)
        panel_imgs.append((name, im))

    # Bottom: min h_obs(t) for both runs, with violation zone shaded
    ax_h = fig.add_axes([panel_left, h_bottom, panel_right - panel_left, h_height])
    ax_h.set_facecolor("black")
    ax_h.set_xlabel(r"Time  $t$  [s]", fontsize=14, color="white", labelpad=2)
    # Spell out the symbol so the video reads stand-alone without the
    # paper for context.  The math italic `h` matches the manuscript's
    # $h_\mathrm{obs}$ notation.
    ax_h.set_ylabel(r"Obstacle CBF  $h$", fontsize=14, color="white")
    # Tick labels are 4-5 chars wide (e.g. "-0.10"), so the axis label
    # needs more clearance than the homotopy demo's "15".
    ax_h.yaxis.set_label_coords(-0.04, 0.5)
    ax_h.set_xlim(0, sim_duration)

    all_h = np.concatenate([h_signals[n] for n in ["full", "no_obs"]])
    h_min, h_max = float(all_h.min()), float(all_h.max())
    pad = 0.15 * max(abs(h_min), abs(h_max), 1e-3)
    y_lo, y_hi = h_min - pad, h_max + pad
    ax_h.set_ylim(y_lo, y_hi)
    # Shade the violation zone (h < 0) faintly
    ax_h.axhspan(y_lo, 0.0, color=VIOLATION_COLOR, alpha=0.18, zorder=0)
    ax_h.axhline(0, color="white", lw=0.9, ls=":", alpha=0.7, zorder=1)
    ax_h.grid(True, alpha=0.25, color="0.4")
    ax_h.tick_params(colors="white", labelsize=11)
    for spine in ax_h.spines.values():
        spine.set_edgecolor("0.6")

    # Progressive lines: draw only the portion of h(t) up to the current step
    # so the trace builds up as the robots move.
    #
    # Line-style convention is tied to the sign of h(t) (not to the run):
    #   h >= 0  -> solid    (no constraint violation)
    #   h <  0  -> dashed   (constraint violated)
    # Each run keeps a single color; the style switches at the zero crossing
    # rather than being overlaid with a second color.  The safe run never
    # dips below zero so it stays solid throughout.
    (line_full,) = ax_h.plot(
        [], [], color=PANEL_COLORS["full"], lw=2.6, ls="-", zorder=2
    )
    (line_no_obs_safe,) = ax_h.plot(
        [], [], color=PANEL_COLORS["no_obs"], lw=2.6, ls="-", zorder=2
    )
    (line_no_obs_unsafe,) = ax_h.plot(
        [], [], color=PANEL_COLORS["no_obs"], lw=2.6, ls="--", zorder=2
    )

    cursor = ax_h.axvline(0, color="white", lw=1.4, alpha=0.9, zorder=4)
    # Monospace family keeps every glyph the same width, so the auto-sized
    # bbox is byte-for-byte identical from frame to frame.
    time_text = ax_h.text(
        0.995,
        0.96,
        "",
        transform=ax_h.transAxes,
        fontsize=13,
        va="top",
        ha="right",
        color="white",
        family="monospace",
        bbox=dict(facecolor="0.08", edgecolor="0.5", alpha=0.85, pad=3),
    )

    # Trace colors: purple solid for full system, light red for ablation; on
    # violation steps the no_obs trace step is colored orange instead.
    trace_colors = {
        "full": np.array([0.55, 0.20, 0.75, 0.95]),
        "no_obs": np.array([0.85, 0.30, 0.30, 0.85]),
    }

    def update(frame_i):
        step = frame_indices[frame_i]
        for name, im in panel_imgs:
            jp = runs[name]["data"]["joint_pos"]
            ep = runs[name]["data"]["ee_pos"]
            eq = runs[name]["data"]["ee_quat"]
            j = min(step, len(jp) - 1)
            trace = ep[: j + 1]
            # Per-step trace color: highlight violation portion in orange
            base_color = trace_colors[name]
            in_violation = name == "no_obs" and h_signals[name][j] < 0
            obstacle_rgba = None
            if in_violation:
                obstacle_rgba = np.array(
                    [
                        VIOLATION_COLOR[0],
                        VIOLATION_COLOR[1],
                        VIOLATION_COLOR[2],
                        0.7,
                    ]
                )
            img = render_frame(
                system,
                renderer,
                camera,
                scene_option,
                jp[j],
                obs_pos,
                obs_rad,
                goal_pos,
                goal_quat,
                ee_trace=trace,
                trace_color=base_color,
                obstacle_color=obstacle_rgba,
                ee_quat_wxyz=eq[j],
            )
            im.set_data(img)

        # Progressive h(t) lines
        n_full = min(step + 1, len(h_signals["full"]))
        t_full = np.arange(n_full) * dt
        line_full.set_data(t_full, h_signals["full"][:n_full])

        # Split the ablation's h(t) into safe (h>=0, solid) and unsafe
        # (h<0, dashed) portions.  Mask transition samples into BOTH
        # segments so the line stays visually continuous across zero.
        n_no = min(step + 1, len(h_signals["no_obs"]))
        t_no = np.arange(n_no) * dt
        h_no = h_signals["no_obs"][:n_no]
        safe_mask = h_no >= 0
        unsafe_mask = ~safe_mask
        if len(safe_mask) > 1:
            transitions = np.where(np.diff(safe_mask.astype(int)) != 0)[0]
            for ti in transitions:
                safe_mask[ti] = True
                safe_mask[ti + 1] = True
                unsafe_mask[ti] = True
                unsafe_mask[ti + 1] = True
        line_no_obs_safe.set_data(t_no, np.where(safe_mask, h_no, np.nan))
        line_no_obs_unsafe.set_data(t_no, np.where(unsafe_mask, h_no, np.nan))

        t = step * dt
        cursor.set_xdata([t, t])
        time_text.set_text(f"t = {t:5.2f} s")
        if frame_i % 20 == 0:
            print(f"  frame {frame_i}/{n_frames}  t={t:.2f}s")
        return [im for _, im in panel_imgs] + [
            line_full,
            line_no_obs_safe,
            line_no_obs_unsafe,
            cursor,
            time_text,
        ]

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
