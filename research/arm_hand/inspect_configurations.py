"""Run offline sampling, save candidate data and optionally inspect MuJoCo."""
import argparse
from pathlib import Path
import time
import numpy as np
from .drawer_scene import ArmHandDrawerEnv
from .drawer_approach_geometry import DEFAULT_MARGIN, DrawerCollisionGeometry
from .interaction_model import build_interaction_targets, DEFAULT_GAP, FINGER_NAMES
from .configuration_generator import robot_joint_bounds, generate_configurations

RESEARCH_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT = "arm_hand/drawer/configurations"


def show_candidate(env, q, theta, idx, render=False, show=False):
    import mujoco
    env.reset(q)
    env.set_drawer_for_inspection(theta)

    # Frame both the robot and the cabinet from the drawer's opening side.
    cam = mujoco.MjvCamera()
    base = env.data.body("robot-link0").xpos
    cabinet = env.data.body("drawercase_link").xpos
    cam.lookat[:] = (base + cabinet) / 2
    cam.lookat[2] = env.handle_geometry()["center"][2] - 0.04
    cam.distance = 1.25
    cam.azimuth = -75
    cam.elevation = -23

    if render:
        import matplotlib.pyplot as plt
        from research.plot_utils import set_plot_style, save_figure
        set_plot_style()
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        try:
            renderer.update_scene(env.data, camera=cam)
            rgb = renderer.render().copy()
        finally:
            renderer.close()
        fig, ax = plt.subplots(figsize=(86/25.4, 64/25.4))
        ax.imshow(rgb)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        save_figure(fig, EXPERIMENT, f"candidate_{idx:02d}")
        plt.close(fig)
    if show:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        try:
            with viewer.lock():
                viewer.cam.lookat[:] = cam.lookat
                viewer.cam.distance = cam.distance
                viewer.cam.azimuth = cam.azimuth
                viewer.cam.elevation = cam.elevation
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.03)
        finally:
            viewer.close()
            while viewer.m is not None:
                time.sleep(0.01)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fingers", nargs="+", choices=FINGER_NAMES, default=["ff","mf","rf"])
    p.add_argument("--theta", type=float, default=0.0)
    p.add_argument("--gap", type=float, default=DEFAULT_GAP,
                   help="Extra radial offset beyond the collision capsule radius (m).")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                   help="Minimum robot-environment clearance used by the approach planner (m).")
    p.add_argument("--n-candidates", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--render", action="store_true")
    p.add_argument("--show", type=int, default=None, help="Open viewer for this candidate (zero-based).")
    args = p.parse_args()

    # Only constructor adapter: preserve any custom V2.3A scene parameters here.
    env = ArmHandDrawerEnv(available_fingers=tuple(args.fingers))
    env.set_drawer_for_inspection(args.theta)
    theta, _ = env.drawer_state()
    if abs(theta - args.theta) > 1e-6:
        raise ValueError("Drawer inspection state does not match requested theta.")
    q_start, _ = env.state()
    q_start = np.asarray(q_start, dtype=float).reshape(23).copy()
    task = build_interaction_targets(env, args.fingers, gap=args.gap)
    lo, hi = robot_joint_bounds(env)
    geometry = DrawerCollisionGeometry(env, margin=args.margin)

    print("theta [m]:", theta, "fingers:", task.fingers)
    print("fingertip proxy radii [mm]:", 1000 * task.proxy_radii)
    print("target offsets from handle surface [mm]:", 1000 * np.linalg.norm(
        task.center_targets - task.surface_points, axis=1
    ))
    print("pre-contact target positions [m]:\n", task.center_targets)
    batch = generate_configurations(
        env, task, q_start, lo, hi, n_candidates=args.n_candidates,
        n_trials=args.n_trials, seed=args.seed, geometry=geometry
    )
    print("generation stats:", batch.stats)
    if len(batch.q) == 0:
        raise RuntimeError("No candidate passed geometric, collision, and clearance screening.")
    out_dir = RESEARCH_DIR / "results" / EXPERIMENT
    out_dir.mkdir(parents=True, exist_ok=True)
    finger_suffix = "_".join(task.fingers)
    path = out_dir / f"candidates_{finger_suffix}_{round(theta*1000)}mm.npz"
    np.savez_compressed(
        path, q_start=q_start, q_candidates=batch.q,
        point_targets=batch.point_targets, max_tip_error=batch.max_tip_error,
        arm_distance=batch.arm_distance, hand_distance=batch.hand_distance,
        active_idx=batch.active_idx, surface_points=task.surface_points,
        center_targets=task.center_targets, outward_normals=task.outward_normals,
        fingers=np.asarray(task.fingers), theta=theta, gap=task.gap,
        seed=args.seed,
    )
    print("saved:", path)
    for i, q in enumerate(batch.q):
        clearance, _ = geometry.clearance(q)
        print(f"{i}: tip={1000*batch.max_tip_error[i]:.2f} mm, "
              f"clearance={1000*clearance:.3f} mm, "
              f"arm RMS={batch.arm_distance[i]:.3f}, hand RMS={batch.hand_distance[i]:.3f}")
        if args.render or args.show == i:
            show_candidate(env, q, theta, i, render=args.render, show=args.show == i)
    if args.show is not None and not 0 <= args.show < len(batch.q):
        raise IndexError("Requested candidate was not generated.")
    if len(batch.q) < args.n_candidates:
        print("WARNING: partial candidate set; inspect rejection statistics.")


if __name__ == "__main__":
    main()
