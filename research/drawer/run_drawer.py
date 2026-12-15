import argparse
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation

from safepbds.systems.mujoco_panda_pose import (
    MuJoCoPandaPose
)

from research.plot_utils import (
    set_plot_style,
    save_figure,
    RESULT_DIR,
    SINGLE_COLUMN
)

from .object_model import DrawerTaskModel
from .task_builder import build_drawer_pbds


DT = 0.002
T_END = 15.0

TRAVEL = 0.10
THETA_GOAL = 0.08


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true"
    )

    parser.add_argument(
        "--obstacle",
        action="store_true"
    )

    args = parser.parse_args()

    obstacle_pos = None
    obstacle_radius = None
    experiment_name = "virtual_drawer"

    if args.obstacle:
        obstacle_path = RESULT_DIR / "drawer" / "fiber_analysis.npz"
        if not obstacle_path.is_file():
            parser.error(
                f"Missing {obstacle_path}. Run python -m research.drawer.fiber_analysis first."
            )

        with np.load(obstacle_path) as obstacle_data:
            if not bool(obstacle_data["obstacle_found"]):
                parser.error(
                    f"{obstacle_path} contains no suitable obstacle. "
                    "Regenerate it with python -m research.drawer.fiber_analysis."
                )

            obstacle_pos = obstacle_data["obstacle_pos"]
            obstacle_radius = float(obstacle_data["obstacle_radius"])

        experiment_name = "virtual_drawer_safe"

    system = MuJoCoPandaPose(
        dt=DT,
        render_mode=(
            "human" if args.viewer else None
        ),
        dtype=torch.float64
    )

    system.reset(keyframe="home")

    try:

        # 1. Initialize virtual drawer.
        p0 = system.get_ee_position().numpy()

        quat = (
            system.get_ee_orientation_quat()
            .numpy()
        )

        R0 = Rotation.from_quat(
            quat[[1, 2, 3, 0]]
        ).as_matrix()

        T0 = np.eye(4)
        T0[:3, :3] = R0
        T0[:3, 3] = p0

        axis_W = np.array([-1.0, 0.0, 0.0])

        drawer = DrawerTaskModel(
            T_WO0=T0,
            axis_O=R0.T @ axis_W,
            travel=TRAVEL
        )

        # 2. Create object-centric PBDS.
        pbds, tasks, safety_tasks = (
            build_drawer_pbds(
                system,
                drawer,
                THETA_GOAL,
                obstacle_pos=obstacle_pos,
                obstacle_radius=obstacle_radius
            )
        )

        for task in safety_tasks:
            print("Safety task:", task.name)

        for task in tasks:
            print(task.name)

        # 3. Simulation records.
        records = {
            "t": [],
            "q": [],
            "ee_pos": [],
            "progress": [],
            "transverse_error": [],
            "orientation_error": []
        }
        if args.obstacle:
            records["clearance"] = []

        acc_limit = 50.0 * np.ones(system.nq)

        # 4. Execute motion.
        for step in range(int(T_END / DT) + 1):

            q, v = system.get_state()

            p = system.get_ee_position().numpy()

            quat_now = (
                system.get_ee_orientation_quat()
                .numpy()
            )

            theta = drawer.progress(p)

            error = np.linalg.norm(
                drawer.transverse_error(p)
            )

            cos_half = np.clip(
                abs(quat_now @ quat),
                0.0, 1.0
            )

            angle = 2.0 * np.arccos(cos_half)

            records["t"].append(step * DT)
            records["q"].append(q.numpy().copy())
            records["ee_pos"].append(p.copy())
            records["progress"].append(theta)
            records["transverse_error"].append(error)
            records["orientation_error"].append(angle)
            if args.obstacle:

                distance, _ = (
                    system.compute_min_geom_distance(
                        q.numpy()
                    )
                )

                records["clearance"].append(distance)

            # Simple convergence criterion.
            if (
                abs(theta - THETA_GOAL) < 0.001
                and error < 0.001
                and angle < np.deg2rad(1.0)
                and torch.linalg.norm(v).item() < 0.02
            ):
                break

            if step == int(T_END / DT):
                break

            # Official SafePBDS QP.
            a = pbds.compute_ddot_sigma_via_qp(
                q, v,
                suppress_qp_failure=False,
                ddot_sigma_max=acc_limit,
                ddot_sigma_min=-acc_limit,
                use_direct_qp=True
            )

            if a is None:
                raise RuntimeError("QP failed")

            if not torch.isfinite(a).all():
                raise RuntimeError("Invalid acceleration")

            # MuJoCo inverse dynamics execution.
            system.step(
                a.detach().cpu().numpy(),
                use_inverse_dynamics=True
            )

            pbds.clear_cache()

            if step % 500 == 0:

                print(
                    f"t={step * DT:.2f}, "
                    f"progress={theta:.4f}, "
                    f"transverse={error:.6f}"
                )

    finally:

        viewer = system.viewer
        system.close()
        # The passive viewer releases its OpenGL context on a separate thread.
        while viewer is not None and viewer.m is not None:
            time.sleep(0.01)

    # 5. Save simulation data.
    data = {
        key: np.asarray(value)
        for key, value in records.items()
    }

    result_dir = RESULT_DIR / "drawer"
    result_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        result_dir / f"{experiment_name}.npz",
        **data
    )

    print("Final progress:", data["progress"][-1])
    print("Max transverse error:",
          np.max(data["transverse_error"]))
    print("Final orientation error:",
          np.rad2deg(data["orientation_error"][-1]))

    plot_results(
        data,
        name=experiment_name
    )


def plot_results(data, name="virtual_drawer"):

    set_plot_style()

    t = data["t"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(SINGLE_COLUMN, 3.4),
        sharex=True,
        constrained_layout=True
    )

    axes[0].plot(
        t, data["progress"] * 1000
    )

    axes[0].axhline(
        THETA_GOAL * 1000,
        linestyle="--",
        color="gray",
        label="Target"
    )

    axes[0].set_ylabel("Progress (mm)")
    axes[0].legend()

    axes[1].plot(
        t, data["transverse_error"] * 1000
    )

    axes[1].set_ylabel("Lateral error (mm)")

    axes[2].plot(
        t, np.rad2deg(data["orientation_error"])
    )

    axes[2].set_ylabel("Orientation error (deg)")
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(alpha=0.2)

    save_figure(
        fig,
        experiment="drawer",
        name=name
    )

    if "clearance" in data:

        nominal = np.load(
            RESULT_DIR / "drawer"
            / "fiber_analysis.npz"
        )

        fig_obs, ax = plt.subplots(
            figsize=(SINGLE_COLUMN, 2.2),
            constrained_layout=True
        )

        ax.plot(
            nominal["nominal_t"],
            nominal["nominal_clearance"] * 1000,
            "--",
            label="Nominal"
        )

        ax.plot(
            data["t"],
            data["clearance"] * 1000,
            label="SafePBDS"
        )

        ax.axhline(
            10.0,
            color="gray",
            linestyle=":",
            label="Safety margin"
        )

        ax.axhline(
            0.0,
            color="black",
            linewidth=0.6
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Clearance (mm)")

        ax.legend()
        ax.grid(alpha=0.2)

        save_figure(
            fig_obs,
            experiment="drawer",
            name="obstacle_clearance"
        )

        print(
            "Minimum actual clearance:",
            np.min(data["clearance"])
        )
        
    plt.show()


if __name__ == "__main__":

    main()
    
