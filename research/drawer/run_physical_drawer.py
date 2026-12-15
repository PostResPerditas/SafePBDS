import argparse
import time

import numpy as np
import mujoco.viewer

import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from research.plot_utils import (
    set_plot_style,
    save_figure,
    RESULT_DIR,
    SINGLE_COLUMN
)

from .physical_env import (
    PhysicalDrawerEnv,
    DT, GOAL, AXIS
)


def solve_ik(env, q_seed, p_target, R_target):

    def residual(q):

        p, R = env.forward_kinematics(q)

        e_pos = p - p_target

        e_rot = Rotation.from_matrix(
            R_target.T @ R
        ).as_rotvec()

        return np.concatenate([
            e_pos / 0.20,
            e_rot
        ])

    result = least_squares(
        residual,
        q_seed,
        bounds=(env.q_min, env.q_max),
        tr_solver="lsmr",  # Seven joints for six pose residuals.
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=100
    )

    p, R = env.forward_kinematics(result.x)

    pos_error = np.linalg.norm(p - p_target)

    rot_error = np.linalg.norm(
        Rotation.from_matrix(
            R_target.T @ R
        ).as_rotvec()
    )

    if pos_error > 1e-4 or rot_error > 1e-3:

        raise RuntimeError(
            f"IK failed after {result.nfev} evaluations: "
            f"position={pos_error:.6g} m, rotation={rot_error:.6g} rad. "
            f"{result.message}"
        )

    return result.x

def make_reference_path(
    env, q_start, p_start, p_end,
    R_target, n=15
):

    qs = []

    q = q_start.copy()

    for s in np.linspace(0.0, 1.0, n):

        p = (
            (1.0 - s) * p_start
            + s * p_end
        )

        q = solve_ik(
            env, q, p, R_target
        )

        qs.append(q)

    return np.asarray(qs)


def interpolate_path(path, progress):

    s = np.clip(progress, 0.0, 1.0)

    # Smooth start and stop.
    s = s*s*(3.0 - 2.0*s)

    u = s * (len(path) - 1)

    i = min(int(u), len(path)-2)

    alpha = u - i

    return (
        (1-alpha) * path[i]
        + alpha * path[i+1]
    )

def run(env, viewer=None):

    q0 = env.arm_q()

    p0, _ = env.tcp_pose()

    p_handle, R_handle = env.handle_pose()

    approach_path = make_reference_path(
        env,
        q0,
        p0,
        p_handle,
        R_handle
    )

    pull_path = make_reference_path(
        env,
        approach_path[-1],
        p_handle,
        p_handle + GOAL * AXIS,
        R_handle
    )

    records = {
        "t": [],
        "phase": [],
        "q": [],
        "drawer_position": [],
        "virtual_progress": [],
        "relative_position_error": [],
        "contact": [],
        "contact_force": []
    }

    n_steps = int(9.5 / DT)

    grasp_checked = False

    for step in range(n_steps):

        t = step * DT

        if t < 2.0:

            phase = 0

            q_ref = interpolate_path(
                approach_path, t / 2.0
            )

            # Gripper pre-shaping during approach.
            grip = 255 - 55 * t / 2.0

        elif t < 3.5:

            phase = 1

            q_ref = approach_path[-1]

            # Close progressively.
            grip = 200 * max(
                0.0,
                1.0 - (t-2.0)/0.5
            )

        else:

            if not grasp_checked:

                flags, _ = env.contact_state()

                if not np.all(flags):

                    print(
                        "Bilateral grasp not established."
                    )

                    break

                grasp_checked = True

            phase = 2 if t < 8.5 else 3

            q_ref = interpolate_path(
                pull_path,
                (t-3.5)/5.0
            )

            grip = 0.0

        env.step(q_ref, grip)

        p_tcp, _ = env.tcp_pose()

        p_actual_handle, _ = env.handle_pose()

        theta_actual = env.drawer_position()

        theta_virtual = (
            AXIS @ (p_tcp - p_handle)
        )

        flags, forces = env.contact_state()

        records["t"].append(env.data.time)
        records["phase"].append(phase)
        records["q"].append(env.arm_q())

        records["drawer_position"].append(
            theta_actual
        )

        records["virtual_progress"].append(
            theta_virtual
        )

        records["relative_position_error"].append(
            np.linalg.norm(
                p_tcp - p_actual_handle
            )
        )

        records["contact"].append(flags)
        records["contact_force"].append(forces)

        if viewer is not None:

            if not viewer.is_running():
                break

            viewer.sync()
            time.sleep(DT)

        if step % 500 == 0:

            print(
                f"t={t:.2f}, "
                f"phase={phase}, "
                f"drawer={theta_actual*1000:.2f} mm, "
                f"contact={flags}"
            )

    return {
        key: np.asarray(value)
        for key, value in records.items()
    }

def plot_results(data):

    set_plot_style()

    t = data["t"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(SINGLE_COLUMN, 3.6),
        sharex=True,
        constrained_layout=True
    )

    axes[0].plot(
        t,
        data["drawer_position"] * 1000,
        label="Actual"
    )

    axes[0].plot(
        t,
        data["virtual_progress"] * 1000,
        "--",
        label="TCP projection"
    )

    axes[0].axhline(
        GOAL * 1000,
        color="gray",
        linestyle=":",
        label="Target"
    )

    axes[0].set_ylabel("Progress (mm)")
    axes[0].legend()

    axes[1].plot(
        t,
        data["relative_position_error"] * 1000
    )

    axes[1].set_ylabel("Relative error (mm)")

    axes[2].plot(
        t,
        data["contact_force"][:, 0],
        label="Left"
    )

    axes[2].plot(
        t,
        data["contact_force"][:, 1],
        "--",
        label="Right"
    )

    axes[2].set_ylabel("Contact force (N)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()

    for ax in axes:

        for boundary in [2.0, 3.5, 8.5]:

            if boundary <= t[-1]:

                ax.axvline(
                    boundary,
                    color="gray",
                    linestyle=":",
                    linewidth=0.6
                )

        ax.grid(alpha=0.2)

    save_figure(
        fig,
        experiment="drawer/physical",
        name="physical_drawer"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true"
    )

    args = parser.parse_args()

    env = PhysicalDrawerEnv()

    print("Model nq:", env.model.nq)
    print("Model nv:", env.model.nv)
    print("Model nu:", env.model.nu)

    print("Initial TCP:", env.tcp_pose()[0])
    print("Initial handle:", env.handle_pose()[0])

    if args.viewer:

        viewer = mujoco.viewer.launch_passive(
            env.model, env.data
        )

        try:
            viewer.cam.lookat[:] = [
                0.4, 0.0, 0.4
            ]

            viewer.cam.distance = 1.5
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25

            # Hide collision mesh visualization.
            viewer.opt.geomgroup[3] = 0

            data = run(env, viewer)
        finally:
            viewer.close()
            # Passive viewer cleanup happens on the rendering thread.
            while viewer.m is not None:
                time.sleep(0.01)

    else:

        data = run(env)

    if len(data["t"]) == 0:
        raise RuntimeError("No simulation records")

    output_dir = (
        RESULT_DIR / "drawer" / "physical"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_dir / "physical_drawer.npz",
        **data
    )

    print(
        "Final actual progress:",
        data["drawer_position"][-1] * 1000,
        "mm"
    )

    print(
        "Final virtual progress:",
        data["virtual_progress"][-1] * 1000,
        "mm"
    )

    pull_mask = data["phase"] >= 2

    if np.any(pull_mask):

        bilateral_ratio = np.mean(
            np.all(
                data["contact"][pull_mask],
                axis=1
            )
        )

        print(
            "Bilateral contact ratio:",
            bilateral_ratio
        )

    plot_results(data)


if __name__ == "__main__":

    main()
    
