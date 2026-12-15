import argparse
import time

import numpy as np
import torch
import mujoco.viewer
import matplotlib.pyplot as plt

from research.plot_utils import (
    set_plot_style,
    save_figure,
    RESULT_DIR,
    SINGLE_COLUMN
)

from .physical_env import (
    PhysicalDrawerEnv,
    DT,
    GOAL,
    AXIS,
    TRAVEL
)

from .run_physical_drawer import (
    make_reference_path,
    interpolate_path
)

from .pbds_physical import (
    PhysicalDrawerController,
    AccelerationPositionAdapter
)


torch.set_default_dtype(torch.float64)

PLANNER_DT = 0.02

PLAN_EVERY = int(round(PLANNER_DT / DT))

APPROACH_TIME = 2.0

GRASP_TIME = 3.5

PULL_TIME = 15.0

CONTACT_LOSS_TIME = 0.15

def run(env, viewer=None):

    q0 = env.arm_q()

    p0, _ = env.tcp_pose()

    p_handle, R_handle = env.handle_pose()

    # Reuse the validated IK approach.
    approach_path = make_reference_path(
        env,
        q0,
        p0,
        p_handle,
        R_handle
    )

    controller = None
    command_adapter = None

    q_ref = q0.copy()

    a_des = np.full(7, np.nan)

    contact_loss_steps = 0

    goal_hold_steps = 0

    stop_reason = "time_limit"

    records = {
        "t": [],
        "phase": [],
        "q": [],
        "q_ref": [],
        "v": [],
        "a_des": [],
        "a_actual": [],
        "drawer_position": [],
        "virtual_progress": [],
        "slip": [],
        "position_error": [],
        "orientation_error": [],
        "contact": [],
        "contact_force": []
    }

    n_steps = int(
        (GRASP_TIME + PULL_TIME) / DT
    )

    for step in range(n_steps):

        t = step * DT

        # ============================
        # Phase 0: Approach
        # ============================
        if t < APPROACH_TIME:

            phase = 0

            q_ref = interpolate_path(
                approach_path,
                t / APPROACH_TIME
            )

            grip = (
                255 - 55 * t / APPROACH_TIME
            )

        # ============================
        # Phase 1: Grasp
        # ============================
        elif t < GRASP_TIME:

            phase = 1

            q_ref = approach_path[-1]

            grip = 200 * max(
                0.0,
                1.0 - (t - APPROACH_TIME) / 0.5
            )

        # ============================
        # Phase 2: Online operation
        # ============================
        else:

            phase = 2
            grip = 0.0

            if controller is None:

                flags, _ = env.contact_state()

                if not np.all(flags):

                    stop_reason = (
                        "grasp_not_established"
                    )

                    break

                controller = (
                    PhysicalDrawerController(
                        env,
                        axis=AXIS,
                        travel=TRAVEL,
                        goal=GOAL
                    )
                )

                command_adapter = (
                    AccelerationPositionAdapter(
                        env,
                        planner_dt=PLANNER_DT
                    )
                )

                q_ref = env.arm_q()

                print(
                    "Starting online SafePBDS"
                )

            # Safety/interaction monitoring.
            flags, _ = env.contact_state()

            if np.all(flags):

                contact_loss_steps = 0

            else:

                contact_loss_steps += 1

            if (
                contact_loss_steps * DT
                > CONTACT_LOSS_TIME
            ):

                stop_reason = "contact_lost"
                break

            state = controller.measure()

            if state["position_error"] > 0.020:

                stop_reason = (
                    "excessive_interaction_error"
                )

                break

            if step % PLAN_EVERY == 0:

                a_des, state = (
                    controller.compute()
                )

                q_ref = (
                    command_adapter.update(a_des)
                )

        # ============================
        # Physical execution
        # ============================
        env.step(q_ref, grip)

        flags, forces = env.contact_state()

        theta_actual = env.drawer_position()

        if controller is not None:

            state = controller.measure()

        else:

            state = {
                "theta_virtual": np.nan,
                "slip": np.nan,
                "position_error": np.nan,
                "orientation_error": np.nan
            }

        v = env.data.qvel[
            env.arm_dadr
        ].copy()

        a_actual = env.data.qacc[
            env.arm_dadr
        ].copy()

        records["t"].append(env.data.time)

        records["phase"].append(phase)

        records["q"].append(env.arm_q())

        records["q_ref"].append(q_ref.copy())

        records["v"].append(v)

        records["a_des"].append(a_des.copy())

        records["a_actual"].append(a_actual)

        records["drawer_position"].append(
            theta_actual
        )

        records["virtual_progress"].append(
            state["theta_virtual"]
        )

        records["slip"].append(
            state["slip"]
        )

        records["position_error"].append(
            state["position_error"]
        )

        records["orientation_error"].append(
            state["orientation_error"]
        )

        records["contact"].append(flags)

        records["contact_force"].append(forces)

        # ============================
        # Goal evaluation
        # ============================
        if phase == 2:

            reached = (
                abs(theta_actual - GOAL) < 0.002
                and np.linalg.norm(v) < 0.05
                and np.all(flags)
                and state["position_error"] < 0.005
                and state["orientation_error"]
                    < np.deg2rad(5.0)
            )

            if reached:
                goal_hold_steps += 1
            else:
                goal_hold_steps = 0

            if goal_hold_steps * DT >= 0.3:

                stop_reason = "goal_reached"

                break

        if viewer is not None:

            if not viewer.is_running():

                stop_reason = "viewer_closed"

                break

            viewer.sync()

            time.sleep(DT)

        if step % 500 == 0:

            print(
                f"t={t:.2f}, "
                f"phase={phase}, "
                f"object={theta_actual*1000:.2f} mm, "
                f"contact={flags}"
            )

    data = {
        key: np.asarray(value)
        for key, value in records.items()
    }

    data["stop_reason"] = np.array(stop_reason)

    return data

def plot_results(data):

    set_plot_style()

    t = data["t"]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(SINGLE_COLUMN, 4.2),
        sharex=True,
        constrained_layout=True
    )

    # 1. Actual and virtual operation progress.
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
        linestyle=":"
    )

    axes[0].set_ylabel("Progress (mm)")
    axes[0].legend()

    # 2. Relative interaction position error.
    axes[1].plot(
        t,
        data["position_error"] * 1000
    )

    axes[1].set_ylabel("Relative error (mm)")

    # 3. Relative orientation error.
    axes[2].plot(
        t,
        np.rad2deg(data["orientation_error"])
    )

    axes[2].set_ylabel("Orientation (deg)")

    # 4. Contact force.
    axes[3].plot(
        t,
        data["contact_force"][:, 0],
        label="Left"
    )

    axes[3].plot(
        t,
        data["contact_force"][:, 1],
        "--",
        label="Right"
    )

    axes[3].set_ylabel("Contact force (N)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend()

    for ax in axes:

        for boundary in [
            APPROACH_TIME,
            GRASP_TIME
        ]:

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
        name="physical_drawer_pbds"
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

    if args.viewer:

        with mujoco.viewer.launch_passive(
            env.model,
            env.data
        ) as viewer:

            viewer.cam.lookat[:] = [
                0.4, 0.0, 0.4
            ]

            viewer.cam.distance = 1.5

            viewer.cam.azimuth = 135

            viewer.cam.elevation = -25

            viewer.opt.geomgroup[3] = 0

            data = run(env, viewer)

    else:

        data = run(env)

    if len(data["t"]) == 0:
        raise RuntimeError("No simulation data")

    output_dir = (
        RESULT_DIR / "drawer" / "physical"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_dir / "physical_drawer_pbds.npz",
        **data
    )

    print("\n===== Final result =====")

    print("Stop reason:", data["stop_reason"].item())

    print(
        "Actual drawer progress:",
        data["drawer_position"][-1] * 1000,
        "mm"
    )

    mask = data["phase"] == 2

    if np.any(mask):

        print(
            "Maximum relative position error:",
            np.max(
                data["position_error"][mask]
            ) * 1000,
            "mm"
        )

        print(
            "Maximum orientation error:",
            np.rad2deg(
                np.max(
                    data["orientation_error"][mask]
                )
            ),
            "deg"
        )

        print(
            "Bilateral contact ratio:",
            np.mean(
                np.all(
                    data["contact"][mask],
                    axis=1
                )
            )
        )

    plot_results(data)


if __name__ == "__main__":

    main()
