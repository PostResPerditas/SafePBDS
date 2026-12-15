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

from .robot_env import (
    ArmHandEnv,
    POINT_NAMES,
    DT,
    PLAN_DT
)

from .approach_tasks import (
    make_candidate_state,
    get_world_targets,
    build_approach_pbds
)


torch.set_default_dtype(torch.float64)

T_END = 8.0


def check_kinematics(env):

    q, _ = env.state()

    J = env.point_jacobians(q)

    assert J.shape == (5, 3, 23)

    rng = np.random.default_rng(42)

    v = rng.normal(size=23) * 0.1

    eps = 1e-6

    dp_num = (
        env.point_positions(q + eps*v)
        - env.point_positions(q - eps*v)
    ) / (2*eps)

    dp_analytic = J @ v

    np.testing.assert_allclose(
        dp_analytic,
        dp_num,
        atol=1e-6,
        rtol=0
    )

    print("Kinematics check passed.")

    for name, Ji in zip(POINT_NAMES, J):

        print(
            name,
            "Arm Jacobian norm:",
            np.linalg.norm(Ji[:, :7]),
            "Hand Jacobian norm:",
            np.linalg.norm(Ji[:, 7:])
        )

    print(
        "Stacked Jacobian rank:",
        np.linalg.matrix_rank(
            J.reshape(-1, 23),
            tol=1e-6
        )
    )

class PositionCommand:

    def __init__(self, env):

        self.env = env

        self.q_ref, self.v_ref = env.state()

        self.velocity_limit = np.r_[
            np.full(7, 0.5),
            np.full(16, 1.0)
        ]

        self.lead_limit = np.r_[
            np.full(7, 0.04),
            np.full(16, 0.10)
        ]

    def update(self, a):

        q, _ = self.env.state()

        v_new = np.clip(
            self.v_ref + PLAN_DT*a,
            -self.velocity_limit,
            self.velocity_limit
        )

        candidate = (
            self.q_ref
            + 0.5*PLAN_DT*(self.v_ref + v_new)
        )

        lower = np.maximum(
            self.env.q_min + 0.02,
            q - self.lead_limit
        )

        upper = np.minimum(
            self.env.q_max - 0.02,
            q + self.lead_limit
        )

        if np.any(lower > upper):
            raise RuntimeError(
                "Invalid position command bounds"
            )

        q_new = np.clip(
            candidate,
            lower,
            upper
        )

        clipped = np.abs(
            q_new - candidate
        ) > 1e-10

        v_new[clipped] = 0.0

        self.q_ref = q_new
        self.v_ref = v_new

        return self.q_ref.copy()

def run(env, candidate, physics=False, viewer=None):

    targets = get_world_targets(candidate)

    env.set_targets(targets)

    pbds = build_approach_pbds(
        env, candidate
    )

    position_command = PositionCommand(env)

    records = {
        "t": [],
        "q": [],
        "v": [],
        "a": [],
        "points": [],
        "errors": [],
        "joint_margin": [],
        "contact_count": [],
        "penetration_count": []
    }

    limits = np.r_[
        np.full(7, 8.0),
        np.full(16, 15.0)
    ]

    stop_reason = "time_limit"

    n_steps = int(T_END / PLAN_DT)

    for step in range(n_steps + 1):

        q, v = env.state()

        q_t = torch.tensor(
            q, dtype=torch.float64
        ).reshape(-1, 1)

        v_t = torch.tensor(
            v, dtype=torch.float64
        ).reshape(-1, 1)

        pbds.clear_cache()

        a = pbds.compute_ddot_sigma_via_qp(
            q_t,
            v_t,
            suppress_qp_failure=False,
            ddot_sigma_max=limits,
            ddot_sigma_min=-limits,
            use_direct_qp=True
        )

        if a is None:
            raise RuntimeError("PBDS QP failed")

        a = a.detach().cpu().numpy().reshape(-1)

        if a.shape != (23,):
            raise RuntimeError(
                "Invalid acceleration dimension"
            )

        if not np.all(np.isfinite(a)):
            raise RuntimeError(
                "Invalid acceleration value"
            )

        points = env.point_positions(q)

        errors = np.linalg.norm(
            points - targets,
            axis=1
        )

        margin = np.minimum(
            q - env.q_min,
            env.q_max - q
        )

        contacts = env.contact_records(
            read_force=physics
        )

        records["t"].append(
            env.data.time
        )

        records["q"].append(q)
        records["v"].append(v)
        records["a"].append(a)

        records["points"].append(points)
        records["errors"].append(errors)

        records["joint_margin"].append(
            margin.min()
        )

        records["contact_count"].append(
            len(contacts)
        )

        records["penetration_count"].append(
            sum(c["distance"] < -1e-4
                for c in contacts)
        )

        if step % 50 == 0:

            print(
                f"t={env.data.time:.2f}, "
                f"max_error={errors.max()*1000:.2f} mm, "
                f"arm_speed={np.linalg.norm(v[:7]):.3f}, "
                f"hand_speed={np.linalg.norm(v[7:]):.3f}"
            )

        if np.any(margin < 0.0):

            stop_reason = "joint_limit_violation"

            break

        if (
            errors.max() < 0.002
            and np.linalg.norm(v) < 0.03
        ):

            stop_reason = "goal_reached"

            break

        if step == n_steps:
            break

        if physics:

            q_ref = position_command.update(a)

            for _ in range(
                int(round(PLAN_DT / DT))
            ):

                env.step_position(q_ref)

        else:

            env.step_kinematic(a, PLAN_DT)

        if viewer is not None:

            if not viewer.is_running():

                stop_reason = "viewer_closed"

                break

            viewer.sync()

            time.sleep(PLAN_DT)

    data = {
        key: np.asarray(value)
        for key, value in records.items()
    }

    data["targets"] = targets

    data["points_O"] = candidate["points_O"]

    data["p_O"] = candidate["p_O"]

    data["R_O"] = candidate["R_O"]

    data["stop_reason"] = np.array(stop_reason)

    return data

def plot_results(data, mode):

    set_plot_style()

    t = data["t"]

    experiment = f"arm_hand/approach/{mode}"

    labels = [
        "Palm", "Index", "Middle",
        "Ring", "Thumb"
    ]

    # Figure 1: Geometric task errors.
    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN, 2.2),
        constrained_layout=True
    )

    for i, label in enumerate(labels):

        ax.plot(
            t,
            data["errors"][:, i] * 1000,
            label=label
        )

    ax.axhline(
        2.0,
        linestyle=":",
        color="gray"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position error (mm)")

    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save_figure(
        fig, experiment, "point_errors"
    )

    plt.close(fig)

    # Figure 2: Arm-hand joint motion.
    fig, axes = plt.subplots(
        2, 1,
        figsize=(SINGLE_COLUMN, 3.0),
        sharex=True,
        constrained_layout=True
    )

    dq = np.rad2deg(
        data["q"] - data["q"][0]
    )

    for j in range(7):

        axes[0].plot(
            t, dq[:, j],
            label=f"A{j+1}"
        )

    axes[0].set_ylabel("Arm motion (deg)")
    axes[0].legend(ncol=4)

    finger_labels = [
        "Index", "Middle", "Ring", "Thumb"
    ]

    for i, label in enumerate(finger_labels):

        section = dq[:, 7+4*i:7+4*(i+1)]

        axes[1].plot(
            t,
            np.linalg.norm(section, axis=1),
            label=label
        )

    axes[1].set_ylabel("Finger motion norm (deg)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(ncol=2)

    for ax in axes:
        ax.grid(alpha=0.2)

    save_figure(
        fig, experiment, "joint_motion"
    )

    plt.close(fig)

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true"
    )

    parser.add_argument(
        "--physics",
        action="store_true"
    )

    args = parser.parse_args()

    mode = (
        "physics"
        if args.physics
        else "kinematic"
    )

    env = ArmHandEnv()

    print(
        "Model dimensions:",
        env.model.nq,
        env.model.nv,
        env.model.nu
    )

    check_kinematics(env)

    candidate = make_candidate_state(env)

    if args.viewer:

        viewer = mujoco.viewer.launch_passive(
            env.model, env.data
        )

        try:
            viewer.cam.lookat[:] = [
                0.4, 0.0, 0.5
            ]

            viewer.cam.distance = 1.7

            viewer.cam.azimuth = 135

            viewer.cam.elevation = -20

            viewer.opt.geomgroup[3] = 0

            data = run(
                env,
                candidate,
                physics=args.physics,
                viewer=viewer
            )
        finally:
            viewer.close()
            # The passive viewer releases its OpenGL context on a separate thread.
            while viewer.m is not None:
                time.sleep(0.01)

    else:

        data = run(
            env,
            candidate,
            physics=args.physics
        )

    out = (
        RESULT_DIR
        / "arm_hand"
        / "approach"
        / mode
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        out / "approach.npz",
        **data
    )

    print("\n===== Final results =====")

    print(
        "Stop reason:",
        data["stop_reason"].item()
    )

    print(
        "Final point errors (mm):",
        data["errors"][-1] * 1000
    )

    print(
        "Minimum joint margin (deg):",
        np.rad2deg(
            np.min(data["joint_margin"])
        )
    )

    dq = data["q"][-1] - data["q"][0]

    print(
        "Arm displacement norm (rad):",
        np.linalg.norm(dq[:7])
    )

    print(
        "Hand displacement norm (rad):",
        np.linalg.norm(dq[7:])
    )

    print(
        "Maximum penetration count:",
        np.max(data["penetration_count"])
    )

    plot_results(data, mode)


if __name__ == "__main__":

    main()
