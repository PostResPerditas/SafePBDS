import numpy as np
import matplotlib.pyplot as plt

from main import simulate

from pbds import make_autonomous_pbds

from multi_pbds import (
    make_multi_pbds_acceleration,
    build_autonomous_tasks,
    solve_multi_task_pbds
)

from diagnostics import compare_trajectories


GOAL = np.array([0.0, 1.0, 0.0])


def run_multi_experiments(chart="north"):

    configs = {
        "Damping only": (0.0, 1.0),
        "Weak attractor": (0.2, 1.0),
        "Multi-task PBDS": (1.0, 1.0)
    }

    results = {}

    for name, (wa, wd) in configs.items():

        accel_func = make_multi_pbds_acceleration(
            chart, GOAL,
            kp=2.0, kd=4.0,
            w_attr=wa,
            w_damp=wd
        )

        data = simulate(
            chart, accel_func,
            dt=0.01,
            t_end=10.0
        )

        data["w_attr"] = wa
        data["w_damp"] = wd
        data["kp"] = 2.0
        data["kd"] = 4.0

        results[name] = data

    # Previous single-task formulation
    accel_func = make_autonomous_pbds(
        chart, GOAL,
        kp=2.0, kd=4.0
    )

    results["Single-task PBDS"] = simulate(
        chart, accel_func,
        dt=0.01,
        t_end=10.0
    )

    return results

def plot_multi_results(results):

    fig = plt.figure(figsize=(12, 9))

    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    theta = np.linspace(0, 2*np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    sx = np.outer(np.cos(theta), np.sin(phi))
    sy = np.outer(np.sin(theta), np.sin(phi))
    sz = np.outer(np.ones_like(theta), np.cos(phi))

    ax1.plot_surface(
        sx, sy, sz,
        alpha=0.1, color="gray"
    )

    for name, data in results.items():

        x = data["x"]
        dx = data["dx"]
        t = data["t"]

        e = x - GOAL

        d = np.linalg.norm(e, axis=1)

        dot_d = np.full_like(d, np.nan)

        valid = d > 1e-12

        dot_d[valid] = (
            np.sum(e[valid] * dx[valid], axis=1)
            / d[valid]
        )

        ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name
        )

        ax2.plot(t, d, label=name)

        ax3.plot(
            t, data["speed"],
            label=name
        )

        ax4.plot(t, dot_d, label=name)

    ax1.scatter(
        *GOAL, color="black",
        marker="*", s=100
    )

    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)

    ax1.set_title("Embedding trajectory")
    ax2.set_title("Distance to goal")
    ax3.set_title("Embedding speed")
    ax4.set_title("Distance velocity")

    for ax in [ax2, ax3, ax4]:
        ax.set_xlabel("Time (s)")
        ax.grid(True)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.legend(fontsize=8)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario0c_multi_pbds.pdf",
        bbox_inches="tight"
    )

    plt.show()

def check_multi_energy(data):

    x = data["x"]
    dx = data["dx"]
    t = data["t"]

    e = x - GOAL

    d = np.linalg.norm(e, axis=1)

    if np.any(d <= 1e-12):
        raise ValueError("Distance singularity")

    dot_d = np.sum(e * dx, axis=1) / d

    speed2 = np.sum(dx**2, axis=1)

    # Constant task weights
    wa = data["w_attr"]
    wd = data["w_damp"]

    kp = data["kp"]
    kd = data["kd"]

    K_damp = 0.5 * wd * speed2

    K_attr = 0.5 * wa * dot_d**2

    Phi = 0.5 * wa * kp * d**2

    E = K_damp + K_attr + Phi

    dE_dt_expected = -wd * kd * speed2

    # Integrate theoretical energy dissipation
    work = np.zeros_like(t)

    work[1:] = np.cumsum(
        0.5 * (
            dE_dt_expected[1:]
            + dE_dt_expected[:-1]
        ) * np.diff(t)
    )

    E_expected = E[0] + work

    error = np.max(
        np.abs(E - E_expected)
    )

    print("Initial energy:", E[0])
    print("Final energy:", E[-1])
    print("Energy balance error:", error)

    plt.figure()

    plt.plot(t, E, label="Actual energy")

    plt.plot(
        t, E_expected,
        "--", label="Predicted energy"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Total energy")
    plt.legend()
    plt.grid()
    plt.show()

    return error

if __name__ == "__main__":

    results = run_multi_experiments()

    for name, data in results.items():

        d_final = np.linalg.norm(
            data["x"][-1] - GOAL
        )

        print(f"\n===== {name} =====")
        print("Final distance:", d_final)
        print("Final speed:", data["speed"][-1])

    check_multi_energy(
        results["Multi-task PBDS"]
    )
    
    plot_multi_results(results)
