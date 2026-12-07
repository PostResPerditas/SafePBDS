import numpy as np
import matplotlib.pyplot as plt

from main import simulate
from pbds import (
    make_autonomous_pbds,
    solve_trivial_pbds,
    make_autonomous_pbds
)

from task_dynamics import (
    euclidean_task_acceleration,
    behavior_metric,
    task_acceleration
)

from diagnostics import compare_trajectories

GOAL = np.array([0.0, 1.0, 0.0])

def run_autonomous_experiments(chart="north"):

    configs = {
        "Free motion": (0.0, 0.0),
        "Damping only": (0.0, 2.0),
        "Potential only": (2.0, 0.0),
        "Potential + Damping": (2.0, 2.0)
    }

    results = {}

    for name, (kp, kd) in configs.items():

        acceleration_func = make_autonomous_pbds(
            chart, GOAL, kp, kd
        )

        data = simulate(
            chart,
            acceleration_func,
            dt=0.01,
            t_end=10.0
        )

        data["kp"] = kp
        data["kd"] = kd

        results[name] = data

    return results

def add_evaluation_quantities(data, goal):

    x = data["x"]
    dx = data["dx"]

    kp = data["kp"]

    error = x - goal

    chord_error = np.linalg.norm(
        error, axis=1
    )

    cos_angle = np.clip(
        x @ goal,
        -1.0,
        1.0
    )

    geodesic_error = np.arccos(cos_angle)

    # kinetic = 0.5 * np.sum(
    #     dx**2, axis=1
    # )

    kinetic = np.zeros(len(x))

    for i in range(len(x)):

        G = behavior_metric(
            x[i],
            data.get("metric_mode", "euclidean")
        )

        kinetic[i] = (
            0.5 * dx[i] @ G @ dx[i]
        )
        
    potential = 0.5 * kp * np.sum(
        error**2, axis=1
    )

    total_energy = kinetic + potential

    data["chord_error"] = chord_error
    data["geodesic_error"] = geodesic_error

    data["kinetic"] = kinetic
    data["potential"] = potential
    data["total_energy"] = total_energy

    return data

def plot_autonomous_results(results):

    fig = plt.figure(figsize=(12, 9))

    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    # Unit sphere.
    theta = np.linspace(0, 2 * np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    sx = np.outer(np.cos(theta), np.sin(phi))
    sy = np.outer(np.sin(theta), np.sin(phi))
    sz = np.outer(np.ones_like(theta), np.cos(phi))

    ax1.plot_surface(
        sx, sy, sz,
        color="gray", alpha=0.1
    )

    for name, data in results.items():

        x = data["x"]
        t = data["t"]

        ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name
        )

        ax2.plot(
            t, data["geodesic_error"],
            label=name
        )

        ax3.plot(
            t, data["speed"],
            label=name
        )

        ax4.plot(
            t, data["total_energy"],
            label=name
        )

    ax1.scatter(
        *GOAL,
        color="black",
        marker="*",
        s=100,
        label="Goal"
    )

    ax1.set_title("Embedding trajectory")
    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)

    ax2.set_title("Geodesic error (rad)")
    ax3.set_title("Embedding speed")
    ax4.set_title("Total energy")

    for ax in [ax2, ax3, ax4]:

        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.legend(fontsize=8)

    plt.tight_layout()

    plt.savefig(
        "scenario0b_autonomous.pdf",
        bbox_inches="tight"
    )

    plt.show()

def check_energy_balance(data):

    t = data["t"]

    E = data["total_energy"]

    kd = data["kd"]

    speed = data["speed"]

    # Numerical time derivative.
    dE_dt = np.gradient(
        E, t, edge_order=2
    )

    # Theoretical energy derivative.
    # dE_dt_expected = -kd * speed**2
    dE_dt_expected = -2.0 * kd * data["kinetic"]

    error = dE_dt - dE_dt_expected

    print(
        "Maximum energy balance error:",
        np.max(np.abs(error))
    )

    return dE_dt, dE_dt_expected

if __name__ == "__main__":

    # results = run_autonomous_experiments()

    # for name, data in results.items():

    #     add_evaluation_quantities(data, GOAL)

    #     print(f"\n===== {name} =====")
    #     print("Final error:", data["chord_error"][-1])
    #     print("Final speed:", data["speed"][-1])
    #     print("Initial energy:", data["total_energy"][0])
    #     print("Final energy:", data["total_energy"][-1])

    # plot_autonomous_results(results)

    results = {}

    for mode in [
        "euclidean",
        "anisotropic",
        "conformal"
    ]:

        acceleration_func = make_autonomous_pbds(
            "north",
            GOAL,
            kp=2.0,
            kd=2.0,
            metric_mode=mode,
            weight_mode="metric"
        )

        data = simulate(
            "north",
            acceleration_func
        )

        data["kp"] = 2.0
        data["kd"] = 2.0
        data["metric_mode"] = mode

        results[mode] = data

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    acc_func = make_autonomous_pbds(
        "north",
        GOAL,
        kp=0.0,
        kd=0.0
    )

    a_new = acc_func(0.0, y, v)

    a_old = solve_trivial_pbds(
        y, v, "north"
    )

    assert np.allclose(
        a_new, a_old,
        atol=1e-10, rtol=0
    )

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    for weight in ["identity", "metric"]:

        acc_func = make_autonomous_pbds(
            "north",
            GOAL,
            kp=2.0,
            kd=2.0,
            metric_mode="anisotropic",
            weight_mode=weight
        )

        a = acc_func(0.0, y, v)

        print(weight, a)
    
    for mode in [
        "euclidean",
        "anisotropic",
        "conformal"
    ]:

        north = simulate(
            "north",
            make_autonomous_pbds(
                "north", GOAL,
                metric_mode=mode,
                weight_mode="metric"
            )
        )

        south = simulate(
            "south",
            make_autonomous_pbds(
                "south", GOAL,
                metric_mode=mode,
                weight_mode="metric"
            )
        )

        comparison = compare_trajectories(
            north, south
        )

        error = np.max(
            comparison["position_error"]
        )

        print(mode, error)
    