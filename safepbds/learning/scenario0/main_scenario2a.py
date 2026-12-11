import numpy as np
import matplotlib.pyplot as plt

from main_scenario1 import X0, DX0, GOAL

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere
)

from dynamics import proper_acceleration

from integrator import rk4_step

from multi_pbds import (
    build_autonomous_tasks,
    solve_multi_task_pbds
)

def make_pbds_input(
    chart, dynamics_mode="flat",
    compensate=True
):

    if dynamics_mode not in ["flat", "smcs"]:
        raise ValueError("Unknown dynamics mode")

    def input_func(t, y, v):

        tasks = build_autonomous_tasks(
            y, v, chart, GOAL,
            kp=2.0, kd=4.0,
            w_attr=1.0,
            w_damp=1.0
        )

        a_pbds = solve_multi_task_pbds(tasks)

        if dynamics_mode == "flat":
            return a_pbds

        # Convert coordinate acceleration
        # into SMCS control input.
        if compensate:

            drift = proper_acceleration(
                t, y, v
            )

            return a_pbds - drift

        # Intentionally incorrect interface,
        # for the ablation experiment.
        return a_pbds

    return input_func

def run_policy(
    chart, input_func,
    dynamics_mode="flat",
    x0=X0, dx0=DX0,
    dt=0.01, t_end=10.0,
    goal_threshold=None
):

    y0 = sphere_to_chart(x0, chart)

    v0 = (
        jacobian_sphere_to_chart(x0, chart)
        @ dx0
    )

    z = np.concatenate([y0, v0])

    def F(t, z):

        y = z[:2]
        v = z[2:]

        tau = input_func(t, y, v)

        if dynamics_mode == "smcs":

            drift = proper_acceleration(
                t, y, v
            )

            a = tau + drift

        elif dynamics_mode == "flat":

            a = tau

        else:
            raise ValueError("Unknown dynamics")

        return np.concatenate([v, a])

    records = {
        "t": [],
        "y": [],
        "v": [],
        "x": [],
        "dx": [],
        "a": [],
        "input": []
    }

    n_steps = int(round(t_end / dt))

    for i in range(n_steps + 1):

        t = i * dt

        y = z[:2]
        v = z[2:]

        x = chart_to_sphere(y, chart)

        J = jacobian_chart_to_sphere(
            y, chart
        )

        dx = J @ v

        tau = input_func(t, y, v)

        a = F(t, z)[2:]

        records["t"].append(t)
        records["y"].append(y.copy())
        records["v"].append(v.copy())
        records["x"].append(x)
        records["dx"].append(dx)
        records["a"].append(a)
        records["input"].append(tau)

        # Optional early stopping,
        # consistent with the official PBDS runner.
        if goal_threshold is not None:

            angle = np.arccos(
                np.clip(x @ GOAL, -1.0, 1.0)
            )

            if (
                angle < goal_threshold
                and np.linalg.norm(dx) < goal_threshold
            ):
                break

        if i == n_steps:
            break

        z = rk4_step(F, t, z, dt)

    data = {
        key: np.asarray(value)
        for key, value in records.items()
    }

    data["speed"] = np.linalg.norm(
        data["dx"], axis=1
    )

    return data

def run_scenario2a():

    configs = [
        ("Flat North", "north", "flat"),
        ("Proper North", "north", "smcs"),
        ("Flat South", "south", "flat")
    ]

    results = {}

    for name, chart, mode in configs:

        input_func = make_pbds_input(
            chart, mode
        )

        results[name] = run_policy(
            chart,
            input_func,
            dynamics_mode=mode
        )

    return results

def plot_scenario2a(results):

    fig = plt.figure(figsize=(10, 4))

    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)

    theta = np.linspace(0, 2*np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    ax1.plot_wireframe(
        np.outer(np.cos(theta), np.sin(phi)),
        np.outer(np.sin(theta), np.sin(phi)),
        np.outer(np.ones_like(theta), np.cos(phi)),
        color="gray",
        alpha=0.12
    )

    styles = {
        "Flat North": {
            "linestyle": "-"
        },
        "Proper North": {
            "linestyle": "None",
            "marker": "o",
            "markevery": 90
        },
        "Flat South": {
            "linestyle": "None",
            "marker": "s",
            "markevery": (30, 90)
        }
    }

    for name, data in results.items():

        x = data["x"]

        ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name,
            **styles[name]
        )

    ax1.scatter(*X0, color="black")
    ax1.scatter(*GOAL, color="green", marker="*")

    ax1.set_box_aspect([1, 1, 1])
    ax1.legend(fontsize=8)
    ax1.set_title("Scenario 2A")

    flat = results["Flat North"]
    proper = results["Proper North"]

    error = np.linalg.norm(
        flat["a"] - proper["a"],
        axis=1
    )

    ax2.plot(flat["t"], error)

    ax2.set_title("Coordinate acceleration difference")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario2a_comparison.pdf",
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":

    results = run_scenario2a()

    flat_n = results["Flat North"]
    proper_n = results["Proper North"]
    flat_s = results["Flat South"]

    e_metric = np.max(
        np.linalg.norm(
            flat_n["x"] - proper_n["x"],
            axis=1
        )
    )

    e_chart = np.max(
        np.linalg.norm(
            flat_n["x"] - flat_s["x"],
            axis=1
        )
    )

    e_acc = np.max(
        np.linalg.norm(
            flat_n["a"] - proper_n["a"],
            axis=1
        )
    )

    print("Metric independence error:", e_metric)
    print("Chart invariance error:", e_chart)
    print("Coordinate acceleration error:", e_acc)

    assert e_metric < 1e-10
    assert e_chart < 1e-6
    assert e_acc < 1e-10

    plot_scenario2a(results)
    