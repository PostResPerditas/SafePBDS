import numpy as np
import matplotlib.pyplot as plt

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    curvature_acceleration
)

from dynamics import proper_acceleration
from pbds import solve_trivial_pbds

def evaluate_pbds_dynamics(data, chart):

    times = data["t"]

    n = len(times)

    # Diagnostic quantities
    acceleration_error = np.zeros(n)
    optimality_error = np.zeros(n)
    residual_norm = np.zeros(n)
    loss_value = np.zeros(n)

    tangent_acceleration = np.zeros(n)
    embedding_acceleration_error = np.zeros(n)

    for i in range(n):

        t = times[i]

        y = data["y"][i]
        v = data["v"][i]

        # 1. Evaluate both methods at the same state.
        a_pbds = solve_trivial_pbds(
            y, v, chart
        )

        a_proper = proper_acceleration(
            t, y, v
        )

        acceleration_error[i] = np.linalg.norm(
            a_pbds - a_proper
        )

        # 2. Compute task-map derivatives.
        J = jacobian_chart_to_sphere(
            y, chart
        )

        b = curvature_acceleration(
            y, v, chart
        )

        # 3. Compute least-squares residual.
        residual = J @ a_pbds + b

        residual_norm[i] = np.linalg.norm(
            residual
        )

        loss_value[i] = (
            0.5 * residual @ residual
        )

        # 4. Verify first-order optimality.
        gradient = J.T @ residual

        optimality_error[i] = np.linalg.norm(
            gradient
        )

        # 5. Recover embedding-space states.
        x = chart_to_sphere(y, chart)
        dx = J @ v

        ddx = residual

        # 6. Project acceleration onto tangent space.
        P = np.eye(3) - np.outer(x, x)

        tangent_acceleration[i] = (
            np.linalg.norm(P @ ddx)
        )

        # 7. Check the geodesic acceleration equation.
        ddx_expected = -(dx @ dx) * x

        embedding_acceleration_error[i] = (
            np.linalg.norm(ddx - ddx_expected)
        )

    return {
        "t": times,
        "acceleration_error": acceleration_error,
        "optimality_error": optimality_error,
        "residual_norm": residual_norm,
        "loss_value": loss_value,
        "tangent_acceleration": tangent_acceleration,
        "embedding_acceleration_error":
            embedding_acceleration_error
    }

def compare_trajectories(data1, data2):

    if not np.array_equal(data1["t"], data2["t"]):
        raise ValueError("Time grids must match")

    position_error = np.linalg.norm(
        data1["x"] - data2["x"],
        axis=1
    )

    velocity_error = np.linalg.norm(
        data1["dx"] - data2["dx"],
        axis=1
    )

    speed_error = np.abs(
        data1["speed"] - data2["speed"]
    )

    return {
        "t": data1["t"],
        "position_error": position_error,
        "velocity_error": velocity_error,
        "speed_error": speed_error
    }

def compare_scenario0(results):

    comparisons = {}

    # 1. PBDS vs Proper, same chart.
    for chart in ["North", "South"]:

        name = f"PBDS vs Proper ({chart})"

        comparisons[name] = compare_trajectories(
            results[f"PBDS {chart}"],
            results[f"Proper {chart}"]
        )

    # 2. North vs South, same method.
    for method in ["Flat", "Proper", "PBDS"]:

        name = f"{method} North vs South"

        comparisons[name] = compare_trajectories(
            results[f"{method} North"],
            results[f"{method} South"]
        )

    return comparisons

def plot_diagnostics(diagnostics, comparisons):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 8)
    )

    axes = axes.flatten()

    eps = 1e-17

    # Panels (a)-(d)
    for chart, data in diagnostics.items():

        t = data["t"]

        axes[0].semilogy(
            t,
            np.maximum(
                data["acceleration_error"], eps
            ),
            label=chart
        )

        axes[1].semilogy(
            t,
            np.maximum(
                data["optimality_error"], eps
            ),
            label=chart
        )

        axes[2].semilogy(
            t,
            np.maximum(
                data["tangent_acceleration"], eps
            ),
            label=chart
        )

        axes[3].plot(
            t,
            data["residual_norm"],
            label=chart
        )

    # Panel (e): PBDS vs Proper
    for name, data in comparisons.items():

        if name.startswith("PBDS vs Proper"):

            axes[4].semilogy(
                data["t"],
                np.maximum(
                    data["position_error"], eps
                ),
                label=name
            )

    # Panel (f): Chart invariance
    for name, data in comparisons.items():

        if name.endswith("North vs South"):

            axes[5].semilogy(
                data["t"],
                np.maximum(
                    data["position_error"], eps
                ),
                label=name
            )

    titles = [
        "Same-state acceleration error",
        "Optimality residual",
        "Tangential acceleration",
        "Task acceleration residual",
        "PBDS vs Proper trajectory error",
        "Chart invariance error"
    ]

    for ax, title in zip(axes, titles):

        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[3].set_ylim(0.0, 0.4)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario0_diagnostics.pdf",
        bbox_inches="tight"
    )

    plt.show()
