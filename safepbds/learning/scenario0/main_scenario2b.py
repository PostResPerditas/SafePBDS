import numpy as np
import matplotlib.pyplot as plt

from main_scenario1 import (
    X0, GOAL,
    plot_spherical_obstacle
)

from main_scenario2a import run_policy

from safe_pbds import (
    compute_safe_pbds_acceleration
)

from ecbf import project_to_safe_halfspace

# Original start.
X_RAW = X0 / np.linalg.norm(X0)

# Obstacle center on the start-goal geodesic.
CENTER = X_RAW + GOAL
CENTER /= np.linalg.norm(CENTER)

RADIUS = 0.5

# Tangent direction toward the goal.
direction = GOAL - (X_RAW @ GOAL) * X_RAW
direction /= np.linalg.norm(direction)

# Perpendicular tangent direction.
perp = np.cross(X_RAW, direction)
perp /= np.linalg.norm(perp)

# Small symmetry-breaking offset.
X_START = X_RAW + 0.08 * perp
X_START /= np.linalg.norm(X_START)

# Start from rest.
DX_START = np.zeros(3)

DT = 0.01
T_END = 30.0

GOAL_THRESHOLD = 0.05

def make_safe_pbds_input(
    chart,
    safety_modes
):

    def input_func(t, y, v):

        a = compute_safe_pbds_acceleration(
            y, v, chart,
            GOAL, CENTER, RADIUS,
            safety_modes=safety_modes
        )

        return a

    return input_func

def simulate_safe_pbds(
    chart,
    safety_modes,
    dt=DT,
    t_end=T_END
):

    input_func = make_safe_pbds_input(
        chart,
        safety_modes
    )

    # Reuse Scenario 2A simulator.
    data = run_policy(
        chart,
        input_func,
        dynamics_mode="flat",
        x0=X_START,
        dx0=DX_START,
        dt=dt,
        t_end=t_end,
        goal_threshold=GOAL_THRESHOLD
    )

    n = len(data["t"])

    h0 = np.zeros(n)

    goal_distance = np.zeros(n)

    correction_norm = np.zeros(n)

    correction_cost = np.zeros(n)

    stationarity_error = np.zeros(n)

    complementarity_error = np.zeros(n)

    # Each safety task has one constraint row.
    margins = np.zeros(
        (n, len(safety_modes))
    )

    multipliers = np.zeros_like(margins)

    lifted_barriers = {
        mode: np.zeros(n)
        for mode in safety_modes
        if mode.startswith("bcbf")
    }

    for i in range(n):

        y = data["y"][i]
        v = data["v"][i]
        x = data["x"][i]

        a, info = compute_safe_pbds_acceleration(
            y, v, chart,
            GOAL, CENTER, RADIUS,
            safety_modes=safety_modes,
            return_info=True
        )

        h0[i] = (
            np.arccos(
                np.clip(x @ CENTER, -1, 1)
            )
            - RADIUS
        )

        goal_distance[i] = np.arccos(
            np.clip(x @ GOAL, -1, 1)
        )

        correction_norm[i] = (
            info["correction_norm"]
        )

        correction_cost[i] = (
            info["correction_cost"]
        )

        stationarity_error[i] = (
            info["stationarity_error"]
        )

        complementarity_error[i] = (
            info["complementarity_error"]
        )

        margins[i] = info["margin"]

        multipliers[i] = info["lambda"]

        for mode in lifted_barriers:

            lifted_barriers[mode][i] = (
                info["safety_data"][mode]["h_B"]
            )

    data.update({
        "h0": h0,
        "goal_distance": goal_distance,
        "correction_norm": correction_norm,
        "correction_cost": correction_cost,
        "stationarity_error":
            stationarity_error,
        "complementarity_error":
            complementarity_error,
        "margins": margins,
        "multipliers": multipliers,
        "lifted_barriers": lifted_barriers,
        "safety_modes": safety_modes
    })

    return data

def run_scenario2b(chart="north"):

    configs = {
        "Nominal PBDS": (),

        "SafePBDS ECBF": (
            "ecbf",
        ),

        "SafePBDS BCBF Round": (
            "bcbf_round",
        ),

        "SafePBDS BCBF Flat": (
            "bcbf_flat",
        )
    }

    results = {}

    for name, modes in configs.items():

        print(f"Running {name}...")

        results[name] = simulate_safe_pbds(
            chart,
            modes
        )

    return results

def plot_scenario2b(results):

    fig = plt.figure(figsize=(14, 9))

    ax1 = fig.add_subplot(231, projection="3d")
    ax2 = fig.add_subplot(232)
    ax3 = fig.add_subplot(233)
    ax4 = fig.add_subplot(234)
    ax5 = fig.add_subplot(235)
    ax6 = fig.add_subplot(236)

    theta = np.linspace(0, 2*np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    ax1.plot_wireframe(
        np.outer(np.cos(theta), np.sin(phi)),
        np.outer(np.sin(theta), np.sin(phi)),
        np.outer(np.ones_like(theta), np.cos(phi)),
        color="gray",
        alpha=0.12
    )

    plot_spherical_obstacle(
        ax1, CENTER, RADIUS
    )

    for name, data in results.items():

        t = data["t"]
        x = data["x"]

        line, = ax1.plot(
            x[:, 0],
            x[:, 1],
            x[:, 2],
            label=name
        )

        color = line.get_color()

        ax2.plot(
            t, data["h0"],
            color=color, label=name
        )

        ax3.plot(
            t, data["goal_distance"],
            color=color, label=name
        )

        ax4.plot(
            t, data["correction_cost"],
            color=color, label=name
        )

        for mode, h_B in (
            data["lifted_barriers"].items()
        ):

            ax5.plot(
                t, h_B,
                color=color, label=name
            )

        for j, mode in enumerate(
            data["safety_modes"]
        ):

            ax6.plot(
                t,
                data["multipliers"][:, j],
                color=color,
                label=name + "/" + mode
            )

    ax1.scatter(
        *X_START,
        color="black", marker="o"
    )

    ax1.scatter(
        *GOAL,
        color="green", marker="*", s=100
    )

    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)

    ax2.axhline(0, color="black", ls="--")

    ax5.axhline(0, color="black", ls="--")

    titles = [
        "Embedding trajectories",
        "Position barrier h0",
        "Goal geodesic distance",
        "PBDS correction cost",
        "Lifted barrier h_B",
        "Safety Lagrange multipliers"
    ]

    for ax, title in zip(
        [ax1, ax2, ax3, ax4, ax5, ax6],
        titles
    ):

        ax.set_title(title)

        ax.legend(fontsize=7)

        if ax is not ax1:

            ax.set_xlabel("Time (s)")

            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario2b_safe_pbds.pdf",
        bbox_inches="tight"
    )

    plt.show()


def compare_projection_at_state(y, v, chart):

    a_safe, info = (
        compute_safe_pbds_acceleration(
            y, v, chart,
            GOAL, CENTER, RADIUS,
            safety_modes=("ecbf",),
            return_info=True
        )
    )

    M = info["M"]

    a0 = info["a0"]

    p = info["A"][0]

    rhs = info["b"][0]

    # Incorrect objective, but valid CBF filter.
    a_euclidean = project_to_safe_halfspace(
        a0, p, rhs
    )

    def correction_cost(a):

        da = a - a0

        return 0.5 * da @ M @ da

    return {
        "a0": a0,
        "a_joint": a_safe,
        "a_euclidean": a_euclidean,

        "joint_margin":
            p @ a_safe - rhs,

        "euclidean_margin":
            p @ a_euclidean - rhs,

        "joint_cost":
            correction_cost(a_safe),

        "euclidean_cost":
            correction_cost(a_euclidean)
    }

if __name__ == "__main__":

    results = run_scenario2b()

    for name, data in results.items():

        print(f"\n===== {name} =====")

        print(
            "Stopping time:",
            data["t"][-1]
        )

        print(
            "Minimum h0:",
            np.min(data["h0"])
        )

        print(
            "Final goal distance:",
            data["goal_distance"][-1]
        )

        print(
            "Maximum correction cost:",
            np.max(data["correction_cost"])
        )

        print(
            "Maximum stationarity error:",
            np.max(data["stationarity_error"])
        )

        if data["margins"].size > 0:

            print(
                "Minimum safety margin:",
                np.min(data["margins"])
            )

            assert np.min(
                data["margins"]
            ) >= -1e-8

        for mode, h_B in (
            data["lifted_barriers"].items()
        ):

            print(
                mode, "Minimum h_B:",
                np.min(h_B)
            )

    plot_scenario2b(results)
