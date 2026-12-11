import numpy as np
import matplotlib.pyplot as plt

from main_scenario1 import (
    X0, DX0, GOAL, CENTER,
    RADIUS, KD, DT, T_END,
    simulate_scenario1,
    plot_spherical_obstacle
)

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere
)

from integrator import integrate

from dynamics import state_derivative

from bcbf import compute_bcbf_safe_acceleration


EPSILON = 1.0
DELTA = 0.1
ALPHA_GAIN = 1.0

def make_bcbf_acceleration(chart, mode):

    def acceleration_func(t, y, v):

        return compute_bcbf_safe_acceleration(
            t, y, v, chart,
            GOAL, CENTER, RADIUS,
            kd=KD,
            mode=mode,
            epsilon=EPSILON,
            delta=DELTA,
            alpha_gain=ALPHA_GAIN
        )

    return acceleration_func

def simulate_bcbf(
    chart,
    mode,
    dt=DT,
    t_end=T_END
):

    y0 = sphere_to_chart(X0, chart)

    J_phi = jacobian_sphere_to_chart(
        X0, chart
    )

    v0 = J_phi @ DX0

    z0 = np.concatenate([y0, v0])

    acceleration_func = make_bcbf_acceleration(
        chart, mode
    )

    def F(t, z):

        return state_derivative(
            t, z, acceleration_func
        )

    times, states = integrate(
        F, z0, t_end, dt
    )

    y = states[:, :2]
    v = states[:, 2:]

    n = len(times)

    x = np.zeros((n, 3))
    dx = np.zeros((n, 3))
    a = np.zeros((n, 2))

    kappa = np.zeros((n, 2))

    h0 = np.zeros(n)
    h_B = np.zeros(n)
    h_B_dot = np.zeros(n)

    error_norm = np.zeros(n)
    safe_margin = np.zeros(n)
    correction_norm = np.zeros(n)

    active = np.zeros(n, dtype=bool)

    for i in range(n):

        x[i] = chart_to_sphere(
            y[i], chart
        )

        J = jacobian_chart_to_sphere(
            y[i], chart
        )

        dx[i] = J @ v[i]

        a_safe, data = (
            compute_bcbf_safe_acceleration(
                times[i], y[i], v[i], chart,
                GOAL, CENTER, RADIUS,
                kd=KD,
                mode=mode,
                epsilon=EPSILON,
                delta=DELTA,
                alpha_gain=ALPHA_GAIN,
                return_info=True
            )
        )

        a[i] = a_safe

        kappa[i] = data["kappa"]

        h0[i] = data["h0"]
        h_B[i] = data["h_B"]

        h_B_dot[i] = data["h_B_dot_safe"]

        error_norm[i] = np.sqrt(
            max(0.0, data["error_norm_sq"])
        )

        safe_margin[i] = data["safe_margin"]

        correction_norm[i] = data["correction_norm"]

        active[i] = data["active"]

    return {
        "t": times,
        "y": y,
        "v": v,
        "a": a,
        "x": x,
        "dx": dx,
        "kappa": kappa,
        "speed": np.linalg.norm(dx, axis=1),
        "h0": h0,
        "h_B": h_B,
        "h_B_dot": h_B_dot,
        "error_norm": error_norm,
        "safe_margin": safe_margin,
        "correction_norm": correction_norm,
        "active": active,
        "goal_error":
            np.linalg.norm(x - GOAL, axis=1)
    }

def run_scenario1_comparison(chart="north"):

    # Same ECBF under both metric labels.
    ecbf = simulate_scenario1(
        chart, use_ecbf=True
    )

    results = {
        "ECBF round": ecbf,

        "ECBF flat": ecbf,

        "BCBF round": simulate_bcbf(
            chart, mode="round"
        ),

        "BCBF flat": simulate_bcbf(
            chart, mode="flat"
        )
    }

    return results

def plot_comparison(results):

    fig = plt.figure(figsize=(14, 9))

    ax1 = fig.add_subplot(231, projection="3d")
    ax2 = fig.add_subplot(232)
    ax3 = fig.add_subplot(233)
    ax4 = fig.add_subplot(234)
    ax5 = fig.add_subplot(235)
    ax6 = fig.add_subplot(236)

    theta = np.linspace(0, 2*np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    sx = np.outer(np.cos(theta), np.sin(phi))
    sy = np.outer(np.sin(theta), np.sin(phi))
    sz = np.outer(
        np.ones_like(theta), np.cos(phi)
    )

    ax1.plot_wireframe(
        sx, sy, sz,
        alpha=0.12,
        linewidth=0.5,
        color="gray"
    )

    plot_spherical_obstacle(
        ax1, CENTER, RADIUS
    )

    styles = {
        "ECBF round": ("#1f77b4", "-"),
        "ECBF flat": ("#ff7f0e", ":"),
        "BCBF round": ("#2ca02c", "--"),
        "BCBF flat": ("#d62728", "--")
    }

    for name, data in results.items():

        color, ls = styles[name]

        t = data["t"]
        x = data["x"]

        style = {
            "color": color,
            "linestyle": ls,
            "label": name
        }

        ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            **style
        )

        ax2.plot(t, data["h0"], **style)

        ax3.plot(t, data["speed"], **style)

        ax4.plot(
            t, data["correction_norm"],
            **style
        )

        if "h_B" in data:

            ax5.plot(
                t, data["h_B"], **style
            )

            ax6.plot(
                t, data["error_norm"],
                **style
            )

    ax1.scatter(*X0, color="black", marker="o")

    ax1.scatter(
        *GOAL, color="green",
        marker="*", s=80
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
        "Embedding speed",
        "Acceleration correction",
        "Lifted barrier h_B",
        "Metric velocity error"
    ]

    for ax, title in zip(
        [ax1, ax2, ax3, ax4, ax5, ax6],
        titles
    ):

        ax.set_title(title)
        ax.legend(fontsize=8)

        if ax is not ax1:

            ax.set_xlabel("Time (s)")
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario1_full_cbf_comparison.pdf",
        bbox_inches="tight"
    )

    plt.show()
def test_bcbf_chart_invariance():

    for mode in ["round", "flat"]:

        north = simulate_bcbf(
            "north", mode
        )

        south = simulate_bcbf(
            "south", mode
        )

        position_error = np.linalg.norm(
            north["x"] - south["x"],
            axis=1
        )

        velocity_error = np.linalg.norm(
            north["dx"] - south["dx"],
            axis=1
        )

        print(f"\n===== BCBF {mode} =====")

        print(
            "Maximum position difference:",
            np.max(position_error)
        )

        print(
            "Maximum velocity difference:",
            np.max(velocity_error)
        )

        print(
            "North min h0:",
            np.min(north["h0"])
        )

        print(
            "South min h0:",
            np.min(south["h0"])
        )

        if mode == "round":

            assert np.max(position_error) < 1e-5



if __name__ == "__main__":

    results = run_scenario1_comparison("north")

    for name, data in results.items():

        print(f"\n===== {name} =====")

        print("Minimum h0:",
              np.min(data["h0"]))

        print("Final goal error:",
              data["goal_error"][-1])

        print("Maximum correction:",
              np.max(data["correction_norm"]))

        print("Active samples:",
              np.count_nonzero(data["active"]))

        if "h_B" in data:

            print("Initial h_B:",
                  data["h_B"][0])

            print("Minimum h_B:",
                  np.min(data["h_B"]))

            print("Minimum constraint margin:",
                  np.min(data["safe_margin"]))

    test_bcbf_chart_invariance()

    plot_comparison(results)
