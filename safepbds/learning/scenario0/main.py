import numpy as np
import matplotlib.pyplot as plt

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere
)

from integrator import integrate

from dynamics import (
    flat_acceleration,
    proper_acceleration,
    state_derivative
)

from pbds import make_pbds_acceleration

from diagnostics import (
    evaluate_pbds_dynamics,
    compare_scenario0,
    plot_diagnostics
)

X0 = np.array([1.0, 0.0, 0.0])
DX0 = np.array([0.0, 0.5, 0.3])

DT = 0.01
T_END = 10.0

PLOT_STYLES = {
    "Proper North": {
        "color": "#1f77b4",
        "linestyle": "-",
        "linewidth": 2.0
    },
    "Flat North": {
        "color": "#ff7f0e",
        "linestyle": "-",
        "linewidth": 2.0
    },
    "Proper South": {
        "color": "#2ca02c",
        "linestyle": "None",
        "marker": "o",
        "markersize": 4,
        "markevery": (0, 90)
    },
    "Flat South": {
        "color": "#d62728",
        "linestyle": "-",
        "linewidth": 2.0
    },
    "PBDS North": {
        "color": "#9467bd",
        "linestyle": "None",
        "marker": "s",
        "markersize": 4,
        "markevery": (30, 90)
    },
    "PBDS South": {
        "color": "#8c564b",
        "linestyle": "None",
        "marker": "D",
        "markersize": 4,
        "markevery": (60, 90)
    }
}

def simulate(chart, acceleration_func,
             dt=DT, t_end=T_END):

    # 1. Transform the initial position.
    y0 = sphere_to_chart(X0, chart)

    # 2. Transform the initial velocity.
    J_phi = jacobian_sphere_to_chart(
        X0, chart
    )
    v0 = J_phi @ DX0

    # 3. Construct the initial state.
    z0 = np.concatenate([y0, v0])

    # 4. Construct the ODE.
    def F(t, z):
        return state_derivative(
            t, z, acceleration_func
        )

    # 5. Numerical integration.
    times, states = integrate(
        F, z0, t_end, dt
    )

    # 6. Extract local coordinate states.
    y = states[:, :2]
    v = states[:, 2:]

    # 7. Recover embedding-space states.
    x = np.zeros((len(times), 3))
    dx = np.zeros((len(times), 3))
    a = np.zeros((len(times), 2))

    for i in range(len(times)):

        x[i] = chart_to_sphere(
            y[i], chart
        )

        J_f = jacobian_chart_to_sphere(
            y[i], chart
        )

        dx[i] = J_f @ v[i]

        a[i] = acceleration_func(
            times[i], y[i], v[i]
        )

    # 8. Compute evaluation quantities.
    speed = np.linalg.norm(dx, axis=1)

    local_speed = np.linalg.norm(v, axis=1)

    kinetic_energy = 0.5 * speed**2

    return {
        "t": times,
        "y": y,
        "v": v,
        "a": a,
        "x": x,
        "dx": dx,
        "speed": speed,
        "local_speed": local_speed,
        "energy": kinetic_energy
    }

def plot_results(results):

    fig = plt.figure(figsize=(12, 9))

    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    # Construct the unit sphere.
    u = np.linspace(0, 2 * np.pi, 60)
    w = np.linspace(0, np.pi, 30)

    sx = np.outer(np.cos(u), np.sin(w))
    sy = np.outer(np.sin(u), np.sin(w))
    sz = np.outer(np.ones_like(u), np.cos(w))

    ax1.plot_surface(
        sx, sy, sz,
        color="gray",
        alpha=0.12,
        linewidth=0
    )

    # Plot all configurations.
    for name, data in results.items():

        x = data["x"]
        y = data["y"]
        t = data["t"]

        style = PLOT_STYLES[name]

        ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name,
            **style
        )

        ax2.plot(
            y[:, 0], y[:, 1],
            label=name,
            **style
        )

        ax3.plot(
            t, data["speed"],
            label=name,
            **style
        )

        ax4.plot(
            t, data["local_speed"],
            label=name,
            **style
        )

    ax1.scatter(*X0, color="black", s=40)

    ax1.set_title("Embedding trajectory")
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.set_zlabel("x3")
    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)

    ax2.set_title("Local coordinate trajectory")
    ax2.set_xlabel("y1")
    ax2.set_ylabel("y2")
    ax2.set_aspect("equal", adjustable="box")

    ax3.set_title("Embedding speed")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("||dx/dt||")

    ax4.set_title("Local coordinate speed")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("||dy/dt||")

    for ax in [ax1, ax2, ax3, ax4]:
        ax.legend()
        ax.grid(True)

    plt.tight_layout()

    plt.savefig("safepbds/learning/scenario0/figures/scenario0_comparison.pdf",
                bbox_inches="tight")

    plt.show()

def exact_geodesic(times):

    omega = np.linalg.norm(DX0)

    if omega == 0.0:
        x = np.repeat(
            X0[None, :], len(times), axis=0
        )
        return x, np.zeros_like(x)

    angle = omega * times[:, None]

    x = (
        np.cos(angle) * X0
        + np.sin(angle) * DX0 / omega
    )

    dx = (
        -omega * np.sin(angle) * X0
        + np.cos(angle) * DX0
    )

    return x, dx

def evaluate_result(data):

    x = data["x"]
    dx = data["dx"]
    speed = data["speed"]

    x_exact, dx_exact = exact_geodesic(
        data["t"]
    )

    # Sphere constraint residual.
    sphere_error = np.max(
        np.abs(np.sum(x**2, axis=1) - 1.0)
    )

    # Velocity tangent condition.
    tangent_error = np.max(
        np.abs(np.sum(x * dx, axis=1))
    )

    # Position error against the exact solution.
    trajectory_error = np.max(
        np.linalg.norm(
            x - x_exact, axis=1
        )
    )

    # Speed variation.
    speed_error = np.max(
        np.abs(speed - speed[0])
    )

    # Kinetic energy variation.
    energy_error = np.max(
        np.abs(
            data["energy"] - data["energy"][0]
        )
    )

    return {
        "sphere_error": sphere_error,
        "tangent_error": tangent_error,
        "trajectory_error": trajectory_error,
        "speed_error": speed_error,
        "energy_error": energy_error
    }

def run_scenario0(dt=DT, t_end=T_END):

    configs = [
        (
            "Proper North",
            "north",
            proper_acceleration
        ),
        (
            "Flat North",
            "north",
            flat_acceleration
        ),
        (
            "Proper South",
            "south",
            proper_acceleration
        ),
        (
            "Flat South",
            "south",
            flat_acceleration
        ),
        (
            "PBDS North",
            "north",
            make_pbds_acceleration("north")
        ),
        (
            "PBDS South",
            "south",
            make_pbds_acceleration("south")
        )
    ]

    results = {}

    for name, chart, acceleration_func in configs:

        print(f"Running {name}...")

        results[name] = simulate(
            chart,
            acceleration_func,
            dt=dt,
            t_end=t_end
        )

    return results

if __name__ == "__main__":

    # 1. Simulate all six configurations.
    results = run_scenario0()

    # 2. Evaluate against analytical geodesics.
    for name, data in results.items():

        print(f"\n===== {name} =====")

        metrics = evaluate_result(data)

        for key, value in metrics.items():
            print(f"{key}: {value:.6e}")

    # 3. Evaluate PBDS dynamics.
    diagnostics = {
        "North": evaluate_pbds_dynamics(
            results["PBDS North"],
            "north"
        ),
        "South": evaluate_pbds_dynamics(
            results["PBDS South"],
            "south"
        )
    }

    # 4. Compare different trajectories.
    comparisons = compare_scenario0(results)

    # 5. Print diagnostic results.
    for chart, data in diagnostics.items():

        print(f"\n===== PBDS {chart} =====")

        for key, value in data.items():

            if key != "t":
                print(
                    f"{key}: "
                    f"{np.max(value):.6e}"
                )

    for name, data in comparisons.items():

        print(f"\n===== {name} =====")

        print(
            "Maximum position error:",
            np.max(data["position_error"])
        )

        print(
            "Maximum velocity error:",
            np.max(data["velocity_error"])
        )

    # 6. Visualize all results.
    plot_results(results)

    plot_diagnostics(diagnostics, comparisons)
