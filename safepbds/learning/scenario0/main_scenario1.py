import numpy as np
import matplotlib.pyplot as plt

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere
)

from integrator import integrate

from dynamics import state_derivative

from direct_smcs import nominal_smcs_acceleration

from ecbf import (
    compute_safe_acceleration,
    ecbf_constraint
)


X0 = np.array([1.0, 0.0, 0.0])

DX0 = np.array([0.0, 0.3, 0.2])

GOAL = np.array([-0.5, 0.8, -0.3])
GOAL /= np.linalg.norm(GOAL)

CENTER = np.array([0.3, 0.5, 0.1])
CENTER /= np.linalg.norm(CENTER)

RADIUS = 0.5

KD = 4.0

KAPPA1 = 1.0
KAPPA2 = 2.0

DT = 0.01
T_END = 10.0

def make_acceleration(chart, use_ecbf):

    def acceleration_func(t, y, v):

        if use_ecbf:

            return compute_safe_acceleration(
                t, y, v, chart,
                GOAL, CENTER, RADIUS,
                KD, KAPPA1, KAPPA2
            )

        return nominal_smcs_acceleration(
            t, y, v, chart,
            GOAL, KD
        )

    return acceleration_func

def simulate_scenario1(
    chart,
    use_ecbf,
    dt=DT,
    t_end=T_END
):

    # Initial local-coordinate state.
    y0 = sphere_to_chart(X0, chart)

    J_phi = jacobian_sphere_to_chart(
        X0, chart
    )

    v0 = J_phi @ DX0

    z0 = np.concatenate([y0, v0])

    acceleration_func = make_acceleration(
        chart, use_ecbf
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

    h0 = np.zeros(n)
    h_dot = np.zeros(n)
    h_ddot = np.zeros(n)

    ecbf_margin = np.zeros(n)

    nominal_margin = np.zeros(n)

    correction_norm = np.zeros(n)

    active = np.zeros(n, dtype=bool)

    for i in range(n):

        t = times[i]

        x[i] = chart_to_sphere(
            y[i], chart
        )

        J = jacobian_chart_to_sphere(
            y[i], chart
        )

        dx[i] = J @ v[i]

        a[i] = acceleration_func(
            t, y[i], v[i]
        )

        # Safety information.
        info = ecbf_constraint(
            y[i], v[i], chart,
            CENTER, RADIUS,
            KAPPA1, KAPPA2
        )

        a_nom = nominal_smcs_acceleration(
            t, y[i], v[i], chart,
            GOAL, KD
        )

        h0[i] = info["h0"]

        h_dot[i] = info["h_dot"]

        h_ddot[i] = (
            info["b_h"] + info["p"] @ a[i]
        )

        ecbf_margin[i] = (
            h_ddot[i]
            + KAPPA2 * h_dot[i]
            + KAPPA1 * h0[i]
        )

        nominal_margin[i] = (
            info["p"] @ a_nom - info["rhs"]
        )

        correction_norm[i] = np.linalg.norm(
            a[i] - a_nom
        )

        active[i] = (
            use_ecbf and nominal_margin[i] < 0.0
        )

    return {
        "t": times,
        "y": y,
        "v": v,
        "a": a,
        "x": x,
        "dx": dx,
        "speed": np.linalg.norm(dx, axis=1),
        "h0": h0,
        "h_dot": h_dot,
        "h_ddot": h_ddot,
        "psi1": h_dot + h0,
        "ecbf_margin": ecbf_margin,
        "nominal_margin": nominal_margin,
        "correction_norm": correction_norm,
        "active": active,
        "goal_error":
            np.linalg.norm(x - GOAL, axis=1)
    }

def run_scenario1_ecbf():

    results = {}

    for chart in ["north", "south"]:

        results[f"Nominal {chart}"] = (
            simulate_scenario1(
                chart,
                use_ecbf=False
            )
        )

        results[f"ECBF {chart}"] = (
            simulate_scenario1(
                chart,
                use_ecbf=True
            )
        )

    return results

def plot_spherical_obstacle(ax, center, radius):

    # Construct orthonormal tangent basis.
    ref = np.array([0.0, 0.0, 1.0])

    if abs(center @ ref) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])

    e1 = ref - (center @ ref) * center
    e1 /= np.linalg.norm(e1)

    e2 = np.cross(center, e1)

    theta = np.linspace(0.0, radius, 30)

    phi = np.linspace(0.0, 2*np.pi, 100)

    T, P = np.meshgrid(theta, phi)

    cap = (
        np.cos(T)[..., None] * center
        + np.sin(T)[..., None] * (
            np.cos(P)[..., None] * e1
            + np.sin(P)[..., None] * e2
        )
    )

    ax.plot_surface(
        cap[:, :, 0],
        cap[:, :, 1],
        cap[:, :, 2],
        color="red",
        alpha=0.30,
        linewidth=0
    )

    boundary = (
        np.cos(radius) * center
        + np.sin(radius) * (
            np.cos(phi)[:, None] * e1
            + np.sin(phi)[:, None] * e2
        )
    )

    ax.plot(
        boundary[:, 0],
        boundary[:, 1],
        boundary[:, 2],
        color="red",
        linewidth=1.5
    )

def plot_scenario1_results(results):

    fig = plt.figure(figsize=(12, 9))

    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    # Unit sphere.
    theta = np.linspace(0, 2*np.pi, 60)
    phi = np.linspace(0, np.pi, 30)

    sx = np.outer(np.cos(theta), np.sin(phi))
    sy = np.outer(np.sin(theta), np.sin(phi))
    sz = np.outer(np.ones_like(theta), np.cos(phi))

    ax1.plot_wireframe(
        sx, sy, sz,
        color="gray",
        alpha=0.15,
        linewidth=0.5
    )

    # Obstacle.
    plot_spherical_obstacle(
        ax1, CENTER, RADIUS
    )

    for name, data in results.items():

        t = data["t"]
        x = data["x"]

        line, = ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name
        )

        color = line.get_color()

        ax2.plot(
            t, data["h0"],
            color=color,
            label=name
        )

        ax3.plot(
            t, data["ecbf_margin"],
            color=color,
            label=name
        )

        ax4.plot(
            t, data["correction_norm"],
            color=color,
            label=name
        )

    # Initial and target states.
    ax1.scatter(*X0, color="black", marker="o")

    ax1.scatter(
        *GOAL,
        color="green",
        marker="*",
        s=100
    )

    ax1.set_box_aspect([1, 1, 1])

    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)

    ax2.axhline(0.0, color="red", linestyle="--")

    ax3.axhline(0.0, color="red", linestyle="--")

    ax1.set_title("Sphere trajectories")

    ax2.set_title("Safety function h0")

    ax3.set_title("ECBF constraint margin")

    ax4.set_title("Safety correction magnitude")

    for ax in [ax2, ax3, ax4]:

        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)

    for ax in [ax1, ax2, ax3, ax4]:

        ax.legend(fontsize=8)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario1_ecbf_comparison.pdf",
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":

    results = run_scenario1_ecbf()

    for name, data in results.items():

        print(f"\n===== {name} =====")

        print("Minimum h0:", np.min(data["h0"]))

        print("Minimum psi1:", np.min(data["psi1"]))

        print(
            "Minimum ECBF margin:",
            np.min(data["ecbf_margin"])
        )

        print(
            "Maximum correction:",
            np.max(data["correction_norm"])
        )

        print(
            "Active samples:",
            np.count_nonzero(data["active"])
        )

        print(
            "Final goal error:",
            data["goal_error"][-1]
        )

    for method in ["Nominal", "ECBF"]:

        xn = results[f"{method} north"]["x"]

        xs = results[f"{method} south"]["x"]

        error = np.max(
            np.linalg.norm(xn - xs, axis=1)
        )

        print(
            method,
            "Chart invariance error:",
            error
        )

    plot_scenario1_results(results)
    