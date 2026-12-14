import numpy as np
import matplotlib.pyplot as plt

from main_scenario2b import (
    X_START, DX_START,
    GOAL, CENTER, RADIUS,
    DT, T_END, GOAL_THRESHOLD
)

from main_scenario1 import (
    plot_spherical_obstacle
)

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere
)

from chart_transition import (
    choose_chart,
    convert_chart_state
)

from integrator import rk4_step

from safe_pbds import (
    compute_safe_pbds_acceleration
)


# Official recovery configuration.
RECOVERY_ANGLE = 0.25

tangent = X_START - (X_START @ CENTER) * CENTER

tangent /= np.linalg.norm(tangent)

X_RECOVERY = (
    np.cos(RECOVERY_ANGLE) * CENTER
    + np.sin(RECOVERY_ANGLE) * tangent
)

DX_RECOVERY = np.zeros(3)

RECOVERY_ECBF_GAINS = (24.0, 11.0)

def simulate_extended(
    x0=X_START,
    dx0=DX_START,
    chart_mode="north",
    safety_modes=("ecbf",),
    ecbf_gains=(1.0, 2.0),
    safety_chart=None,
    backend="active_set",
    hysteresis=0.0,
    dt=DT,
    t_end=T_END
):

    if chart_mode not in (
        "north", "south", "switching"
    ):
        raise ValueError("Unknown chart mode")

    if dt <= 0:
        raise ValueError("dt must be positive")

    # 1. Choose the initial chart.
    if chart_mode == "switching":

        chart = choose_chart(x0)

    else:

        chart = chart_mode

    # 2. Initial coordinate state.
    y0 = sphere_to_chart(x0, chart)

    v0 = (
        jacobian_sphere_to_chart(x0, chart)
        @ dx0
    )

    z = np.concatenate([y0, v0])

    # 3. Record trajectory and diagnostics.
    records = {
        "t": [],
        "chart": [],
        "y": [],
        "v": [],
        "a": [],
        "x": [],
        "dx": [],
        "h0": [],
        "h_dot": [],
        "goal_distance": [],
        "correction_cost": [],
        "margins": [],
        "multipliers": []
    }

    lifted_barriers = {
        mode: []
        for mode in safety_modes
        if "bcbf" in mode
    }

    switch_events = []

    n_steps = int(round(t_end / dt))

    # 4. Main integration loop.
    for i in range(n_steps + 1):

        t = i * dt

        y = z[:2]
        v = z[2:]

        x = chart_to_sphere(y, chart)

        J = jacobian_chart_to_sphere(
            y, chart
        )

        dx = J @ v

        a, info = compute_safe_pbds_acceleration(
            y, v, chart,
            GOAL, CENTER, RADIUS,
            safety_modes=safety_modes,
            return_info=True,
            ecbf_gains=ecbf_gains,
            safety_chart=safety_chart,
            backend=backend
        )

        cos_angle = np.clip(
            x @ CENTER, -1.0, 1.0
        )

        h0 = np.arccos(cos_angle) - RADIUS

        sin_angle = np.sqrt(
            max(0.0, 1.0 - cos_angle**2)
        )

        if sin_angle < 1e-12:
            raise RuntimeError(
                "Obstacle distance singularity"
            )

        h_dot = -(CENTER @ dx) / sin_angle

        goal_distance = np.arccos(
            np.clip(x @ GOAL, -1.0, 1.0)
        )

        records["t"].append(t)
        records["chart"].append(chart)

        records["y"].append(y.copy())
        records["v"].append(v.copy())
        records["a"].append(a.copy())

        records["x"].append(x)
        records["dx"].append(dx)

        records["h0"].append(h0)
        records["h_dot"].append(h_dot)

        records["goal_distance"].append(
            goal_distance
        )

        records["correction_cost"].append(
            info["correction_cost"]
        )

        records["margins"].append(
            info["margin"]
        )

        records["multipliers"].append(
            info["lambda"]
        )

        for mode in lifted_barriers:

            lifted_barriers[mode].append(
                info["safety_data"][mode]["h_B"]
            )

        # 5. Termination condition.
        if (
            goal_distance < GOAL_THRESHOLD
            and np.linalg.norm(dx) < GOAL_THRESHOLD
        ):
            break

        if i == n_steps:
            break

        # 6. Freeze the chart for a full RK4 step.
        step_chart = chart

        def F(t_stage, z_stage):

            y_stage = z_stage[:2]

            v_stage = z_stage[2:]

            a_stage = compute_safe_pbds_acceleration(
                y_stage,
                v_stage,
                step_chart,
                GOAL, CENTER, RADIUS,
                safety_modes=safety_modes,
                ecbf_gains=ecbf_gains,
                safety_chart=safety_chart,
                backend=backend
            )

            return np.concatenate([
                v_stage,
                a_stage
            ])

        z_next = rk4_step(F, t, z, dt)

        # 7. Check chart switching AFTER integration.
        if chart_mode == "switching":

            y_old = z_next[:2]

            v_old = z_next[2:]

            x_before = chart_to_sphere(
                y_old, chart
            )

            new_chart = choose_chart(
                x_before,
                current=chart,
                hysteresis=hysteresis
            )

            if new_chart != chart:

                dx_before = (
                    jacobian_chart_to_sphere(
                        y_old, chart
                    ) @ v_old
                )

                y_new, v_new = convert_chart_state(
                    y_old,
                    v_old,
                    chart,
                    new_chart
                )

                x_after = chart_to_sphere(
                    y_new, new_chart
                )

                dx_after = (
                    jacobian_chart_to_sphere(
                        y_new, new_chart
                    ) @ v_new
                )

                switch_events.append({
                    "time": t + dt,
                    "old_chart": chart,
                    "new_chart": new_chart,

                    "position_error":
                        np.linalg.norm(
                            x_after - x_before
                        ),

                    "velocity_error":
                        np.linalg.norm(
                            dx_after - dx_before
                        )
                })

                z_next = np.concatenate([
                    y_new, v_new
                ])

                chart = new_chart

        z = z_next

    data = {
        key: np.asarray(value)
        for key, value in records.items()
    }

    data["lifted_barriers"] = {
        key: np.asarray(value)
        for key, value in lifted_barriers.items()
    }

    data["switch_events"] = switch_events

    data["speed"] = np.linalg.norm(
        data["dx"], axis=1
    )

    return data

def run_full_scenario2b(
    backend="active_set"
):

    configs = {
        "(i) ECBF North": {
            "chart_mode": "north",
            "safety_modes": ("ecbf",)
        },

        "(ii) BCBF Round North": {
            "chart_mode": "north",
            "safety_modes": ("bcbf_round",)
        },

        "(iii) BCBF Flat North": {
            "chart_mode": "north",
            "safety_modes": ("bcbf_flat",)
        },

        "(iv) ECBF Switching": {
            "chart_mode": "switching",
            "safety_modes": ("ecbf",)
        },

        "(v) BCBF Round Switching": {
            "chart_mode": "switching",
            "safety_modes": ("bcbf_round",)
        },

        "(vi) ECBF Recovery": {
            "x0": X_RECOVERY,
            "dx0": DX_RECOVERY,
            "chart_mode": "north",
            "safety_modes": ("ecbf",),
            "ecbf_gains":
                RECOVERY_ECBF_GAINS
        },

        "(vii) BCBF Recovery": {
            "x0": X_RECOVERY,
            "dx0": DX_RECOVERY,
            "chart_mode": "north",
            "safety_modes": ("bcbf_round",)
        }
    }

    results = {}

    for name, config in configs.items():

        print(f"Running {name}...")

        results[name] = simulate_extended(
            backend=backend,
            **config
        )

    return results

def recovery_statistics(t, h, tol=0.0):

    t = np.asarray(t)

    h = np.asarray(h)

    safe = h >= -tol

    indices = np.flatnonzero(safe)

    if len(indices) == 0:

        return {
            "initial": h[0],
            "minimum": np.min(h),
            "first_safe_time": None,
            "persistent_safe_time": None,
            "reentered_unsafe": None
        }

    first = indices[0]

    # Find the first sample after which all
    # remaining samples stay inside the safe set.
    suffix_safe = np.logical_and.accumulate(
        safe[::-1]
    )[::-1]

    persistent = np.flatnonzero(suffix_safe)

    return {
        "initial": h[0],
        "minimum": np.min(h),

        "first_safe_time":
            float(t[first]),

        "persistent_safe_time":
            float(t[persistent[0]])
            if len(persistent) else None,

        "reentered_unsafe":
            bool(np.any(~safe[first:]))
    }

def compare_chart_trajectories(
    reference,
    switching
):

    # Early stopping may yield different lengths.
    n = min(
        len(reference["t"]),
        len(switching["t"])
    )

    np.testing.assert_allclose(
        reference["t"][:n],
        switching["t"][:n],
        atol=1e-12,
        rtol=0
    )

    dx = (
        reference["x"][:n]
        - switching["x"][:n]
    )

    dv = (
        reference["dx"][:n]
        - switching["dx"][:n]
    )

    position_error = np.linalg.norm(
        dx, axis=1
    )

    velocity_error = np.linalg.norm(
        dv, axis=1
    )

    return {
        "t": reference["t"][:n],

        "position_error": position_error,

        "velocity_error": velocity_error
    }

def plot_full_scenario2b(results):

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

        x = data["x"]
        t = data["t"]

        is_switching = "Switching" in name

        style = {}

        if is_switching:

            style = {
                "linestyle": "None",
                "marker": "o",
                "markevery": 40,
                "markersize": 3
            }

        elif "Recovery" in name:

            style = {"linestyle": "--"}

        line, = ax1.plot(
            x[:, 0], x[:, 1], x[:, 2],
            label=name,
            **style
        )

        color = line.get_color()

        ax2.plot(
            t, data["h0"],
            color=color,
            label=name,
            **style
        )

        ax3.plot(
            t, data["goal_distance"],
            color=color,
            label=name,
            **style
        )

        if "Recovery" in name:

            ax4.plot(
                t, data["h0"],
                color=color,
                label=name
            )

            for mode, h_B in (
                data["lifted_barriers"].items()
            ):

                ax5.plot(
                    t, h_B,
                    label=name
                )

    # Compare fixed and switching charts.
    pairs = [
        (
            "(i) ECBF North",
            "(iv) ECBF Switching"
        ),
        (
            "(ii) BCBF Round North",
            "(v) BCBF Round Switching"
        )
    ]

    for fixed, switching in pairs:

        comparison = compare_chart_trajectories(
            results[fixed],
            results[switching]
        )

        ax6.semilogy(
            comparison["t"],
            np.maximum(
                comparison["position_error"],
                1e-16
            ),
            label=switching
        )

    ax1.scatter(*X_START, color="black")

    ax1.scatter(
        *X_RECOVERY,
        color="orange", marker="o"
    )

    ax1.scatter(
        *GOAL,
        color="green", marker="*", s=100
    )

    ax1.set_box_aspect([1, 1, 1])

    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)
    ax1.set_xticks([-1, 0, 1])
    ax1.set_yticks([-1, 0, 1])
    ax1.set_zticks([-1, 0, 1])

    # Look straight at the obstacle while keeping the full sphere in view.
    cx, cy, cz = CENTER
    ax1.set_proj_type("ortho")
    ax1.view_init(
        elev=np.degrees(np.arctan2(cz, np.hypot(cx, cy))),
        azim=np.degrees(np.arctan2(cy, cx))
    )

    for ax in [ax2, ax4, ax5]:

        ax.axhline(
            0.0, color="black",
            linestyle="--"
        )

    titles = [
        "Embedding trajectories",
        "Position barrier",
        "Goal geodesic distance",
        "Position safety recovery",
        "Lifted safety recovery",
        "Chart switching position error"
    ]

    for ax, title in zip(
        [ax1, ax2, ax3, ax4, ax5, ax6],
        titles
    ):

        ax.set_title(title)

        if ax is ax1:

            ax.legend(fontsize=7, loc="lower center", ncol=2)

        else:

            ax.legend(fontsize=7)

            ax.set_xlabel("Time (s)")

            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        "safepbds/learning/scenario0/figures/scenario2b_extended.pdf",
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":

    results = run_full_scenario2b(
        backend="active_set"
    )

    for name, data in results.items():

        print(f"\n===== {name} =====")

        print(
            "Stop time:",
            data["t"][-1]
        )

        print(
            "Minimum h0:",
            np.min(data["h0"])
        )

        print(
            "Switch events:",
            data["switch_events"]
        )

        if data["margins"].size:

            print(
                "Minimum constraint margin:",
                np.min(data["margins"])
            )

        if "Recovery" in name:

            print(
                "Position recovery:",
                recovery_statistics(
                    data["t"], data["h0"]
                )
            )

            for mode, h_B in (
                data["lifted_barriers"].items()
            ):

                print(
                    "Lifted recovery:",
                    recovery_statistics(
                        data["t"], h_B
                    )
                )

    plot_full_scenario2b(results)
    
if __name__ == "__main__":

    results = run_full_scenario2b(
        backend="active_set"
    )

    for name, data in results.items():

        print(f"\n===== {name} =====")

        print(
            "Stop time:",
            data["t"][-1]
        )

        print(
            "Minimum h0:",
            np.min(data["h0"])
        )

        print(
            "Switch events:",
            data["switch_events"]
        )

        if data["margins"].size:

            print(
                "Minimum constraint margin:",
                np.min(data["margins"])
            )

        if "Recovery" in name:

            print(
                "Position recovery:",
                recovery_statistics(
                    data["t"], data["h0"]
                )
            )

            for mode, h_B in (
                data["lifted_barriers"].items()
            ):

                print(
                    "Lifted recovery:",
                    recovery_statistics(
                        data["t"], h_B
                    )
                )

    plot_full_scenario2b(results)
    