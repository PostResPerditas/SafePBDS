import numpy as np

from chart_transition import (
    choose_chart,
    transition_map,
    transition_jacobian,
    transition_drift,
    convert_chart_state
)

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    curvature_acceleration
)

from main_scenario2b import CENTER, RADIUS

from ecbf import ecbf_constraint

from bcbf import bcbf_constraint

from safe_pbds import (
    solve_safe_qp,
    compute_safe_pbds_acceleration
)

from qp_backend import (
    solve_osqp,
    append_acceleration_bounds
)

from safety_pullback import (
    chart_safety_task,
    distance_safety_task
)

from main_scenario2b_extended import (
    X_RECOVERY,
    DX_RECOVERY,
    simulate_extended,
    recovery_statistics,
    compare_chart_trajectories
)

def test_chart_transition():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])
    a = np.array([-0.2, 0.4])

    y_new, v_new, a_new = convert_chart_state(
        y, v, "north", "south", a
    )

    print("New y:", y_new)
    print("New v:", v_new)
    print("New a:", a_new)

    # 1. Position invariance.
    x1 = chart_to_sphere(y, "north")
    x2 = chart_to_sphere(y_new, "south")

    # 2. Velocity invariance.
    J1 = jacobian_chart_to_sphere(
        y, "north"
    )
    J2 = jacobian_chart_to_sphere(
        y_new, "south"
    )

    dx1 = J1 @ v
    dx2 = J2 @ v_new

    # 3. Embedding acceleration invariance.
    ddx1 = (
        J1 @ a
        + curvature_acceleration(
            y, v, "north"
        )
    )

    ddx2 = (
        J2 @ a_new
        + curvature_acceleration(
            y_new, v_new, "south"
        )
    )

    for old, new in [
        (x1, x2),
        (dx1, dx2),
        (ddx1, ddx2)
    ]:

        np.testing.assert_allclose(
            old, new,
            atol=1e-10, rtol=0
        )

    # 4. Round-trip test.
    y_back, v_back, a_back = (
        convert_chart_state(
            y_new, v_new,
            "south", "north", a_new
        )
    )

    np.testing.assert_allclose(
        y_back, y, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        v_back, v, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        a_back, a, atol=1e-10, rtol=0
    )

    # 5. Finite-difference verification.
    eps = 1e-4

    def Y(t):
        return transition_map(
            y + t*v + 0.5*t*t*a
        )

    a_numeric = (
        Y(eps) - 2*Y(0.0) + Y(-eps)
    ) / eps**2

    np.testing.assert_allclose(
        a_new, a_numeric,
        atol=1e-6, rtol=0
    )

    print("Chart transition passed.")

def test_nonidentity_safety_pullback():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    for mode in ["ecbf", "bcbf_round"]:

        if mode == "ecbf":

            direct = ecbf_constraint(
                y, v, "north",
                CENTER, RADIUS
            )

            A_direct = direct["p"].reshape(1, -1)

        else:

            direct = bcbf_constraint(
                y, v, "north",
                CENTER, RADIUS,
                mode="round"
            )

            A_direct = direct["p_B"].reshape(1, -1)

        b_direct = np.array([direct["rhs"]])

        # Construct in South and pull back to North.
        A_pull, b_pull, task_data = (
            chart_safety_task(
                y, v,
                "north", "south",
                CENTER, RADIUS,
                mode=mode
            )
        )

        print(mode)
        print("Direct A:", A_direct)
        print("Pulled A:", A_pull)
        print("Direct b:", b_direct)
        print("Pulled b:", b_pull)

        np.testing.assert_allclose(
            A_direct, A_pull,
            atol=1e-10, rtol=0
        )

        np.testing.assert_allclose(
            b_direct, b_pull,
            atol=1e-10, rtol=0
        )

        if mode == "bcbf_round":

            np.testing.assert_allclose(
                direct["h_B"],
                task_data["h_B"],
                atol=1e-10, rtol=0
            )

def test_scalar_safety_task():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    direct = ecbf_constraint(
        y, v, "north",
        CENTER, RADIUS
    )

    A, b, data = distance_safety_task(
        y, v, "north",
        CENTER, RADIUS,
        mode="ecbf"
    )

    np.testing.assert_allclose(
        A, direct["p"].reshape(1, -1),
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        b, [direct["rhs"]],
        atol=1e-10, rtol=0
    )

    # Scalar BCBF time-derivative test.
    a = np.array([-0.2, 0.4])

    def evaluate(yy, vv):

        return distance_safety_task(
            yy, vv, "north",
            CENTER, RADIUS,
            mode="bcbf"
        )

    A_B, b_B, data_B = evaluate(y, v)

    # A_B @ a - b_B = h_B_dot + h_B
    hdot = (
        (A_B @ a - b_B)[0]
        - data_B["h_B"]
    )

    def h_at_time(t):

        yy = y + t*v + 0.5*t*t*a

        vv = v + t*a

        return evaluate(yy, vv)[2]["h_B"]

    eps = 1e-6

    hdot_numeric = (
        h_at_time(eps) - h_at_time(-eps)
    ) / (2*eps)

    np.testing.assert_allclose(
        hdot, hdot_numeric,
        atol=1e-8, rtol=0
    )

    print("Scalar safety task passed.")

def test_osqp_backend():

    rng = np.random.default_rng(42)

    max_error = 0.0

    for _ in range(50):

        n = 2
        m = 4

        # Construct a positive definite objective.
        B = rng.normal(size=(n, n))

        M = B.T @ B + 0.5 * np.eye(n)

        r = rng.normal(size=n)

        A = rng.normal(size=(m, n))

        # Construct a guaranteed feasible point.
        a_feasible = rng.normal(size=n)

        slack = rng.uniform(
            0.0, 1.0, size=m
        )

        b = A @ a_feasible - slack

        # Independent active-set solution.
        a1, info1 = solve_safe_qp(
            M, r, A, b
        )

        # General numerical QP solution.
        a2, info2 = solve_osqp(
            M, r, A, b
        )

        error = np.linalg.norm(a1 - a2)

        max_error = max(max_error, error)

        np.testing.assert_allclose(
            a1, a2,
            atol=1e-6, rtol=0
        )

        assert np.min(
            info2["margin"]
        ) >= -1e-7

        assert (
            info2["stationarity_error"] < 1e-6
        )

        assert (
            info2["complementarity_error"] < 1e-6
        )

    print("Maximum OSQP error:", max_error)

    print("OSQP backend tests passed.")

def test_acceleration_bounds():

    M = np.eye(2)

    r = np.zeros(2)

    A = np.array([
        [1.0, 1.0]
    ])

    b = np.array([1.0])

    # Case 1: Feasible acceleration bounds.
    A1, b1 = append_acceleration_bounds(
        A, b,
        a_min=np.array([-1.0, -1.0]),
        a_max=np.array([0.8, 0.4])
    )

    a, info = solve_osqp(
        M, r, A1, b1
    )

    print("Bounded solution:", a)

    np.testing.assert_allclose(
        a, [0.6, 0.4],
        atol=1e-6, rtol=0
    )

    # Case 2: Infeasible acceleration bounds.
    A2, b2 = append_acceleration_bounds(
        A, b,
        a_min=np.array([-1.0, -1.0]),
        a_max=np.array([0.4, 0.4])
    )

    try:

        solve_osqp(M, r, A2, b2)

    except RuntimeError as exc:

        if "primal infeasible" not in str(exc).lower():
            raise

        print("Infeasibility detected:", exc)

    else:

        raise AssertionError(
            "Expected an infeasible QP"
        )

def test_safe_policy_chart_transition():

    from main_scenario2b import GOAL

    y = np.array([0.4, -0.7])

    v = np.array([0.3, 0.5])

    y_new, v_new = convert_chart_state(
        y, v, "north", "south"
    )

    J_T = transition_jacobian(y)

    b_T = transition_drift(y, v)

    for mode in ["ecbf", "bcbf_round"]:

        a_north = compute_safe_pbds_acceleration(
            y, v, "north",
            GOAL, CENTER, RADIUS,
            safety_modes=(mode,)
        )

        a_south = compute_safe_pbds_acceleration(
            y_new, v_new, "south",
            GOAL, CENTER, RADIUS,
            safety_modes=(mode,)
        )

        a_expected = J_T @ a_north + b_T

        error = np.linalg.norm(
            a_south - a_expected
        )

        print(mode, "Policy chart error:", error)

        np.testing.assert_allclose(
            a_south, a_expected,
            atol=1e-10, rtol=0
        )

def test_switching_trajectory():

    for mode in ["ecbf", "bcbf_round"]:

        fixed = simulate_extended(
            chart_mode="north",
            safety_modes=(mode,)
        )

        switching = simulate_extended(
            chart_mode="switching",
            safety_modes=(mode,)
        )

        comparison = compare_chart_trajectories(
            fixed, switching
        )

        max_error = np.max(
            comparison["position_error"]
        )

        print(mode, "Trajectory error:", max_error)

        assert max_error < 1e-6

        assert np.min(
            switching["h0"]
        ) >= -1e-7

        assert len(
            switching["switch_events"]
        ) > 0

        for event in switching["switch_events"]:

            assert (
                event["position_error"] < 1e-10
            )

            assert (
                event["velocity_error"] < 1e-10
            )

        for h_B in (
            switching["lifted_barriers"].values()
        ):

            assert np.min(h_B) >= -1e-7

def test_safety_recovery():

    configs = [
        ("ecbf", (24.0, 11.0)),
        ("bcbf_round", (1.0, 2.0))
    ]

    for mode, gains in configs:

        data = simulate_extended(
            x0=X_RECOVERY,
            dx0=DX_RECOVERY,
            chart_mode="north",
            safety_modes=(mode,),
            ecbf_gains=gains
        )

        np.testing.assert_allclose(
            data["h0"][0],
            -0.25,
            atol=1e-10,
            rtol=0
        )

        assert np.min(
            data["margins"]
        ) >= -1e-8

        stats = recovery_statistics(
            data["t"], data["h0"]
        )

        print(mode, stats)

        assert stats["first_safe_time"] is not None

        assert not stats["reentered_unsafe"]

        assert data["h0"][-1] > 0.0

        assert data["goal_distance"][-1] < 0.05

        assert data["speed"][-1] < 0.05

        if mode == "bcbf_round":

            h_B = data["lifted_barriers"][mode]

            assert h_B[0] < 0.0

            stats_B = recovery_statistics(
                data["t"], h_B
            )

            print("Lifted recovery:", stats_B)

            assert (
                stats_B["first_safe_time"]
                is not None
            )

            assert not stats_B["reentered_unsafe"]

            assert h_B[-1] > 0.0

def test_safety_task_dimension():

    # Original ECBF.
    direct_ecbf = simulate_extended(
        safety_modes=("ecbf",)
    )

    # Same ECBF, defined on scalar distance space.
    scalar_ecbf = simulate_extended(
        safety_modes=("distance_ecbf",)
    )

    comparison = compare_chart_trajectories(
        direct_ecbf, scalar_ecbf
    )

    assert np.max(
        comparison["position_error"]
    ) < 1e-7

    # Original two-dimensional BCBF.
    round_bcbf = simulate_extended(
        safety_modes=("bcbf_round",)
    )

    # New one-dimensional BCBF.
    scalar_bcbf = simulate_extended(
        safety_modes=("distance_bcbf",)
    )

    for name, data in [
        ("Round BCBF", round_bcbf),
        ("Scalar BCBF", scalar_bcbf)
    ]:

        print(f"\n===== {name} =====")

        print(
            "Minimum h0:",
            np.min(data["h0"])
        )

        print(
            "Stop time:",
            data["t"][-1]
        )

        print(
            "Final goal distance:",
            data["goal_distance"][-1]
        )

        for h_B in (
            data["lifted_barriers"].values()
        ):

            print(
                "Minimum lifted barrier:",
                np.min(h_B)
            )

            assert np.min(h_B) >= -1e-7

        assert np.min(data["h0"]) >= -1e-7


if __name__ == "__main__":

    # Phase 1: Geometry.
    test_chart_transition()

    test_nonidentity_safety_pullback()

    test_scalar_safety_task()

    # Phase 2: Numerical optimization.
    test_osqp_backend()

    test_acceleration_bounds()

    # Phase 3: SafePBDS policy.
    test_safe_policy_chart_transition()

    # Phase 4: Continuous trajectories.
    test_switching_trajectory()

    test_safety_recovery()

    # Phase 5: Independent extension.
    test_safety_task_dimension()

    print("\nAll extended SafePBDS tests passed.")
    