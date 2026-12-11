import numpy as np

from safe_pbds import (
    project_weighted_halfspace,
    solve_safe_qp,
    compute_safe_pbds_acceleration
)

from ecbf import project_to_safe_halfspace

from multi_pbds import (
    build_autonomous_tasks,
    solve_multi_task_pbds
)

from main_scenario2b import (
    X_START, DX_START,
    GOAL, CENTER, RADIUS,
    compare_projection_at_state
)

from sphere import (
    sphere_to_chart,
    jacobian_sphere_to_chart
)

def test_weighted_projection():

    M = np.diag([1.0, 4.0])

    a0 = np.zeros(2)

    r = M @ a0

    p = np.array([1.0, 1.0])

    rhs = 1.0

    a_weighted = project_weighted_halfspace(
        a0, M, p, rhs
    )

    a_euclidean = project_to_safe_halfspace(
        a0, p, rhs
    )

    a_qp, info = solve_safe_qp(
        M, r,
        p.reshape(1, -1),
        np.array([rhs])
    )

    np.testing.assert_allclose(
        a_weighted, [0.8, 0.2],
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        a_euclidean, [0.5, 0.5],
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        a_qp, a_weighted,
        atol=1e-10, rtol=0
    )

    cost_weighted = (
        0.5 * a_weighted @ M @ a_weighted
    )

    cost_euclidean = (
        0.5 * a_euclidean @ M @ a_euclidean
    )

    assert cost_weighted < cost_euclidean

    print("Weighted solution:", a_weighted)

    print("Euclidean solution:", a_euclidean)

    print("Weighted cost:", cost_weighted)

    print("Euclidean cost:", cost_euclidean)

def test_multiple_constraints():

    M = np.diag([1.0, 4.0])

    r = np.zeros(2)

    A = np.eye(2)

    b = np.array([1.0, 2.0])

    a, info = solve_safe_qp(
        M, r, A, b
    )

    print("Solution:", a)
    print("Active set:", info["active_set"])
    print("Multipliers:", info["lambda"])
    print("Margin:", info["margin"])

    np.testing.assert_allclose(
        a, [1.0, 2.0],
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        info["lambda"],
        [1.0, 8.0],
        atol=1e-10, rtol=0
    )

    assert np.all(info["margin"] >= -1e-10)

    assert np.all(info["lambda"] >= -1e-10)

    assert info["stationarity_error"] < 1e-10

    assert info["complementarity_error"] < 1e-10

def test_infeasible_constraints():

    M = np.eye(2)

    r = np.zeros(2)

    A = np.array([
        [1.0, 0.0],
        [-1.0, 0.0]
    ])

    b = np.array([1.0, 0.0])

    try:

        solve_safe_qp(M, r, A, b)

    except RuntimeError:

        print("Infeasibility correctly detected.")

    else:

        raise AssertionError(
            "Infeasible QP was not detected"
        )
    
def test_nominal_pbds_regression():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    for chart in ["north", "south"]:

        tasks = build_autonomous_tasks(
            y, v, chart, GOAL
        )

        a_old = solve_multi_task_pbds(
            tasks
        )

        a_new = compute_safe_pbds_acceleration(
            y, v, chart,
            GOAL, CENTER, RADIUS,
            safety_modes=()
        )

        np.testing.assert_allclose(
            a_new, a_old,
            atol=1e-10, rtol=0
        )

    print("Nominal PBDS regression passed.")

def test_initial_safe_pbds():

    y = sphere_to_chart(
        X_START, "north"
    )

    v = (
        jacobian_sphere_to_chart(
            X_START, "north"
        ) @ DX_START
    )

    expected = {
        "ecbf": [
            -0.10700726, 0.60778475
        ],
        "bcbf_round": [
            -0.41538806, 1.23597930
        ],
        "bcbf_flat": [
            -0.47381088, 1.35499090
        ]
    }

    for mode, a_expected in expected.items():

        a, info = (
            compute_safe_pbds_acceleration(
                y, v, "north",
                GOAL, CENTER, RADIUS,
                safety_modes=(mode,),
                return_info=True
            )
        )

        print(f"\n===== {mode} =====")

        print("M:\n", info["M"])
        print("r:", info["r"])
        print("A:", info["A"])
        print("b:", info["b"])
        print("Nominal acceleration:", info["a0"])
        print("Safe acceleration:", a)
        print("Margin:", info["margin"])

        np.testing.assert_allclose(
            a, a_expected,
            atol=1e-7, rtol=0
        )

        assert np.all(
            info["margin"] >= -1e-9
        )

        assert info["stationarity_error"] < 1e-9

        assert info["complementarity_error"] < 1e-9

def test_combined_safety():

    y = sphere_to_chart(
        X_START, "north"
    )

    v = np.zeros(2)

    a, info = compute_safe_pbds_acceleration(
        y, v, "north",
        GOAL, CENTER, RADIUS,
        safety_modes=(
            "ecbf",
            "bcbf_round"
        ),
        return_info=True
    )

    print("Combined safety solution:", a)

    print("Margins:", info["margin"])

    print("Active set:", info["active_set"])

    print("Multipliers:", info["lambda"])

    assert np.all(info["margin"] >= -1e-9)

    assert info["stationarity_error"] < 1e-9

    assert info["complementarity_error"] < 1e-9

def test_against_scipy():

    from scipy.optimize import (
        minimize,
        LinearConstraint
    )

    y = sphere_to_chart(
        X_START, "north"
    )

    v = np.zeros(2)

    for mode in [
        "ecbf",
        "bcbf_round",
        "bcbf_flat"
    ]:

        a_ours, info = (
            compute_safe_pbds_acceleration(
                y, v, "north",
                GOAL, CENTER, RADIUS,
                safety_modes=(mode,),
                return_info=True
            )
        )

        M = info["M"]
        r = info["r"]
        A = info["A"]
        b = info["b"]

        def objective(a):

            return (
                0.5 * a @ M @ a - r @ a
            )

        def gradient(a):

            return M @ a - r

        constraint = LinearConstraint(
            A,
            lb=b,
            ub=np.inf
        )

        result = minimize(
            objective,
            x0=info["a0"],
            jac=gradient,
            constraints=[constraint],
            method="SLSQP",
            options={
                "ftol": 1e-12,
                "maxiter": 200
            }
        )

        assert result.success, result.message

        a_scipy = result.x

        error = np.linalg.norm(
            a_scipy - a_ours
        )

        print(mode, "SciPy error:", error)

        np.testing.assert_allclose(
            a_scipy, a_ours,
            atol=1e-6, rtol=0
        )

def test_projection_on_real_state():

    y = sphere_to_chart(
        X_START, "north"
    )

    v = np.zeros(2)

    data = compare_projection_at_state(
        y, v, "north"
    )

    for key, value in data.items():

        print(key, ":", value)

    assert data["joint_margin"] >= -1e-10

    assert data["euclidean_margin"] >= -1e-10

    assert (
        data["joint_cost"]
        <= data["euclidean_cost"] + 1e-10
    )

def test_coordinate_invariance():

    M = np.diag([1.0, 4.0])

    r = np.zeros(2)

    A = np.array([[1.0, 1.0]])

    b = np.array([1.0])

    a, _ = solve_safe_qp(
        M, r, A, b
    )

    # Non-conformal coordinate transformation.
    T = np.diag([2.0, 1.0])

    T_inv = np.linalg.inv(T)

    M_new = T_inv.T @ M @ T_inv

    r_new = T_inv.T @ r

    A_new = A @ T_inv

    b_new = b.copy()

    a_new, _ = solve_safe_qp(
        M_new,
        r_new,
        A_new,
        b_new
    )

    a_reconstructed = T_inv @ a_new

    print("Original solution:", a)

    print("New coordinate solution:", a_new)

    print("Reconstructed:", a_reconstructed)

    np.testing.assert_allclose(
        a,
        a_reconstructed,
        atol=1e-10,
        rtol=0
    )

    # Compare Euclidean projections.
    ae_old = project_to_safe_halfspace(
        np.zeros(2),
        A[0],
        b[0]
    )

    ae_new = project_to_safe_halfspace(
        np.zeros(2),
        A_new[0],
        b_new[0]
    )

    ae_reconstructed = T_inv @ ae_new

    print("Original Euclidean:", ae_old)

    print(
        "Reconstructed Euclidean:",
        ae_reconstructed
    )

if __name__ == "__main__":

    # test_weighted_projection()

    # test_multiple_constraints()

    # test_infeasible_constraints()

    # test_nominal_pbds_regression()

    # test_initial_safe_pbds()

    # test_combined_safety()

    # test_against_scipy()

    # test_projection_on_real_state()

    test_coordinate_invariance()

    print("\nAll SafePBDS tests passed.")