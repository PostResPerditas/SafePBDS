import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    hessian_chart_to_sphere,
    jacobian_dot_chart_to_sphere,
    curvature_acceleration
)

from dynamics import proper_acceleration

from pbds import (
    solve_trivial_pbds,
    solve_trivial_pbds_lstsq
)


def test_initial_pbds():

    y = np.array([1.0, 0.0])

    for chart in ["north", "south"]:

        if chart == "north":
            v = np.array([0.3, 0.5])
        else:
            v = np.array([-0.3, 0.5])

        J = jacobian_chart_to_sphere(y, chart)

        H = hessian_chart_to_sphere(y, chart)

        J_dot = jacobian_dot_chart_to_sphere(
            y, v, chart
        )

        b = curvature_acceleration(
            y, v, chart
        )

        a_pbds = solve_trivial_pbds(
            y, v, chart
        )

        a_proper = proper_acceleration(
            0.0, y, v
        )

        ddx = J @ a_pbds + b

        print(f"\n===== {chart} =====")
        print("J:\n", J)
        print("H:\n", H)
        print("J_dot:\n", J_dot)
        print("J_dot @ v:", b)
        print("PBDS acceleration:", a_pbds)
        print("Proper acceleration:", a_proper)
        print("Embedding acceleration:", ddx)

        assert np.allclose(
            a_pbds, a_proper,
            atol=1e-10, rtol=0
        )

        assert np.allclose(
            ddx,
            [-0.34, 0.0, 0.0],
            atol=1e-10, rtol=0
        )

def test_random_states():

    rng = np.random.default_rng(42)

    max_error = 0.0

    for chart in ["north", "south"]:

        for _ in range(100):

            y = rng.uniform(-2.0, 2.0, size=2)
            v = rng.uniform(-1.0, 1.0, size=2)

            a_pbds = solve_trivial_pbds(
                y, v, chart
            )

            a_lstsq = solve_trivial_pbds_lstsq(
                y, v, chart
            )

            a_proper = proper_acceleration(
                0.0, y, v
            )

            J = jacobian_chart_to_sphere(
                y, chart
            )

            b = curvature_acceleration(
                y, v, chart
            )

            x = chart_to_sphere(y, chart)

            dx = J @ v

            ddx = J @ a_pbds + b

            ddx_exact = -(dx @ dx) * x

            error = np.max(
                np.abs(a_pbds - a_proper)
            )

            max_error = max(max_error, error)

            # Test 1: PBDS vs Proper
            assert np.allclose(
                a_pbds, a_proper,
                atol=1e-10, rtol=0
            )

            # Test 2: Two least-squares solvers
            assert np.allclose(
                a_pbds, a_lstsq,
                atol=1e-10, rtol=0
            )

            # Test 3: Zero tangential acceleration
            assert np.allclose(
                J.T @ ddx, np.zeros(2),
                atol=1e-10, rtol=0
            )

            # Test 4: Exact embedding acceleration
            assert np.allclose(
                ddx, ddx_exact,
                atol=1e-10, rtol=0
            )

    print("Maximum acceleration error:", max_error)
    print("All random-state tests passed.")


if __name__ == "__main__":
    # test_initial_pbds()
    test_random_states()
    