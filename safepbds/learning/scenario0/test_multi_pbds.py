import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere
)

from task_maps import (
    distance_map,
    distance_task_kinematics,
    composite_distance_hessian
)

from pbds_tasks import (
    attractor_task,
    damping_task
)

from multi_pbds import solve_multi_task_pbds

from pbds import (
    solve_trivial_pbds,
    solve_single_task_pbds
)


GOAL = np.array([0.0, 1.0, 0.0])

def test_composite_derivatives():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    eps = 1e-6

    for chart in ["north", "south"]:

        data = distance_task_kinematics(
            y, v, chart, GOAL
        )

        J = data["J"]
        b = data["b"]

        H = composite_distance_hessian(
            y, chart, GOAL
        )

        J_num = np.zeros((1, 2))
        H_num = np.zeros((2, 2))

        for j in range(2):

            delta = np.zeros(2)
            delta[j] = eps

            y_plus = y + delta
            y_minus = y - delta

            x_plus = chart_to_sphere(
                y_plus, chart
            )

            x_minus = chart_to_sphere(
                y_minus, chart
            )

            d_plus = distance_map(x_plus, GOAL)
            d_minus = distance_map(x_minus, GOAL)

            J_num[:, j] = (
                d_plus - d_minus
            ) / (2 * eps)

            J_plus = distance_task_kinematics(
                y_plus, v, chart, GOAL
            )["J"]

            J_minus = distance_task_kinematics(
                y_minus, v, chart, GOAL
            )["J"]

            H_num[:, j] = (
                (J_plus - J_minus)
                / (2 * eps)
            ).ravel()

        J_error = np.max(np.abs(J - J_num))

        H_error = np.max(np.abs(H - H_num))

        b_from_H = v @ H @ v

        print(chart, "J error:", J_error)
        print(chart, "H error:", H_error)
        print(chart, "b1:", data["b1"])
        print(chart, "b2:", data["b2"])

        assert J_error < 1e-8
        assert H_error < 1e-8

        np.testing.assert_allclose(
            b, [b_from_H],
            atol=1e-10, rtol=0
        )

def test_initial_multi_pbds():

    y = np.array([1.0, 0.0])
    v = np.array([0.3, 0.5])

    tasks = [
        attractor_task(
            y, v, "north", GOAL
        ),
        damping_task(
            y, v, "north"
        )
    ]

    a_normal = solve_multi_task_pbds(
        tasks, method="normal"
    )

    a_ls, info = solve_multi_task_pbds(
        tasks,
        method="lstsq",
        return_info=True
    )

    print("M:\n", info["M"])
    print("r:", info["r"])
    print("A:\n", info["A"])
    print("c:", info["c"])
    print("Acceleration:", a_ls)
    print("Rank:", info["rank"])
    print("Optimality:", info["optimality_error"])

    np.testing.assert_allclose(
        a_normal, a_ls,
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        a_ls,
        [-1.36, 0.3875 / 1.5],
        atol=1e-10, rtol=0
    )

    assert info["rank"] == 2
    assert info["optimality_error"] < 1e-10

    np.testing.assert_allclose(
        info["M"],
        info["A"].T @ info["A"],
        atol=1e-10, rtol=0
    )

    np.testing.assert_allclose(
        info["r"],
        info["A"].T @ info["c"],
        atol=1e-10, rtol=0
    )

def test_rank_deficiency():

    y = np.array([1.0, 0.0])
    v = np.array([0.3, 0.5])

    task = attractor_task(
        y, v, "north", GOAL
    )

    a, info = solve_multi_task_pbds(
        [task],
        return_info=True
    )

    print("Attractor-only rank:", info["rank"])
    print("Nullity:", info["nullity"])
    print("Minimum-norm solution:", a)

    assert info["rank"] == 1
    assert info["nullity"] == 1

    np.testing.assert_allclose(
        a, [0.0, 4.175],
        atol=1e-10, rtol=0
    )

    # Arbitrarily change the null-space component.
    eta = np.array([1.0, 0.0])

    a_new = a + 3.0 * eta

    task_acc1 = task["J"] @ a + task["b"]

    task_acc2 = task["J"] @ a_new + task["b"]

    np.testing.assert_allclose(
        task_acc1, task_acc2,
        atol=1e-10, rtol=0
    )

def test_single_task_regression():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    for chart in ["north", "south"]:

        # Regression 1: Trivial PBDS
        task = damping_task(
            y, v, chart,
            kd=0.0
        )

        a_new = solve_multi_task_pbds(
            [task]
        )

        a_old = solve_trivial_pbds(
            y, v, chart
        )

        np.testing.assert_allclose(
            a_new, a_old,
            atol=1e-10, rtol=0
        )

        # Regression 2:
        # General weighted single-task PBDS
        task = damping_task(
            y, v, chart,
            kd=2.0
        )

        task["W"] = np.diag(
            [1.0, 2.0, 4.0]
        )

        a_new = solve_multi_task_pbds(
            [task]
        )

        a_old = solve_single_task_pbds(
            y, v, chart,
            task["a_des"],
            W=task["W"]
        )

        np.testing.assert_allclose(
            a_new, a_old,
            atol=1e-10, rtol=0
        )

    print("Single-task regression passed.")

if __name__ == "__main__":
    # test_composite_derivatives()
    # test_initial_multi_pbds()
    # test_rank_deficiency()
    test_single_task_regression()

