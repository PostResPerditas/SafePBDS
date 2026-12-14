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

from safety_pullback import (
    chart_safety_task,
    distance_safety_task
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

if __name__ == "__main__":

    test_chart_transition()
    test_nonidentity_safety_pullback()
    test_scalar_safety_task()
