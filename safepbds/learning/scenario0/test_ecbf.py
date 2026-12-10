import numpy as np

from safety_geometry import (
    safety_value,
    pullback_safety_value,
    pullback_safety_derivatives,
    safety_kinematics,
    safety_drift_from_mapping
)

from direct_smcs import (
    nominal_smcs_control
)

from ecbf import (
    ecbf_constraint,
    ecbf_smcs_constraint,
    project_to_safe_halfspace,
    compute_safe_acceleration
)


CENTER = np.array([0.3, 0.5, 0.1])
CENTER /= np.linalg.norm(CENTER)

GOAL = np.array([-0.5, 0.8, -0.3])
GOAL /= np.linalg.norm(GOAL)

RADIUS = 0.5

def test_obstacle_geometry():

    # Construct a unit tangent direction at CENTER.
    e = np.array([0.0, 0.0, 1.0])

    e -= (CENTER @ e) * CENTER

    e /= np.linalg.norm(e)

    def point_at_angle(theta):

        return (
            np.cos(theta) * CENTER
            + np.sin(theta) * e
        )

    x_inside = point_at_angle(0.2)

    x_boundary = point_at_angle(RADIUS)

    x_outside = point_at_angle(0.8)

    h_inside = safety_value(
        x_inside, CENTER, RADIUS
    )

    h_boundary = safety_value(
        x_boundary, CENTER, RADIUS
    )

    h_outside = safety_value(
        x_outside, CENTER, RADIUS
    )

    print("Inside:", h_inside)
    print("Boundary:", h_boundary)
    print("Outside:", h_outside)

    assert h_inside < 0.0

    assert abs(h_boundary) < 1e-10

    assert h_outside > 0.0

def test_safety_derivatives():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    eps = 1e-6

    for chart in ["north", "south"]:

        grad, Hess = pullback_safety_derivatives(
            y, chart, CENTER
        )

        grad_num = np.zeros(2)

        Hess_num = np.zeros((2, 2))

        for j in range(2):

            delta = np.zeros(2)
            delta[j] = eps

            hp = pullback_safety_value(
                y + delta, chart, CENTER, RADIUS
            )

            hm = pullback_safety_value(
                y - delta, chart, CENTER, RADIUS
            )

            grad_num[j] = (
                hp - hm
            ) / (2.0 * eps)

            gp, _ = pullback_safety_derivatives(
                y + delta, chart, CENTER
            )

            gm, _ = pullback_safety_derivatives(
                y - delta, chart, CENTER
            )

            Hess_num[:, j] = (
                gp - gm
            ) / (2.0 * eps)

        grad_error = np.max(
            np.abs(grad - grad_num)
        )

        Hess_error = np.max(
            np.abs(Hess - Hess_num)
        )

        print(chart, "Gradient error:", grad_error)
        print(chart, "Hessian error:", Hess_error)

        assert grad_error < 1e-8

        assert Hess_error < 1e-8

        # Verify both second-order calculations.
        b1 = v @ Hess @ v

        b2 = safety_drift_from_mapping(
            y, v, chart, CENTER
        )

        np.testing.assert_allclose(
            b1, b2,
            atol=1e-10,
            rtol=0
        )

def test_safety_time_derivatives():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])
    a = np.array([-0.2, 0.4])

    eps = 1e-4

    for chart in ["north", "south"]:

        data = safety_kinematics(
            y, v, chart, CENTER, RADIUS
        )

        h_dot = data["h_dot"]

        h_ddot = (
            data["b_h"] + data["grad"] @ a
        )

        def h_at_time(t):

            yt = (
                y + t * v + 0.5 * t**2 * a
            )

            return pullback_safety_value(
                yt, chart, CENTER, RADIUS
            )

        hp = h_at_time(eps)
        hm = h_at_time(-eps)
        h0 = h_at_time(0.0)

        h_dot_num = (
            hp - hm
        ) / (2.0 * eps)

        h_ddot_num = (
            hp - 2.0 * h0 + hm
        ) / eps**2

        print(chart, "h_dot:", h_dot, h_dot_num)
        print(chart, "h_ddot:", h_ddot, h_ddot_num)

        np.testing.assert_allclose(
            h_dot, h_dot_num,
            atol=1e-6, rtol=0
        )

        np.testing.assert_allclose(
            h_ddot, h_ddot_num,
            atol=1e-6, rtol=0
        )

def test_initial_ecbf():

    y = np.array([1.0, 0.0])

    v = np.array([0.2, 0.3])

    a_safe, info = compute_safe_acceleration(
        0.0, y, v, "north",
        GOAL, CENTER, RADIUS,
        return_info=True
    )

    print("h0:", info["h0"])
    print("h_dot:", info["h_dot"])
    print("b_h:", info["b_h"])
    print("Constraint p:", info["p"])
    print("Constraint rhs:", info["rhs"])
    print("Nominal acceleration:", info["a_nom"])
    print("Safe acceleration:", a_safe)
    print("Nominal margin:", info["nominal_margin"])
    print("Safe margin:", info["safe_margin"])

    # Initial ECBF admissible set.
    assert info["h0"] >= 0.0

    assert (
        info["h_dot"] + info["h0"]
    ) >= 0.0

    # Nominal input violates the constraint.
    assert info["nominal_margin"] < 0.0

    # Filtered input satisfies the constraint.
    assert info["safe_margin"] >= -1e-10

    np.testing.assert_allclose(
        a_safe,
        [-1.69862217, 0.33069443],
        atol=1e-7,
        rtol=0
    )

    # A known feasible input should not be modified.
    a_test = a_safe + info["p"]

    a_filtered = project_to_safe_halfspace(
        a_test, info["p"], info["rhs"]
    )

    np.testing.assert_allclose(
        a_filtered, a_test,
        atol=1e-10, rtol=0
    )

def test_smcs_equivalence():

    y = np.array([1.0, 0.0])

    for chart in ["north", "south"]:

        if chart == "north":
            v = np.array([0.2, 0.3])
        else:
            v = np.array([-0.2, 0.3])

        # Method 1: coordinate acceleration.
        a_safe = compute_safe_acceleration(
            0.0, y, v, chart,
            GOAL, CENTER, RADIUS
        )

        # Method 2: covariant SMCS control.
        data = ecbf_smcs_constraint(
            0.0, y, v, chart,
            CENTER, RADIUS
        )

        tau_nom = nominal_smcs_control(
            y, v, chart, GOAL
        )

        tau_safe = project_to_safe_halfspace(
            tau_nom,
            data["p"],
            data["rhs_tau"]
        )

        # Recover coordinate acceleration.
        a_reconstructed = (
            tau_safe + data["drift"]
        )

        print(chart, "Coordinate method:", a_safe)
        print(chart, "SMCS method:", a_reconstructed)

        np.testing.assert_allclose(
            a_safe, a_reconstructed,
            atol=1e-10,
            rtol=0
        )


if __name__ == "__main__":

    # test_obstacle_geometry()

    # test_safety_derivatives()

    # test_safety_time_derivatives()

    test_initial_ecbf()

    # test_smcs_equivalence()
