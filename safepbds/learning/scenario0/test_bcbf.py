import numpy as np

from main_scenario1 import CENTER, GOAL, RADIUS

from safe_velocity import (
    half_sontag,
    safe_velocity_kinematics
)

from bcbf import (
    bcbf_constraint,
    bcbf_smcs_constraint,
    bcbf_derivative_coordinate,
    bcbf_derivative_covariant,
    bcbf_derivative_affine,
    compute_bcbf_safe_acceleration
)

from direct_smcs import nominal_smcs_control

from ecbf import project_to_safe_halfspace

def test_half_sontag():

    for A in [-2.0, -0.5, 0.0, 0.5, 2.0]:

        for B in [0.1, 1.0, 3.0]:

            lam = half_sontag(A, B)

            margin = A + lam * B

            expected = (
                A + np.hypot(A, B)
            ) / 2.0

            assert margin > 0.0

            np.testing.assert_allclose(
                margin, expected,
                atol=1e-12,
                rtol=0
            )

    print("Half-Sontag tests passed.")

def test_safe_velocity_jacobian():

    y = np.array([0.4, -0.7])

    eps = 1e-6

    for chart in ["north", "south"]:

        for mode in ["round", "flat"]:

            def evaluate(y_test):

                return safe_velocity_kinematics(
                    y_test, chart,
                    CENTER, RADIUS,
                    mode=mode
                )

            data = evaluate(y)

            D = data["D_kappa"]

            D_num = np.zeros((2, 2))

            for j in range(2):

                delta = np.zeros(2)
                delta[j] = eps

                kp = evaluate(
                    y + delta
                )["kappa"]

                km = evaluate(
                    y - delta
                )["kappa"]

                D_num[:, j] = (
                    kp - km
                ) / (2.0 * eps)

            error = np.max(
                np.abs(D - D_num)
            )

            print(chart, mode, "D_kappa error:", error)

            assert error < 1e-8

            assert data["velocity_margin"] > 0.0

def test_bcbf_time_derivative():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])
    a = np.array([-0.2, 0.4])

    eps = 1e-6

    for chart in ["north", "south"]:

        for mode in ["round", "flat"]:

            def evaluate(yy, vv):

                return bcbf_constraint(
                    yy, vv, chart,
                    CENTER, RADIUS,
                    mode=mode
                )

            data = evaluate(y, v)

            d1 = bcbf_derivative_coordinate(
                data, v, a
            )

            d2 = bcbf_derivative_covariant(
                data, v, a
            )

            d3 = bcbf_derivative_affine(
                data, a
            )

            # Construct a local test trajectory.
            def h_at_time(t):

                yt = y + t*v + 0.5*t**2*a

                vt = v + t*a

                return evaluate(
                    yt, vt
                )["h_B"]

            d4 = (
                h_at_time(eps)
                - h_at_time(-eps)
            ) / (2.0 * eps)

            print(chart, mode)
            print("Coordinate:", d1)
            print("Covariant:", d2)
            print("Affine:", d3)
            print("Finite difference:", d4)

            np.testing.assert_allclose(
                [d1, d3],
                [d2, d2],
                atol=1e-10, rtol=0
            )

            np.testing.assert_allclose(
                d2, d4,
                atol=1e-8, rtol=0
            )

def test_initial_bcbf():

    y = np.array([1.0, 0.0])
    v = np.array([0.2, 0.3])

    expected = {
        "round": [-1.70444201, 0.59600914],
        "flat": [-1.68075351, 0.65483735]
    }

    for mode in ["round", "flat"]:

        a_safe, data = (
            compute_bcbf_safe_acceleration(
                0.0, y, v, "north",
                GOAL, CENTER, RADIUS,
                mode=mode,
                return_info=True
            )
        )

        print(mode)
        print("kappa:", data["kappa"])
        print("D_kappa:\n", data["D_kappa"])
        print("h_B:", data["h_B"])
        print("p_B:", data["p_B"])
        print("rhs:", data["rhs"])
        print("a_safe:", a_safe)

        assert data["h_B"] > 0.0

        assert data["safe_margin"] >= -1e-10

        np.testing.assert_allclose(
            a_safe, expected[mode],
            atol=1e-7, rtol=0
        )

        # Compare SMCS-input formulation.
        smcs = bcbf_smcs_constraint(
            0.0, y, v, "north",
            CENTER, RADIUS,
            mode=mode
        )

        tau_nom = nominal_smcs_control(
            y, v, "north", GOAL
        )

        tau_safe = project_to_safe_halfspace(
            tau_nom,
            smcs["p_B"],
            smcs["rhs_tau"]
        )

        a_reconstructed = (
            tau_safe + smcs["drift"]
        )

        np.testing.assert_allclose(
            a_safe, a_reconstructed,
            atol=1e-10, rtol=0
        )

def test_zero_velocity_error():

    y = np.array([0.4, -0.7])

    for mode in ["round", "flat"]:

        velocity_data = safe_velocity_kinematics(
            y, "north",
            CENTER, RADIUS,
            mode=mode
        )

        # Actual velocity equals safe velocity.
        v = velocity_data["kappa"].copy()

        data = bcbf_constraint(
            y, v, "north",
            CENTER, RADIUS,
            mode=mode
        )

        np.testing.assert_allclose(
            data["p_B"],
            np.zeros(2),
            atol=1e-12, rtol=0
        )

        assert data["rhs"] < 0.0

        # The nominal acceleration should remain feasible.
        a_nom = np.array([1.0, -2.0])

        a_safe = project_to_safe_halfspace(
            a_nom,
            data["p_B"],
            data["rhs"]
        )

        np.testing.assert_allclose(
            a_safe, a_nom,
            atol=1e-12, rtol=0
        )

if __name__ == "__main__":

    # test_half_sontag()

    # test_safe_velocity_jacobian()

    # test_bcbf_time_derivative()

    # test_initial_bcbf()

    test_zero_velocity_error()

