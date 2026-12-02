import numpy as np

from sphere import (
    sphere_to_chart,
    chart_to_sphere,
    jacobian_sphere_to_chart,
    jacobian_chart_to_sphere,
    hessian_chart_to_sphere,
    jacobian_dot_chart_to_sphere,
    curvature_acceleration,
    curvature_acceleration_direct,
)

# test the stereographic projection and its inverse
# x = np.array([0.8, 0.0, 0.6])

# for chart in ["north", "south"]:

#     y = sphere_to_chart(x, chart)

#     x_reconstructed = chart_to_sphere(y, chart)

#     print(f"\n===== {chart} =====")
#     print("Original x:", x)
#     print("Local y:", y)
#     print("Reconstructed x:", x_reconstructed)
#     print("Norm of x:", np.linalg.norm(x_reconstructed))
#     print("Reconstruction error:",
#           np.linalg.norm(x - x_reconstructed))

def test_initial_state():

    x0 = np.array([1.0, 0.0, 0.0])
    dx0 = np.array([0.0, 0.5, 0.3])

    print("Tangent condition:", x0 @ dx0)

    for chart in ["north", "south"]:

        # Position mapping
        y0 = sphere_to_chart(x0, chart)

        # Velocity mapping
        J_phi = jacobian_sphere_to_chart(
            x0, chart
        )
        dy0 = J_phi @ dx0

        # Inverse velocity mapping
        J_f = jacobian_chart_to_sphere(
            y0, chart
        )
        dx0_reconstructed = J_f @ dy0

        print(f"\n===== {chart} =====")
        print("y0:\n", y0)
        print("J_phi:\n", J_phi)
        print("dy0:\n", dy0)
        print("J_f:\n", J_f)
        print("Reconstructed dx0:\n",
              dx0_reconstructed)

def numerical_jacobian(y, chart, eps=1e-6):

    J = np.zeros((3, 2))

    for i in range(2):

        delta = np.zeros(2)
        delta[i] = eps

        x_plus = chart_to_sphere(
            y + delta, chart
        )

        x_minus = chart_to_sphere(
            y - delta, chart
        )

        J[:, i] = (
            x_plus - x_minus
        ) / (2.0 * eps)

    return J

def test_jacobian():

    y = np.array([0.4, -0.7])

    for chart in ["north", "south"]:

        J_analytic = jacobian_chart_to_sphere(
            y, chart
        )

        J_numeric = numerical_jacobian(
            y, chart
        )

        error = np.max(
            np.abs(J_analytic - J_numeric)
        )

        print(f"\n===== {chart} =====")
        print("Analytic Jacobian:\n", J_analytic)
        print("Numerical Jacobian:\n", J_numeric)
        print("Maximum error:", error)

        assert error < 1e-8

def test_inverse_jacobian():

    y = np.array([0.4, -0.7])

    for chart in ["north", "south"]:

        x = chart_to_sphere(y, chart)

        J_phi = jacobian_sphere_to_chart(
            x, chart
        )

        J_f = jacobian_chart_to_sphere(
            y, chart
        )

        product = J_phi @ J_f

        print(f"\n===== {chart} =====")
        print("J_phi @ J_f:\n", product)

        assert np.allclose(
            product, np.eye(2), atol=1e-10
        )

def test_tangent_basis():

    y = np.array([0.4, -0.7])

    for chart in ["north", "south"]:

        x = chart_to_sphere(y, chart)

        J_f = jacobian_chart_to_sphere(
            y, chart
        )

        result = x @ J_f

        print(f"\n===== {chart} =====")
        print("x^T @ J_f:", result)

        assert np.allclose(
            result, np.zeros(2), atol=1e-10
        )

def test_hessian():

    y = np.array([0.4, -0.7])
    eps = 1e-6

    for chart in ["north", "south"]:

        H_analytic = hessian_chart_to_sphere(
            y, chart
        )

        H_numeric = np.zeros((3, 2, 2))

        for j in range(2):

            delta = np.zeros(2)
            delta[j] = eps

            J_plus = jacobian_chart_to_sphere(
                y + delta, chart
            )

            J_minus = jacobian_chart_to_sphere(
                y - delta, chart
            )

            H_numeric[:, :, j] = (
                J_plus - J_minus
            ) / (2.0 * eps)

        error = np.max(
            np.abs(H_analytic - H_numeric)
        )

        print(f"\n===== {chart} =====")
        print("Hessian error:", error)

        assert error < 1e-8

        # Symmetry of mixed partial derivatives
        assert np.allclose(
            H_analytic,
            H_analytic.swapaxes(1, 2),
            atol=1e-10,
            rtol=0
        )

def test_jacobian_dot():

    y = np.array([0.4, -0.7])
    v = np.array([0.3, 0.5])

    eps = 1e-6

    for chart in ["north", "south"]:

        J_dot_analytic = (
            jacobian_dot_chart_to_sphere(
                y, v, chart
            )
        )

        J_plus = jacobian_chart_to_sphere(
            y + eps * v, chart
        )

        J_minus = jacobian_chart_to_sphere(
            y - eps * v, chart
        )

        J_dot_numeric = (
            J_plus - J_minus
        ) / (2.0 * eps)

        error = np.max(
            np.abs(
                J_dot_analytic - J_dot_numeric
            )
        )

        print(chart, "J_dot error:", error)

        assert error < 1e-8

        b1 = curvature_acceleration(
            y, v, chart
        )

        b2 = curvature_acceleration_direct(
            y, v, chart
        )

        assert np.allclose(
            b1, b2, atol=1e-10, rtol=0
        )

if __name__ == "__main__":
    # test_initial_state()
    # test_jacobian()
    # test_inverse_jacobian()
    # test_tangent_basis()
    # test_hessian()
    test_jacobian_dot()
