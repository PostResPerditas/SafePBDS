import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    hessian_chart_to_sphere,
    curvature_acceleration
)


def safety_value(x, center, radius):
    """
    h0(x) = geodesic_distance(x, center) - radius

    x, center: unit vectors, shape (3,)
    """

    z = np.clip(x @ center, -1.0, 1.0)

    return float(np.arccos(z) - radius)


def safety_gradient(x, center):
    """
    Ordinary gradient of the ambient extension.

    Return shape: (3,)
    """

    z = x @ center

    delta = 1.0 - z**2

    if delta <= 1e-12:
        raise ValueError(
            "Geodesic distance derivative is singular"
        )

    grad = -center / np.sqrt(delta)

    return grad


def safety_hessian(x, center):
    """
    Ordinary Hessian of the ambient extension.

    Return shape: (3, 3)
    """

    z = x @ center

    delta = 1.0 - z**2

    if delta <= 1e-12:
        raise ValueError(
            "Geodesic distance Hessian is singular"
        )

    H = (
        -z / delta**1.5
        * np.outer(center, center)
    )

    return H

def pullback_safety_value(y, chart, center, radius):

    x = chart_to_sphere(y, chart)

    return safety_value(x, center, radius)


def pullback_safety_derivatives(y, chart, center):

    x = chart_to_sphere(y, chart)

    J = jacobian_chart_to_sphere(y, chart)

    H_f = hessian_chart_to_sphere(y, chart)

    grad_x = safety_gradient(x, center)

    Hess_x = safety_hessian(x, center)

    # First-order pullback
    grad_y = J.T @ grad_x

    # Second-order pullback: first part
    H1 = J.T @ Hess_x @ J

    # Second-order pullback: second part
    H2 = np.zeros((2, 2))

    for alpha in range(3):

        H2 += grad_x[alpha] * H_f[alpha]

    Hess_y = H1 + H2

    return grad_y, Hess_y

def safety_kinematics(y, v, chart, center, radius):

    h0 = pullback_safety_value(
        y, chart, center, radius
    )

    grad_y, Hess_y = pullback_safety_derivatives(
        y, chart, center
    )

    # First time derivative
    h_dot = float(grad_y @ v)

    # Second-order mapping term
    b_h = float(v @ Hess_y @ v)

    return {
        "h0": h0,
        "h_dot": h_dot,
        "grad": grad_y,
        "Hess": Hess_y,
        "b_h": b_h
    }

def safety_drift_from_mapping(y, v, chart, center):

    x = chart_to_sphere(y, chart)

    J = jacobian_chart_to_sphere(y, chart)

    u = J @ v

    b_f = curvature_acceleration(
        y, v, chart
    )

    grad_x = safety_gradient(x, center)

    Hess_x = safety_hessian(x, center)

    b1 = u @ Hess_x @ u

    b2 = grad_x @ b_f

    return float(b1 + b2)
