import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    hessian_chart_to_sphere,
    curvature_acceleration
)


def distance_map(x, goal):
    """
    h_d: R^3 -> R

    Return shape: (1,)
    """
    e = x - goal

    return np.array([np.linalg.norm(e)])


def distance_jacobian(x, goal):
    """
    J_h: shape (1, 3)
    """
    e = x - goal
    d = np.linalg.norm(e)

    if d <= 1e-12:
        raise ValueError("Distance map is singular at goal")

    J = (e / d).reshape(1, 3)

    return J


def distance_hessian(x, goal):
    """
    H_h: shape (3, 3)
    """
    e = x - goal
    d = np.linalg.norm(e)

    if d <= 1e-12:
        raise ValueError("Distance map is singular at goal")

    H = (
        np.eye(3) / d
        - np.outer(e, e) / d**3
    )

    return H

def composite_distance_hessian(y, chart, goal):
    """
    Hessian of F = h_d o f_s.

    Return shape: (2, 2)
    """

    x = chart_to_sphere(y, chart)

    J_f = jacobian_chart_to_sphere(
        y, chart
    )

    H_f = hessian_chart_to_sphere(
        y, chart
    )

    J_h = distance_jacobian(x, goal)

    H_h = distance_hessian(x, goal)

    # First part of the composite Hessian
    H1 = J_f.T @ H_h @ J_f

    # Second part
    H2 = np.zeros((2, 2))

    for alpha in range(3):

        H2 += (
            J_h[0, alpha] * H_f[alpha]
        )

    return H1 + H2

def distance_task_kinematics(y, v, chart, goal):
    """
    Compute the position, velocity,
    Jacobian and second-order term
    of the composite distance task.
    """

    # Parent manifold quantities
    x = chart_to_sphere(y, chart)

    J_f = jacobian_chart_to_sphere(
        y, chart
    )

    u = J_f @ v

    b_f = curvature_acceleration(
        y, v, chart
    )

    # Leaf task quantities
    d = distance_map(x, goal)

    J_h = distance_jacobian(x, goal)

    H_h = distance_hessian(x, goal)

    # Composite Jacobian
    J = J_h @ J_f

    # Task velocity
    dot_d = J @ v

    # Two sources of second-order terms
    b1 = np.array([u @ H_h @ u])

    b2 = J_h @ b_f

    b = b1 + b2

    return {
        "x": d,
        "u": dot_d,
        "J": J,
        "b": b,
        "b1": b1,
        "b2": b2
    }
