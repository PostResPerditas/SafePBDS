import numpy as np

from sphere import (
    jacobian_chart_to_sphere,
    curvature_acceleration
)


def solve_trivial_pbds(y, v, chart):
    """
    Solve the acceleration-level least-squares
    problem of Trivial PBDS.

    min_a 0.5 * ||J @ a + b||²
    """

    # First-order task mapping
    J = jacobian_chart_to_sphere(y, chart)

    # Second-order task mapping
    b = curvature_acceleration(y, v, chart)

    # Desired task-space acceleration
    a_des = np.zeros(3)

    # Construct the normal equation
    M = J.T @ J

    rhs = J.T @ (a_des - b)

    # Solve M @ a = rhs
    a = np.linalg.solve(M, rhs)

    return a

def solve_trivial_pbds_lstsq(y, v, chart):

    J = jacobian_chart_to_sphere(y, chart)

    b = curvature_acceleration(y, v, chart)

    a_des = np.zeros(3)

    a, residuals, rank, singular_values = (
        np.linalg.lstsq(
            J,
            a_des - b,
            rcond=None
        )
    )

    if rank < J.shape[1]:
        raise ValueError("Rank-deficient Jacobian")

    return a

def make_pbds_acceleration(chart):
    """
    Create an acceleration function for a fixed chart.

    Returns
    -------
    acceleration_func : callable
        Function with signature (t, y, v) -> a
    """

    def acceleration_func(t, y, v):

        a = solve_trivial_pbds(y, v, chart)

        return a

    return acceleration_func

def solve_single_task_pbds(y, v, chart, a_des):
    """
    Solve:
        min_a 0.5 * ||J @ a + b - a_des||²

    a_des: desired task-space coordinate acceleration
           shape (3,)
    """

    a_des = np.asarray(a_des, dtype=float)

    J = jacobian_chart_to_sphere(y, chart)

    b = curvature_acceleration(y, v, chart)

    M = J.T @ J

    rhs = J.T @ (a_des - b)

    a = np.linalg.solve(M, rhs)

    return a
