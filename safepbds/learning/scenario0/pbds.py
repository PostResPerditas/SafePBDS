import numpy as np

from sphere import (
    jacobian_chart_to_sphere,
    curvature_acceleration
)

from sphere import chart_to_sphere

from task_dynamics import (
    euclidean_task_acceleration,
    behavior_metric,
    task_acceleration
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

def solve_single_task_pbds(
    y, v, chart, a_des, W=None
):

    J = jacobian_chart_to_sphere(
        y, chart
    )

    b = curvature_acceleration(
        y, v, chart
    )

    if W is None:
        W = np.eye(J.shape[0])

    M = J.T @ W @ J

    rhs = J.T @ W @ (a_des - b)

    a = np.linalg.solve(M, rhs)

    return a

def make_autonomous_pbds(
    chart, goal,
    kp=2.0, kd=2.0,
    metric_mode="euclidean",
    weight_mode="identity",
    beta=0.5
):

    goal = np.asarray(goal, dtype=float)

    def acceleration_func(t, y, v):

        # Task position.
        x = chart_to_sphere(y, chart)

        # Task velocity.
        J = jacobian_chart_to_sphere(
            y, chart
        )

        u = J @ v

        # Desired task acceleration.
        a_des = task_acceleration(
            x, u, goal, kp, kd,
            metric_mode, beta
        )

        # Independent optimization weight.
        if weight_mode == "identity":

            W = np.eye(3)

        elif weight_mode == "metric":

            W = behavior_metric(
                x, metric_mode, beta
            )

        else:
            raise ValueError("Unknown weight mode")

        # Pullback optimization.
        a = solve_single_task_pbds(
            y, v, chart, a_des, W
        )

        return a

    return acceleration_func
