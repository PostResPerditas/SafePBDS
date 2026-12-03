import numpy as np


def potential(x, goal, kp):

    error = x - goal

    return 0.5 * kp * (error @ error)


def potential_gradient(x, goal, kp):
    """
    Coordinate components of dPhi_x.

    Returns
    -------
    dPhi : ndarray, shape (3,)
    """

    return kp * (x - goal)


def attractor_acceleration(x, goal, kp):

    dPhi = potential_gradient(
        x, goal, kp
    )

    G = np.eye(3)

    a_des = -np.linalg.solve(G, dPhi)

    return a_des

def dissipative_force(x, u, kd, G):
    """
    F_D = -kd * G(x) @ u

    F_D represents covector components.
    """

    return -kd * (G @ u)


def euclidean_task_acceleration(x, u, goal, kp, kd):

    G = np.eye(3)

    dPhi = potential_gradient(
        x, goal, kp
    )

    F_D = dissipative_force(
        x, u, kd, G
    )

    a_des = np.linalg.solve(
        G,
        F_D - dPhi
    )

    return a_des
