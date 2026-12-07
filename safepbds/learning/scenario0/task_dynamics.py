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

def behavior_metric(x, mode="euclidean", beta=0.5):

    if mode == "euclidean":

        G = np.eye(3)

    elif mode == "anisotropic":

        G = np.diag([1.0, 2.0, 4.0])

    elif mode == "conformal":

        G = np.exp(
            2.0 * beta * x[2]
        ) * np.eye(3)

    else:
        raise ValueError("Unknown metric mode")

    return G

def task_connection_term(
    x, u, mode="euclidean", beta=0.5
):

    if mode in ["euclidean", "anisotropic"]:

        return np.zeros(3)

    elif mode == "conformal":

        e3 = np.array([0.0, 0.0, 1.0])

        C = (
            2.0 * beta * u[2] * u
            - beta * (u @ u) * e3
        )

        return C

    else:
        raise ValueError("Unknown metric mode")

def task_acceleration(
    x, u, goal, kp, kd,
    mode="euclidean",
    beta=0.5
):

    # 1. Behavior metric.
    G = behavior_metric(
        x, mode, beta
    )

    # 2. Potential differential.
    dPhi = potential_gradient(
        x, goal, kp
    )

    # 3. Dissipative covector.
    F_D = dissipative_force(
        x, u, kd, G
    )

    # 4. Covariant acceleration components.
    a_cov = np.linalg.solve(
        G, F_D - dPhi
    )

    # 5. Connection correction.
    C = task_connection_term(
        x, u, mode, beta
    )

    # 6. Desired coordinate acceleration.
    a_des = a_cov - C

    return a_des
