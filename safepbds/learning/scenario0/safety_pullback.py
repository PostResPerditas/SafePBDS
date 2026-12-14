import numpy as np

from chart_transition import (
    transition_map,
    transition_jacobian,
    transition_drift
)

from ecbf import ecbf_constraint

from bcbf import bcbf_constraint

from safe_velocity import half_sontag

from safety_geometry import safety_kinematics


def pullback_linear_constraints(
    A_task, b_task, J, drift
):
    """
    Task constraint:
        A_task @ a_task >= b_task

    Acceleration relationship:
        a_task = J @ a + drift
    """

    J = np.asarray(J, dtype=float)

    m, n = J.shape

    A_task = np.asarray(
        A_task, dtype=float
    ).reshape(-1, m)

    b_task = np.asarray(
        b_task, dtype=float
    ).reshape(-1)

    drift = np.asarray(
        drift, dtype=float
    ).reshape(m)

    if len(b_task) != A_task.shape[0]:
        raise ValueError("Invalid constraint dimensions")

    A_root = A_task @ J

    b_root = b_task - A_task @ drift

    return A_root, b_root

def chart_safety_task(
    y, v, root_chart, task_chart,
    center, radius,
    mode="ecbf",
    kappa1=1.0, kappa2=2.0
):

    # 1. Full map from configuration chart
    #    to the independent safety chart.
    if root_chart == task_chart:

        p_task = y.copy()

        J = np.eye(2)

        drift = np.zeros(2)

    else:

        p_task = transition_map(y)

        J = transition_jacobian(y)

        drift = transition_drift(y, v)

    u_task = J @ v

    # 2. Construct safety constraint in task chart.
    if mode == "ecbf":

        data = ecbf_constraint(
            p_task, u_task, task_chart,
            center, radius,
            kappa1, kappa2
        )

        A_task = data["p"].reshape(1, -1)

    elif mode in ("bcbf_round", "bcbf_flat"):

        metric_mode = (
            "round"
            if mode == "bcbf_round"
            else "flat"
        )

        data = bcbf_constraint(
            p_task, u_task, task_chart,
            center, radius,
            mode=metric_mode
        )

        A_task = data["p_B"].reshape(1, -1)

    else:
        raise ValueError("Unknown safety mode")

    b_task = np.array([data["rhs"]])

    # 3. Pull back to configuration acceleration.
    A_root, b_root = pullback_linear_constraints(
        A_task, b_task, J, drift
    )

    return A_root, b_root, data

def distance_safety_task(
    y, v, chart, center, radius,
    mode="ecbf",
    kappa1=1.0, kappa2=2.0,
    epsilon=1.0,
    delta=0.1,
    alpha_gain=1.0
):

    # 1. Full distance-map kinematics.
    geom = safety_kinematics(
        y, v, chart, center, radius
    )

    h0 = geom["h0"]

    d = h0 + radius

    J = geom["grad"].reshape(1, -1)

    drift = np.array([geom["b_h"]])

    u = float((J @ v)[0])

    # 2. Construct task-space CBF.
    if mode == "ecbf":

        A_task = np.array([[1.0]])

        b_task = np.array([
            -kappa2 * u - kappa1 * h0
        ])

        data = {
            "h0": h0,
            "distance": d,
            "distance_velocity": u
        }

    elif mode == "bcbf":

        A_HS = alpha_gain * h0

        rho = np.hypot(A_HS, 1.0)

        lam = half_sontag(A_HS, 1.0)

        mu = lam + delta

        dmu = -alpha_gain * lam / rho

        e = u - mu

        h_B = h0 - 0.5 * epsilon * e**2

        p_B = -epsilon * e

        drift_B = u + epsilon * e * dmu * u

        A_task = np.array([[p_B]])

        b_task = np.array([
            -alpha_gain * h_B - drift_B
        ])

        data = {
            "h0": h0,
            "h_B": h_B,
            "distance": d,
            "distance_velocity": u,
            "safe_distance_velocity": mu
        }

    else:

        raise ValueError("Unknown distance CBF")

    # 3. Pull back scalar constraint to R^2.
    A_root, b_root = pullback_linear_constraints(
        A_task, b_task, J, drift
    )

    return A_root, b_root, data
