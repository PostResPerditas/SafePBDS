import numpy as np

from safe_velocity import (
    safe_velocity_kinematics,
    safety_christoffel
)

from direct_smcs import nominal_smcs_acceleration

from dynamics import proper_acceleration

from ecbf import project_to_safe_halfspace


def connection_contraction(Gamma, w1, w2):
    """
    C^k = sum_ij Gamma^k_ij * w1^i * w2^j
    """

    return np.einsum(
        "kij,i,j->k",
        Gamma, w1, w2
    )

def bcbf_constraint(
    y, v, chart, center, radius,
    mode="round",
    epsilon=1.0,
    delta=0.1,
    alpha_gain=1.0
):
    """
    Coordinate acceleration constraint:

        p_B.T @ a >= rhs
    """

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    # 1. Safe velocity field.
    data = safe_velocity_kinematics(
        y, chart, center, radius,
        mode, delta, alpha_gain
    )

    h0 = data["h0"]
    p = data["p"]

    G = data["G"]

    kappa = data["kappa"]
    D_kappa = data["D_kappa"]

    # 2. Velocity error.
    e = v - kappa

    G_e = G @ e

    error_norm_sq = e @ G_e

    # 3. Lifted barrier function.
    h_B = h0 - 0.5 * epsilon * error_norm_sq

    # 4. Safety connection.
    Gamma = safety_christoffel(y, mode)

    C_vv = connection_contraction(
        Gamma, v, v
    )

    C_vk = connection_contraction(
        Gamma, v, kappa
    )

    # 5. Covariant derivative of safe velocity.
    cov_kappa = D_kappa @ v + C_vk

    # 6. Linear coefficient of coordinate acceleration.
    p_B = -epsilon * G_e

    # 7. Acceleration-independent part of h_dot.
    drift_B = (
        p @ v
        + epsilon * (G_e @ cov_kappa)
        - epsilon * (G_e @ C_vv)
    )

    # 8. Construct the half-space constraint.
    rhs = -alpha_gain * h_B - drift_B

    data.update({
        "epsilon": epsilon,
        "alpha_gain": alpha_gain,
        "e": e,
        "G_e": G_e,
        "error_norm_sq": float(error_norm_sq),
        "h_B": float(h_B),
        "Gamma": Gamma,
        "C_vv": C_vv,
        "C_vk": C_vk,
        "cov_kappa": cov_kappa,
        "p_B": p_B,
        "drift_B": float(drift_B),
        "rhs": float(rhs)
    })

    return data

def bcbf_derivative_coordinate(data, v, a):
    """
    Compute h_B_dot using ordinary derivatives.
    """

    p = data["p"]
    G = data["G"]
    dG = data["dG"]

    e = data["e"]
    D_kappa = data["D_kappa"]

    epsilon = data["epsilon"]

    # Ordinary velocity-error derivative.
    e_dot = a - D_kappa @ v

    # Time derivative of metric.
    G_dot = np.einsum(
        "mij,m->ij",
        dG, v
    )

    h_dot = (
        p @ v
        - epsilon * (e @ G @ e_dot)
        - 0.5 * epsilon * (e @ G_dot @ e)
    )

    return float(h_dot)


def bcbf_derivative_covariant(data, v, a):
    """
    Compute h_B_dot using covariant derivatives.
    """

    cov_v = a + data["C_vv"]

    cov_e = cov_v - data["cov_kappa"]

    h_dot = (
        data["p"] @ v
        - data["epsilon"] * (
            data["G_e"] @ cov_e
        )
    )

    return float(h_dot)

def bcbf_derivative_affine(data, a):

    return float(
        data["p_B"] @ a + data["drift_B"]
    )

def compute_bcbf_safe_acceleration(
    t, y, v, chart,
    goal, center, radius,
    kd=4.0,
    mode="round",
    epsilon=1.0,
    delta=0.1,
    alpha_gain=1.0,
    return_info=False
):

    # 1. Nominal coordinate acceleration.
    a_nom = nominal_smcs_acceleration(
        t, y, v, chart, goal, kd
    )

    # 2. BCBF constraint.
    data = bcbf_constraint(
        y, v, chart, center, radius,
        mode, epsilon, delta, alpha_gain
    )

    p_B = data["p_B"]
    rhs = data["rhs"]

    # 3. Safety filtering.
    a_safe = project_to_safe_halfspace(
        a_nom, p_B, rhs
    )

    if not return_info:
        return a_safe

    # 4. Diagnostic quantities.
    h_dot_nom = bcbf_derivative_affine(
        data, a_nom
    )

    h_dot_safe = bcbf_derivative_affine(
        data, a_safe
    )

    data.update({
        "a_nom": a_nom,
        "a_safe": a_safe,
        "h_B_dot_nom": h_dot_nom,
        "h_B_dot_safe": h_dot_safe,
        "nominal_margin":
            float(p_B @ a_nom - rhs),
        "safe_margin":
            float(p_B @ a_safe - rhs),
        "active":
            bool(p_B @ a_nom < rhs),
        "correction_norm":
            np.linalg.norm(a_safe - a_nom)
    })

    return a_safe, data

def bcbf_smcs_constraint(
    t, y, v, chart, center, radius,
    mode="round",
    epsilon=1.0,
    delta=0.1,
    alpha_gain=1.0
):

    data = bcbf_constraint(
        y, v, chart, center, radius,
        mode, epsilon, delta, alpha_gain
    )

    # Actual system drift:
    # gamma = -Gamma_g(v, v)
    drift = proper_acceleration(t, y, v)

    # a = tau + drift
    rhs_tau = (
        data["rhs"] - data["p_B"] @ drift
    )

    data["drift"] = drift
    data["rhs_tau"] = float(rhs_tau)

    return data
