import numpy as np

from safety_geometry import safety_kinematics

from dynamics import proper_acceleration

from direct_smcs import nominal_smcs_acceleration


def ecbf_constraint(
    y, v, chart, center, radius,
    kappa1=1.0,
    kappa2=2.0
):
    """
    Coordinate acceleration constraint:

        p.T @ a >= rhs
    """

    data = safety_kinematics(
        y, v, chart, center, radius
    )

    h0 = data["h0"]
    h_dot = data["h_dot"]
    b_h = data["b_h"]

    p = data["grad"]

    rhs = (
        -b_h
        -kappa2 * h_dot
        -kappa1 * h0
    )

    data["p"] = p
    data["rhs"] = float(rhs)

    return data

def project_to_safe_halfspace(a_nom, p, rhs):

    a_nom = np.asarray(a_nom, dtype=float)
    p = np.asarray(p, dtype=float)

    # Positive gap means constraint violation.
    gap = rhs - p @ a_nom

    # Case 1: already feasible.
    if gap <= 0.0:

        return a_nom.copy()

    # Case 2: correction required.
    denominator = p @ p

    if denominator <= 1e-24:
        raise RuntimeError(
            "Degenerate or infeasible ECBF constraint"
        )

    multiplier = gap / denominator

    a_safe = a_nom + multiplier * p

    return a_safe

def compute_safe_acceleration(
    t, y, v, chart,
    goal, center, radius,
    kd=4.0,
    kappa1=1.0,
    kappa2=2.0,
    return_info=False
):

    # 1. Nominal coordinate acceleration.
    a_nom = nominal_smcs_acceleration(
        t, y, v, chart, goal, kd
    )

    # 2. ECBF constraint.
    data = ecbf_constraint(
        y, v, chart, center, radius,
        kappa1, kappa2
    )

    p = data["p"]
    rhs = data["rhs"]

    # 3. Safety filtering.
    a_safe = project_to_safe_halfspace(
        a_nom, p, rhs
    )

    if not return_info:
        return a_safe

    # 4. Diagnostic quantities.
    h_ddot_nom = (
        data["b_h"] + p @ a_nom
    )

    h_ddot_safe = (
        data["b_h"] + p @ a_safe
    )

    data.update({
        "a_nom": a_nom,
        "a_safe": a_safe,
        "active": bool(p @ a_nom < rhs),
        "h_ddot_nom": h_ddot_nom,
        "h_ddot_safe": h_ddot_safe,
        "nominal_margin": float(p @ a_nom - rhs),
        "safe_margin": float(p @ a_safe - rhs),
        "correction_norm":
            np.linalg.norm(a_safe - a_nom)
    })

    return a_safe, data

def ecbf_smcs_constraint(
    t, y, v, chart, center, radius,
    kappa1=1.0,
    kappa2=2.0
):

    data = ecbf_constraint(
        y, v, chart, center, radius,
        kappa1, kappa2
    )

    drift = proper_acceleration(t, y, v)

    p = data["p"]

    rhs_tau = data["rhs"] - p @ drift

    data["drift"] = drift

    data["rhs_tau"] = float(rhs_tau)

    return data
