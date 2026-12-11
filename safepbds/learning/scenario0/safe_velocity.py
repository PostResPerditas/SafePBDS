import numpy as np

from geometry import (
    metric,
    metric_derivative,
    christoffel_symbols
)

from safety_geometry import (
    pullback_safety_value,
    pullback_safety_derivatives
)


def safety_metric(y, mode="round"):

    if mode == "round":
        return metric(y)

    elif mode == "flat":
        return np.eye(2)

    else:
        raise ValueError("Unknown safety metric")


def safety_metric_derivative(y, mode="round"):

    if mode == "round":
        return metric_derivative(y)

    elif mode == "flat":
        return np.zeros((2, 2, 2))

    else:
        raise ValueError("Unknown safety metric")


def safety_christoffel(y, mode="round"):

    if mode == "round":
        return christoffel_symbols(y)

    elif mode == "flat":
        return np.zeros((2, 2, 2))

    else:
        raise ValueError("Unknown safety metric")

def half_sontag(A, B):

    if B < 0.0:
        raise ValueError("B must be nonnegative")

    if B == 0.0:
        return 0.0

    rho = np.hypot(A, B)

    if A >= 0.0:

        # Numerically stable equivalent expression
        lam = B / (2.0 * (rho + A))

    else:

        lam = (rho - A) / (2.0 * B)

    return float(lam)

def safe_velocity_kinematics(
    y, chart, center, radius,
    mode="round",
    delta=0.1,
    alpha_gain=1.0
):
    """
    Compute the safe velocity field and its Jacobian.

    Assumption:
        nominal velocity field xi(y) = 0
    """

    if delta <= 0.0 or alpha_gain <= 0.0:
        raise ValueError("Invalid BCBF gains")

    # 1. Position barrier and derivatives.
    h0 = pullback_safety_value(
        y, chart, center, radius
    )

    p, Q = pullback_safety_derivatives(
        y, chart, center
    )

    # 2. Safety metric.
    G = safety_metric(y, mode)

    dG = safety_metric_derivative(
        y, mode
    )

    # 3. Riemannian gradient.
    R = np.linalg.solve(G, p)

    # 4. Jacobian of the Riemannian gradient.
    DR = np.zeros((2, 2))

    for j in range(2):

        DR[:, j] = np.linalg.solve(
            G,
            Q[:, j] - dG[j] @ R
        )

    # 5. Half-Sontag input scalars.
    A = alpha_gain * h0

    B = float(p @ R)

    if B <= 1e-12:
        raise RuntimeError(
            "Degenerate safety gradient"
        )

    # 6. Derivatives of A and B.
    dA = alpha_gain * p

    dB = Q.T @ R + DR.T @ p

    # 7. Half-Sontag coefficient.
    rho = np.hypot(A, B)

    lam = half_sontag(A, B)

    # 8. Gradient of lambda(y).
    dlam = lam / rho * (
        -dA + A / B * dB
    )

    # 9. Safe velocity field.
    kappa = (lam + delta) * R

    # 10. Jacobian of the safe velocity field.
    D_kappa = (
        np.outer(R, dlam)
        + (lam + delta) * DR
    )

    # 11. First-order safety margin.
    velocity_margin = (
        p @ kappa + alpha_gain * h0
    )

    return {
        "h0": h0,
        "p": p,
        "Q": Q,
        "G": G,
        "dG": dG,
        "R": R,
        "DR": DR,
        "A_HS": A,
        "B_HS": B,
        "lambda_HS": lam,
        "d_lambda": dlam,
        "kappa": kappa,
        "D_kappa": D_kappa,
        "velocity_margin": float(velocity_margin)
    }
