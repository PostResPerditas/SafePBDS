"""
S^3 (3-sphere) Riemannian geometry utilities.

Provides metric tensor, inverse metric, Christoffel symbols, and geodesic
distance for S^3 in stereographic chart coordinates. Mirrors the S^2 utilities
in sphere_double_integrator.py but for the 3-sphere (quaternion manifold).

The metric is conformal: g_ij = lambda^2 * delta_ij, lambda = 2/(1+||y||^2),
where y in R^3 are stereographic coordinates.

Also provides conversions between unit quaternions (R^4 embedding of S^3) and
stereographic chart coordinates (R^3), wrapping the general S^n functions in
math_utils.py.
"""

import torch
from safepbds.utils.math_utils import (
    compute_rnplus1_embedding_of_rn_pole_chart,
    compute_rn_pole_chart_of_rnplus1_embedding,
)


# ============================================================================
# S^3 Riemannian geometry in stereographic coordinates
# ============================================================================


def s3_metric_tensor_torch(y: torch.Tensor) -> torch.Tensor:
    """Metric tensor g_ij = lambda^2 * I_3 for S^3 stereographic coordinates.

    Args:
        y: Stereographic chart coordinates (3,).

    Returns:
        (3, 3) metric tensor.
    """
    y = y.flatten()
    r2 = torch.dot(y, y)
    lam = 2.0 / (1.0 + r2)
    return (lam**2) * torch.eye(3, dtype=y.dtype)


def s3_inverse_metric_torch(y: torch.Tensor) -> torch.Tensor:
    """Inverse metric g^{ij} = (1/lambda^2) * I_3.

    Args:
        y: Stereographic chart coordinates (3,).

    Returns:
        (3, 3) inverse metric tensor.
    """
    y = y.flatten()
    r2 = torch.dot(y, y)
    lam = 2.0 / (1.0 + r2)
    return (1.0 / lam**2) * torch.eye(3, dtype=y.dtype)


def s3_christoffel_torch(y: torch.Tensor) -> torch.Tensor:
    """
    Christoffel symbols Gamma^k_{ij} for the conformal metric g = lambda^2 * I_3.

    Gamma^k_{ij} = (1/lambda)(delta_{ki} dlam_j + delta_{kj} dlam_i
                               - delta_{ij} dlam_k)

    This matches the paper formula:
        -2/(1+||y||^2) * (y_i d_{jk} + y_j d_{ik} - y_k d_{ij})

    Args:
        y: Stereographic chart coordinates (3,).

    Returns:
        (3, 3, 3) tensor where result[k, i, j] = Gamma^k_{ij}.
    """
    y = y.flatten()
    r2 = torch.dot(y, y)
    lam = 2.0 / (1.0 + r2)
    # Partial derivative of lambda: d(lambda)/d(y_i) = -lambda^2 * y_i
    dlam = -(lam**2) * y

    Gamma = torch.zeros(3, 3, 3, dtype=y.dtype)
    for k in range(3):
        for i in range(3):
            for j in range(3):
                term1 = float(k == i) * dlam[j]
                term2 = float(k == j) * dlam[i]
                term3 = float(i == j) * dlam[k]
                Gamma[k, i, j] = (1.0 / lam) * (term1 + term2 - term3)
    return Gamma


# ============================================================================
# Geodesic distance on S^3
# ============================================================================


def s3_geodesic_distance_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Geodesic distance between two unit quaternions on S^3.

    d(q1, q2) = 2 * arccos(|q1 . q2|)

    The absolute value handles the double cover: q and -q represent the same
    rotation in SO(3), but are antipodal on S^3. The factor of 2 gives the
    actual geodesic distance on the unit 3-sphere (diameter pi).

    Args:
        q1: Unit quaternion (4,) in wxyz format.
        q2: Unit quaternion (4,) in wxyz format.

    Returns:
        Scalar geodesic distance.
    """
    q1_flat = q1.flatten()
    q2_flat = q2.flatten()
    dot = torch.dot(q1_flat, q2_flat)
    # Use absolute value for double cover, clamp for numerical safety
    dot_abs = torch.clamp(torch.abs(dot), 0.0, 1.0)
    return 2.0 * torch.acos(dot_abs)


# ============================================================================
# Stereographic chart <-> quaternion conversions
# ============================================================================


def quat_to_stereo(q: torch.Tensor, is_north_pole: bool = False) -> torch.Tensor:
    """Map a unit quaternion (R^4) to stereographic chart coordinates (R^3).

    Uses compute_rn_pole_chart_of_rnplus1_embedding from math_utils.

    Args:
        q: Unit quaternion (4,) in wxyz format.
        is_north_pole: If True, use north pole chart; otherwise south pole.

    Returns:
        Stereographic coordinates (3,).
    """
    return compute_rn_pole_chart_of_rnplus1_embedding(q.flatten(), is_north_pole)


def stereo_to_quat(y: torch.Tensor, is_north_pole: bool = False) -> torch.Tensor:
    """Map stereographic chart coordinates (R^3) to a unit quaternion (R^4).

    Uses compute_rnplus1_embedding_of_rn_pole_chart from math_utils.

    Args:
        y: Stereographic coordinates (3,).
        is_north_pole: If True, use north pole chart; otherwise south pole.

    Returns:
        Unit quaternion (4,) in wxyz format.
    """
    return compute_rnplus1_embedding_of_rn_pole_chart(y.flatten(), is_north_pole)
