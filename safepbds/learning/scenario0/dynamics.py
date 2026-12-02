import numpy as np
from geometry import christoffel_symbols

def flat_acceleration(t, y, v):
    """
    Flat dynamics without external input.

    Parameters
    ----------
    t : float
        Current time.
    y : ndarray, shape (2,)
        Local coordinates.
    v : ndarray, shape (2,)
        Local coordinate velocity.

    Returns
    -------
    a : ndarray, shape (2,)
        Local coordinate acceleration.
    """
    return np.zeros_like(v)

def state_derivative(t, z, acceleration_func):
    """
    Convert second-order dynamics into
    a first-order state equation.

    z = [y1, y2, v1, v2]
    dz = [v1, v2, a1, a2]
    """

    y = z[:2]
    v = z[2:]

    a = acceleration_func(t, y, v)

    dz = np.concatenate([v, a])

    return dz

def proper_acceleration(t, y, v):
    """
    Geodesic acceleration in local coordinates.
    a^k = -sum_ij Gamma^k_ij * v^i * v^j
    """

    Gamma = christoffel_symbols(y)

    a = np.zeros(2)

    for k in range(2):
        for i in range(2):
            for j in range(2):

                a[k] -= (
                    Gamma[k, i, j]
                    * v[i]
                    * v[j]
                )

    return a

def proper_acceleration_np(t, y, v):

    Gamma = christoffel_symbols(y)

    a = -np.einsum(
        "kij,i,j->k",
        Gamma, v, v
    )

    return a
