import numpy as np

from sphere import jacobian_chart_to_sphere


def metric_from_jacobian(y, chart):
    """
    Compute the induced Riemannian metric.

    g(y) = J_f(y).T @ J_f(y)

    Returns
    -------
    g : ndarray, shape (2, 2)
    """

    J = jacobian_chart_to_sphere(
        y, chart
    )

    g = J.T @ J

    return g

def metric(y):
    """
    Analytical metric of S^2
    in stereographic coordinates.
    """

    y = np.asarray(y, dtype=float)

    D = 1.0 + y @ y

    g = 4.0 / D**2 * np.eye(2)

    return g

def metric_derivative(y):
    """
    dg[m, i, j] = partial_m g_ij
    Returns
    -------
    dg : ndarray, shape (2, 2, 2)
    """

    y = np.asarray(y, dtype=float)

    D = 1.0 + y @ y

    dg = np.zeros((2, 2, 2))

    for m in range(2):

        dg[m] = (
            -16.0 * y[m] / D**3
            * np.eye(2)
        )

    return dg

def christoffel_symbols(y):
    """
    Compute the Levi-Civita connection.
    Gamma[k, i, j] = Gamma^k_ij
    Returns
    -------
    Gamma : ndarray, shape (2, 2, 2)
    """

    g = metric(y)

    g_inv = np.linalg.inv(g)

    dg = metric_derivative(y)

    Gamma = np.zeros((2, 2, 2))
    # !!! todo tensorize this loop
    for k in range(2):
        for i in range(2):
            for j in range(2):

                for ell in range(2):

                    Gamma[k, i, j] += (
                        0.5
                        * g_inv[k, ell]
                        * (
                            dg[i, ell, j]
                            + dg[j, ell, i]
                            - dg[ell, i, j]
                        )
                    )

    return Gamma

def christoffel_analytic(y):

    D = 1.0 + y @ y

    I = np.eye(2)

    Gamma = np.zeros((2, 2, 2))

    for k in range(2):
        for i in range(2):
            for j in range(2):

                Gamma[k, i, j] = (
                    -2.0 / D
                    * (
                        y[i] * I[k, j]
                        + y[j] * I[k, i]
                        - y[k] * I[i, j]
                    )
                )

    return Gamma
