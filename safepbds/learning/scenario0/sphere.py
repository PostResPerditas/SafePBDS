import numpy as np


def chart_sign(chart):
    """Return the sign of the stereographic chart."""
    if chart == "north":
        return 1.0
    elif chart == "south":
        return -1.0
    else:
        raise ValueError("Unknown chart")
    
def sphere_to_chart(x, chart):
    """
    Stereographic projection.
    Parameters
    ----------
    x : ndarray, shape (3,)
        Point on the unit sphere.
    chart : str
        "north" or "south".
    Returns
    -------
    y : ndarray, shape (2,)
        Local coordinates.
    """
    x = np.asarray(x, dtype=float)
    s = chart_sign(chart)

    # Check whether x belongs to S^2.
    if x.shape != (3,) or not np.isclose(
        x @ x, 1.0, atol=1e-10, rtol=0
    ):
        raise ValueError("x must belong to S^2")

    denominator = 1.0 - s * x[2]

    # Avoid the singular point of the chart.
    if denominator <= 1e-12:
        raise ValueError("Too close to projection pole")

    y = x[:2] / denominator

    return y

def chart_to_sphere(y, chart):
    """
    Inverse stereographic projection.
    Parameters
    ----------
    y : ndarray, shape (2,)
        Local coordinates.
    chart : str
        "north" or "south".
    Returns
    -------
    x : ndarray, shape (3,)
        Point on the unit sphere.
    """
    y = np.asarray(y, dtype=float)
    s = chart_sign(chart)

    r2 = y @ y
    denominator = 1.0 + r2

    x = np.array([
        2.0 * y[0] / denominator,
        2.0 * y[1] / denominator,
        s * (r2 - 1.0) / denominator
    ])

    return x

def jacobian_sphere_to_chart(x, chart):
    """
    Jacobian of the stereographic projection.
    Returns
    -------
    J : ndarray, shape (2, 3)
    """
    x = np.asarray(x, dtype=float)
    s = chart_sign(chart)

    # Validate the input.
    sphere_to_chart(x, chart)

    d = 1.0 - s * x[2]

    J = np.array([
        [1.0 / d, 0.0, s * x[0] / d**2],
        [0.0, 1.0 / d, s * x[1] / d**2]
    ])

    return J

def jacobian_chart_to_sphere(y, chart):
    y = np.asarray(y, dtype=float)
    s = chart_sign(chart)

    D = 1.0 + y @ y

    J_xy = (
        2.0 * np.eye(2) / D
        - 4.0 * np.outer(y, y) / D**2
    )

    J_z = 4.0 * s * y / D**2

    J = np.vstack([J_xy, J_z])

    return J

def hessian_chart_to_sphere(y, chart):
    """
    Hessian of inverse stereographic projection.

    H[alpha, i, j] =
        d²f_alpha / (dy_i dy_j)

    Returns
    -------
    H : ndarray, shape (3, 2, 2)
    """

    y = np.asarray(y, dtype=float)
    s = chart_sign(chart)

    D = 1.0 + y @ y
    I = np.eye(2)

    H = np.zeros((3, 2, 2))

    # Hessians of f_1 and f_2
    for alpha in range(2):
        for i in range(2):
            for j in range(2):

                H[alpha, i, j] = (
                    -4.0 / D**2
                    * (
                        I[alpha, i] * y[j]
                        + I[alpha, j] * y[i]
                        + I[i, j] * y[alpha]
                    )
                    + 16.0 / D**3
                    * y[alpha] * y[i] * y[j]
                )

    # Hessian of f_3
    for i in range(2):
        for j in range(2):

            H[2, i, j] = (
                4.0 * s / D**2 * I[i, j]
                - 16.0 * s / D**3 * y[i] * y[j]
            )

    return H

def jacobian_dot_chart_to_sphere(y, v, chart):
    """
    Time derivative of the Jacobian.

    J_dot[alpha, i] =
        sum_j H[alpha, i, j] * v[j]

    Returns
    -------
    J_dot : ndarray, shape (3, 2)
    """

    H = hessian_chart_to_sphere(y, chart)

    J_dot = np.zeros((3, 2))

    for alpha in range(3):
        for i in range(2):
            for j in range(2):

                J_dot[alpha, i] += (
                    H[alpha, i, j] * v[j]
                )

    return J_dot

def jacobian_dot_chart_to_sphere_np(y, v, chart):

    H = hessian_chart_to_sphere(y, chart)

    return np.einsum("aij,j->ai", H, v)

def curvature_acceleration(y, v, chart):
    """
    Compute the embedding acceleration term J_dot @ v.
    """

    J_dot = jacobian_dot_chart_to_sphere(
        y, v, chart
    )

    b = J_dot @ v

    return b

def curvature_acceleration_direct(y, v, chart):

    H = hessian_chart_to_sphere(y, chart)

    b = np.einsum("aij,i,j->a", H, v, v)

    return b
