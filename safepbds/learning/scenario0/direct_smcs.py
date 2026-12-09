import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere
)

from geometry import metric

from dynamics import proper_acceleration


def geodesic_potential(y, chart, goal):

    x = chart_to_sphere(y, chart)

    z = np.clip(x @ goal, -1.0, 1.0)

    theta = np.arccos(z)

    return 0.5 * theta**2


def geodesic_potential_gradient(y, chart, goal):

    x = chart_to_sphere(y, chart)

    J = jacobian_chart_to_sphere(y, chart)

    z = np.clip(x @ goal, -1.0, 1.0)

    tangent = goal - z * x

    sin_theta = np.linalg.norm(tangent)

    theta = np.arctan2(sin_theta, z)

    if sin_theta < 1e-12:

        if z < 0:
            raise ValueError("Antipodal goal singularity")

        # lim(theta / sin(theta)) = 1
        scale = 1.0

    else:
        scale = theta / sin_theta

    grad_y = -scale * (J.T @ goal)

    return grad_y

def nominal_smcs_control(y, v, chart, goal, kd=4.0):

    g = metric(y)

    dPhi = geodesic_potential_gradient(
        y, chart, goal
    )

    attraction = -np.linalg.solve(g, dPhi)

    damping = -kd * v

    tau_nom = attraction + damping

    return tau_nom


def nominal_smcs_acceleration(
    t, y, v, chart, goal, kd=4.0
):

    # Geodesic drift
    drift = proper_acceleration(t, y, v)

    # Nominal covariant control
    tau_nom = nominal_smcs_control(
        y, v, chart, goal, kd
    )

    # Full coordinate acceleration
    a_nom = drift + tau_nom

    return a_nom
