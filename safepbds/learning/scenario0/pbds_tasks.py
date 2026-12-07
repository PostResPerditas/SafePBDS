import numpy as np

from sphere import (
    chart_to_sphere,
    jacobian_chart_to_sphere,
    curvature_acceleration
)

from task_maps import distance_task_kinematics


def attractor_task(y, v, chart, goal,
                   kp=2.0, weight=1.0):

    data = distance_task_kinematics(
        y, v, chart, goal
    )

    d = data["x"]

    G = np.eye(1)

    # Phi = 0.5 * kp * d^2
    dPhi = kp * d

    F_D = np.zeros(1)

    a_des = np.linalg.solve(
        G, F_D - dPhi
    )

    W = weight * np.eye(1)

    data.update({
        "name": "Attr",
        "G": G,
        "W": W,
        "a_des": a_des
    })

    return data

def damping_task(y, v, chart,
                 kd=4.0, weight=1.0):

    x = chart_to_sphere(y, chart)

    J = jacobian_chart_to_sphere(
        y, chart
    )

    u = J @ v

    b = curvature_acceleration(
        y, v, chart
    )

    G = np.eye(3)

    dPhi = np.zeros(3)

    F_D = -kd * (G @ u)

    a_des = np.linalg.solve(
        G, F_D - dPhi
    )

    W = weight * np.eye(3)

    return {
        "name": "Damp",
        "x": x,
        "u": u,
        "J": J,
        "b": b,
        "G": G,
        "W": W,
        "a_des": a_des
    }
