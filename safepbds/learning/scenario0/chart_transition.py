import numpy as np


def choose_chart(x, current=None, hysteresis=0.0):
    """
    Select the better-conditioned stereographic chart.
    hysteresis=0 reproduces the official hemisphere rule.
    """
    if not 0.0 <= hysteresis < 1.0:
        raise ValueError("Invalid hysteresis")

    z = float(x[2])

    if current is None or hysteresis == 0.0:
        return "south" if z >= 0.0 else "north"

    if current == "north" and z > hysteresis:
        return "south"

    if current == "south" and z < -hysteresis:
        return "north"

    return current


def transition_map(y):

    y = np.asarray(y, dtype=float)

    D = y @ y

    if D <= 1e-24:
        raise ValueError("Outside chart overlap")

    return y / D


def transition_jacobian(y):

    D = y @ y

    if D <= 1e-24:
        raise ValueError("Outside chart overlap")

    J = (
        np.eye(2) / D
        - 2.0 * np.outer(y, y) / D**2
    )

    return J


def transition_drift(y, v):

    D = y @ y

    if D <= 1e-24:
        raise ValueError("Outside chart overlap")

    eta = y @ v

    b = (
        -4.0 * eta * v / D**2
        -2.0 * (v @ v) * y / D**2
        +8.0 * eta**2 * y / D**3
    )

    return b

def convert_chart_state(
    y, v, old_chart, new_chart,
    a=None
):

    if old_chart == new_chart:

        if a is None:
            return y.copy(), v.copy()

        return y.copy(), v.copy(), a.copy()

    y_new = transition_map(y)

    J = transition_jacobian(y)

    v_new = J @ v

    if a is None:
        return y_new, v_new

    b = transition_drift(y, v)

    a_new = J @ a + b

    return y_new, v_new, a_new
