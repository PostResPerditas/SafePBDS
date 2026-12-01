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
