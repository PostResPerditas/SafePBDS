import numpy as np


def rk4_step(F, t, z, dt):
    """
    Perform one classical RK4 integration step.
    Parameters
    ----------
    F : callable
        State derivative function F(t, z).
    t : float
        Current time.
    z : ndarray
        Current state.
    dt : float
        Time step.

    Returns
    -------
    z_next : ndarray
        State at t + dt.
    """

    k1 = F(t, z)

    k2 = F(
        t + 0.5 * dt,
        z + 0.5 * dt * k1
    )

    k3 = F(
        t + 0.5 * dt,
        z + 0.5 * dt * k2
    )

    k4 = F(
        t + dt,
        z + dt * k3
    )

    z_next = z + dt / 6.0 * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )

    return z_next

def integrate(F, z0, t_end, dt):
    """
    Integrate an ODE from t=0 to t=t_end.
    Returns
    -------
    times : ndarray, shape (N+1,)
    states : ndarray, shape (N+1, state_dim)
    """

    if dt <= 0 or t_end <= 0:
        raise ValueError("Invalid integration interval")

    n_steps = int(round(t_end / dt))

    if not np.isclose(n_steps * dt, t_end):
        raise ValueError("t_end must be a multiple of dt")

    times = np.arange(n_steps + 1) * dt

    states = np.zeros(
        (n_steps + 1, len(z0))
    )

    states[0] = z0

    # !!! todo tensorize this loop
    for i in range(n_steps):

        states[i + 1] = rk4_step(
            F,
            times[i],
            states[i],
            dt
        )

    return times, states
