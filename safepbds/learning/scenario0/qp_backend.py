import numpy as np


def solve_osqp(M, r, A, b, tol=1e-9):

    # Lazy imports:
    # allow the original active-set solver to run
    # even without OSQP installed.
    import osqp
    from scipy import sparse

    M = np.asarray(M, dtype=float)
    r = np.asarray(r, dtype=float).reshape(-1)

    n = len(r)

    A = np.asarray(
        A, dtype=float
    ).reshape(-1, n)

    b = np.asarray(
        b, dtype=float
    ).reshape(-1)

    if M.shape != (n, n):
        raise ValueError("Invalid M shape")

    if A.shape[0] != len(b):
        raise ValueError("Invalid constraints")

    if not np.allclose(M, M.T):
        raise ValueError("M must be symmetric")

    # Retain our existing SPD assumption.
    M = 0.5 * (M + M.T)

    np.linalg.cholesky(M)

    a0 = np.linalg.solve(M, r)

    problem = osqp.OSQP()

    settings = {
        "verbose": False,
        "eps_abs": tol,
        "eps_rel": tol,
        "max_iter": 10000
    }

    major = int(osqp.__version__.split(".")[0])

    if major >= 1:
        settings["polishing"] = True
    else:
        settings["polish"] = True

    problem.setup(
        P=sparse.csc_matrix(np.triu(M)),
        q=-r,
        A=sparse.csc_matrix(A),
        l=b,
        u=np.full(len(b), np.inf),
        **settings
    )

    result = problem.solve()

    # Strict status check.
    if result.info.status.lower() != "solved":

        raise RuntimeError(
            f"OSQP failed: {result.info.status}"
        )

    a = np.asarray(result.x)

    # Lower-bound constraint multipliers.
    lam = -np.asarray(result.y)

    margin = A @ a - b

    stationarity = (
        M @ a - r - A.T @ lam
    )

    complementarity = lam * margin

    if not np.all(np.isfinite(a)):
        raise RuntimeError("Non-finite QP solution")

    if np.any(margin < -1e-7):
        raise RuntimeError("Unsafe QP residual")

    if np.any(lam < -1e-7):
        raise RuntimeError("Invalid dual solution")

    if np.linalg.norm(stationarity) > (
        1e-7 * (1.0 + np.linalg.norm(r))
    ):
        raise RuntimeError("Large stationarity error")

    da = a - a0

    info = {
        "a0": a0,
        "M": M,
        "r": r,
        "A": A,
        "b": b,
        "lambda": lam,
        "margin": margin,
        "active_set": tuple(
            np.flatnonzero(margin <= 1e-7)
        ),
        "stationarity_error":
            np.linalg.norm(stationarity),
        "complementarity_error":
            np.linalg.norm(complementarity),
        "correction_cost":
            float(0.5 * da @ M @ da),
        "solver_status":
            result.info.status,
        "iterations":
            result.info.iter,
        "backend": "osqp"
    }

    return a, info

def append_acceleration_bounds(
    A, b, a_min, a_max
):

    a_min = np.asarray(a_min, dtype=float)
    a_max = np.asarray(a_max, dtype=float)

    if a_min.shape != a_max.shape:
        raise ValueError("Invalid bounds")

    if np.any(a_min > a_max):
        raise ValueError("Invalid bound interval")

    n = len(a_min)

    I = np.eye(n)

    A_new = np.vstack([
        np.asarray(A).reshape(-1, n),
        I,
        -I
    ])

    b_new = np.concatenate([
        np.asarray(b).reshape(-1),
        a_min,
        -a_max
    ])

    return A_new, b_new

