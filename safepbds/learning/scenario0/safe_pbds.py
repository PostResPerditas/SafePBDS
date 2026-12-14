import numpy as np

from itertools import combinations

from multi_pbds import (
    build_autonomous_tasks,
    assemble_normal_equation
)

from ecbf import ecbf_constraint

from bcbf import bcbf_constraint

from safety_pullback import (
    chart_safety_task,
    distance_safety_task
)

from qp_backend import solve_osqp

def project_weighted_halfspace(
    a0, M, p, rhs,
    tol=1e-10
):
    """
    min 0.5 * (a - a0).T @ M @ (a - a0)
    s.t. p.T @ a >= rhs
    """

    a0 = np.asarray(a0, dtype=float)
    M = np.asarray(M, dtype=float)
    p = np.asarray(p, dtype=float)

    # Already feasible.
    gap = float(rhs - p @ a0)

    if gap <= tol:
        return a0.copy()

    # Compute M^{-1} p without explicit inversion.
    direction = np.linalg.solve(M, p)

    denominator = p @ direction

    if denominator <= 1e-24:
        raise RuntimeError(
            "Degenerate or infeasible constraint"
        )

    multiplier = gap / denominator

    a_safe = a0 + multiplier * direction

    return a_safe

def solve_safe_qp(M, r, A, b, tol=1e-9):
    """
    Solve a small strictly convex QP:

        min 0.5 * a.T @ M @ a - r.T @ a
        s.t. A @ a >= b

    Method:
        enumerate linearly independent active sets.

    M must be positive definite.
    """

    M = np.asarray(M, dtype=float)
    r = np.asarray(r, dtype=float).reshape(-1)

    n = len(r)

    A = np.asarray(A, dtype=float).reshape(-1, n)
    b = np.asarray(b, dtype=float).reshape(-1)

    if A.shape[0] != len(b):
        raise ValueError("Invalid constraint dimensions")

    if not np.allclose(M, M.T):
        raise ValueError("M must be symmetric")

    # Verify strict positive definiteness.
    np.linalg.cholesky(M)

    # Unconstrained PBDS solution.
    a0 = np.linalg.solve(M, r)

    k = A.shape[0]

    best_a = None
    best_lambda = None
    best_cost = np.inf
    best_active_set = None

    # At most n independent active constraints.
    for size in range(min(n, k) + 1):

        for indices in combinations(range(k), size):

            if size == 0:

                a = a0.copy()

                lam = np.zeros(k)

            else:

                ids = list(indices)

                AI = A[ids]
                bI = b[ids]

                # Skip dependent active rows.
                if np.linalg.matrix_rank(AI) < size:
                    continue

                # Z = M^{-1} A_I^T
                Z = np.linalg.solve(M, AI.T)

                # Schur complement
                S = AI @ Z

                try:

                    lam_I = np.linalg.solve(
                        S,
                        bI - AI @ a0
                    )

                except np.linalg.LinAlgError:

                    continue

                # Dual feasibility.
                if np.any(lam_I < -tol):
                    continue

                a = a0 + Z @ lam_I

                lam = np.zeros(k)
                lam[ids] = lam_I

            # Primal feasibility.
            margin = A @ a - b

            if np.any(margin < -tol):
                continue

            # Equivalent PBDS correction cost.
            da = a - a0

            cost = 0.5 * da @ M @ da

            if cost < best_cost:

                best_cost = cost
                best_a = a
                best_lambda = lam
                best_active_set = indices

    if best_a is None:

        raise RuntimeError(
            "No feasible QP solution found"
        )

    # KKT diagnostics.
    margin = A @ best_a - b

    stationarity = (
        M @ best_a
        - r
        - A.T @ best_lambda
    )

    complementarity = (
        best_lambda * margin
    )

    info = {
        "a0": a0,
        "M": M,
        "r": r,
        "A": A,
        "b": b,
        "lambda": best_lambda,
        "active_set": best_active_set,
        "margin": margin,
        "stationarity_error":
            np.linalg.norm(stationarity),
        "complementarity_error":
            np.linalg.norm(complementarity),
        "correction_cost": best_cost
    }

    return best_a, info

def assemble_safety_constraints(
    y, v, chart, center, radius,
    safety_modes=("ecbf",),
    ecbf_gains=(1.0, 2.0),
    safety_chart=None
):

    rows = []
    rhs = []
    diagnostics = {}

    kappa1, kappa2 = ecbf_gains

    for mode in safety_modes:

        # Independent scalar distance task.
        if mode in (
            "distance_ecbf",
            "distance_bcbf"
        ):

            task_mode = (
                "ecbf"
                if mode == "distance_ecbf"
                else "bcbf"
            )

            A_i, b_i, data = (
                distance_safety_task(
                    y, v, chart,
                    center, radius,
                    mode=task_mode,
                    kappa1=kappa1,
                    kappa2=kappa2
                )
            )

        # Independent safety chart.
        elif safety_chart is not None:

            A_i, b_i, data = chart_safety_task(
                y, v, chart, safety_chart,
                center, radius,
                mode=mode,
                kappa1=kappa1,
                kappa2=kappa2
            )

        # Original direct ECBF.
        elif mode == "ecbf":

            data = ecbf_constraint(
                y, v, chart,
                center, radius,
                kappa1=kappa1,
                kappa2=kappa2
            )

            A_i = data["p"].reshape(1, -1)

            b_i = np.array([data["rhs"]])

        # Original direct BCBF.
        elif mode in (
            "bcbf_round",
            "bcbf_flat"
        ):

            metric_mode = (
                "round"
                if mode == "bcbf_round"
                else "flat"
            )

            data = bcbf_constraint(
                y, v, chart,
                center, radius,
                mode=metric_mode
            )

            A_i = data["p_B"].reshape(1, -1)

            b_i = np.array([data["rhs"]])

        else:

            raise ValueError(
                f"Unknown safety mode: {mode}"
            )

        rows.append(A_i)
        rhs.append(b_i)

        diagnostics[mode] = data

    if not rows:

        A = np.empty((0, len(y)))

        b = np.empty(0)

    else:

        A = np.vstack(rows)

        b = np.concatenate(rhs)

    return A, b, diagnostics

def compute_safe_pbds_acceleration(
    y, v, chart,
    goal, center, radius,
    safety_modes=("ecbf",),
    return_info=False,
    ecbf_gains=(1.0, 2.0),
    safety_chart=None,
    backend="active_set"
):

    # 1. Construct behavior tasks.
    tasks = build_autonomous_tasks(
        y, v, chart, goal,
        kp=2.0, kd=4.0,
        w_attr=1.0,
        w_damp=1.0
    )

    # 2. Construct original PBDS objective.
    M, r = assemble_normal_equation(
        tasks
    )

    # 3. Construct hard safety constraints.
    A, b, safety_data = (
        assemble_safety_constraints(
            y, v, chart,
            center, radius,
            safety_modes=safety_modes,
            ecbf_gains=ecbf_gains,
            safety_chart=safety_chart
        )
    )

    # 4. Solve joint constrained QP.
    if backend == "active_set":

        a, info = solve_safe_qp(
            M, r, A, b
        )

    elif backend == "osqp":

        a, info = solve_osqp(
            M, r, A, b
        )

    else:

        raise ValueError(
            f"Unknown QP backend: {backend}"
        )

    if not return_info:
        return a

    # 5. Record diagnostics.
    a0 = info["a0"]

    info.update({
        "tasks": tasks,
        "safety_data": safety_data,
        "a_safe": a,
        "nominal_margin": A @ a0 - b,
        "correction_norm":
            np.linalg.norm(a - a0)
    })

    return a, info

