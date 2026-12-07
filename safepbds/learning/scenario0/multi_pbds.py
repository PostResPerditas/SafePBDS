import numpy as np

from pbds_tasks import (
    attractor_task,
    damping_task
)


def assemble_normal_equation(tasks):

    if not tasks:
        raise ValueError("Empty task list")

    n = tasks[0]["J"].shape[1]

    M = np.zeros((n, n))

    r = np.zeros(n)

    for task in tasks:

        J = task["J"]
        W = task["W"]
        b = task["b"]
        a_des = task["a_des"]

        # Pullback matrix
        M_i = J.T @ W @ J

        # Pullback vector
        r_i = J.T @ W @ (a_des - b)

        M += M_i
        r += r_i

    return M, r

def weight_factor(W):
    """
    Construct S such that S.T @ S = W.
    W must be symmetric positive semidefinite.
    """

    if not np.allclose(W, W.T):
        raise ValueError("Weight must be symmetric")

    eigvals, eigvecs = np.linalg.eigh(W)

    tol = 1e-12 * max(
        1.0, np.max(np.abs(eigvals))
    )

    if np.any(eigvals < -tol):
        raise ValueError("Weight must be PSD")

    eigvals = np.maximum(eigvals, 0.0)

    S = (
        np.diag(np.sqrt(eigvals))
        @ eigvecs.T
    )

    return S


def assemble_weighted_system(tasks):

    A_list = []
    c_list = []

    for task in tasks:

        J = task["J"]
        W = task["W"]
        b = task["b"]
        a_des = task["a_des"]

        S = weight_factor(W)

        A_i = S @ J
        c_i = S @ (a_des - b)

        A_list.append(A_i)
        c_list.append(c_i)

    A = np.vstack(A_list)
    c = np.concatenate(c_list)

    return A, c

def solve_multi_task_pbds(
    tasks,
    method="lstsq",
    return_info=False
):

    M, r = assemble_normal_equation(tasks)

    A, c = assemble_weighted_system(tasks)

    n = A.shape[1]

    # SVD-based least-squares solution
    a_ls, _, rank, singular_values = (
        np.linalg.lstsq(
            A, c, rcond=None
        )
    )

    if method == "normal":

        if rank < n:
            raise ValueError(
                "Rank-deficient task system"
            )

        a = np.linalg.solve(M, r)

    elif method == "lstsq":

        a = a_ls

    else:

        raise ValueError("Unknown solver method")

    if not return_info:
        return a

    residual = A @ a - c

    info = {
        "M": M,
        "r": r,
        "A": A,
        "c": c,
        "rank": rank,
        "nullity": n - rank,
        "singular_values": singular_values,
        "optimality_error":
            np.linalg.norm(A.T @ residual),
        "loss":
            0.5 * (residual @ residual)
    }

    return a, info

def build_autonomous_tasks(
    y, v, chart, goal,
    kp=2.0, kd=4.0,
    w_attr=1.0,
    w_damp=1.0
):

    tasks = []

    if w_attr < 0 or w_damp < 0:
        raise ValueError("Negative task weight")

    if w_attr > 0:

        task = attractor_task(
            y, v, chart, goal,
            kp=kp,
            weight=w_attr
        )

        tasks.append(task)

    if w_damp > 0:

        task = damping_task(
            y, v, chart,
            kd=kd,
            weight=w_damp
        )

        tasks.append(task)

    if not tasks:
        raise ValueError("No active tasks")

    return tasks


def make_multi_pbds_acceleration(
    chart, goal,
    kp=2.0, kd=4.0,
    w_attr=1.0,
    w_damp=1.0
):

    goal = np.asarray(goal, dtype=float)

    goal = goal / np.linalg.norm(goal)

    def acceleration_func(t, y, v):

        tasks = build_autonomous_tasks(
            y, v, chart, goal,
            kp=kp,
            kd=kd,
            w_attr=w_attr,
            w_damp=w_damp
        )

        a = solve_multi_task_pbds(tasks)

        return a

    return acceleration_func
