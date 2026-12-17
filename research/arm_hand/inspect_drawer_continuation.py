import argparse
from pathlib import Path
import numpy as np

from .drawer_scene import ArmHandDrawerEnv
from .configuration_generator import (
    load_approach_goal,
    robot_joint_bounds
)
from .drawer_approach_geometry import (
    DrawerCollisionGeometry,
    SELF_CLEARANCE_MARGIN
)
from .drawer_approach_qp import solve_joint_qp
from .drawer_contact import (
    HandleDistanceTask,
    contact_pairs
)
from .run_drawer_route import (
    initialize,
    DEFAULT_DATA,
    RESEARCH
)


EXPERIMENT = "arm_hand/drawer/continuation"

ENV_TARGET = 0.003
ENV_MARGIN = 0.0024
SELF_MARGIN = SELF_CLEARANCE_MARGIN

ENV_CUTOFF = 0.012
SELF_CUTOFF = 0.005

POINT_TOL = 0.00025
CONTACT_TOL = 0.0005
PENETRATION = 0.003

TRUST_RADIUS = 0.05
REGULARIZATION = 1e-5
MAX_ITER = 25

def evaluate_state(geom, task, q, theta, target,
                   linearize=False):

    _, _, points, Jx, n, axial = task.evaluate(
        q, theta
    )

    task.check_region(n, axial)

    error = points - target

    J = Jx.reshape(-1, 23)

    # Update the complete robot-object geometry.
    geom.update(q, theta)

    env_min = ENV_CUTOFF
    env_pair = "outside cutoff"
    self_min = SELF_CUTOFF

    A, b = [], []

    candidates = [
        (pair, ENV_CUTOFF, ENV_TARGET, False)
        for pair in geom.pairs
    ]

    candidates.extend(
        (pair, SELF_CUTOFF, SELF_MARGIN, True)
        for pair in geom.self_contacts(SELF_CUTOFF)
    )

    for pair, cutoff, margin, is_self in candidates:

        d, seg = geom._distance(
            pair, cutoff, broadphase=True
        )

        if is_self:
            self_min = min(self_min, d)
        elif d < env_min:
            env_min = d
            env_pair = geom.pair_name(pair)

        if d >= cutoff:
            continue

        if linearize:

            if d <= 0.0:
                raise RuntimeError(
                    f"Nonpositive clearance: "
                    f"{geom.pair_name(pair)}, d={d}"
                )

            Jd = geom._gradient(pair, d, seg)

            A.append(Jd)

            # Small numerical buffer for local linearization.
            b.append(margin + 0.00005 - d)

    exact = np.array([
        geom.mj.mj_geomDistance(
            geom.m,
            geom.data,
            gid,
            task.hid,
            0.1,
            np.zeros(6)
        )
        for gid in task.gids
    ])

    return dict(
        error=error.ravel(),
        J=J,
        max_error=float(
            np.max(np.linalg.norm(error, axis=1))
        ),
        env_clearance=env_min,
        env_pair=env_pair,
        self_clearance=self_min,
        tip_distance=exact,
        A=np.asarray(A).reshape(-1, 23),
        b=np.asarray(b)
    )

def is_valid(state, env_margin=ENV_MARGIN,
             point_tol=POINT_TOL):

    return (
        (point_tol is None or state["max_error"] <= point_tol)
        and state["env_clearance"] >= env_margin
        and state["self_clearance"] >= SELF_MARGIN
        and np.min(state["tip_distance"]) >= -PENETRATION
        and np.max(state["tip_distance"]) <= CONTACT_TOL
    )

def solve_layer(
    geom,
    task,
    q_seed,
    theta,
    target,
    lo,
    hi,
    constrained=True,
    *,
    point_tol=POINT_TOL
):
    q = q_seed.copy()

    for iteration in range(MAX_ITER):

        state = evaluate_state(
            geom, task, q, theta, target,
            linearize=False
        )

        if constrained:

            if is_valid(state, env_margin=ENV_TARGET, point_tol=point_tol):
                return q, state

            state = evaluate_state(
                geom, task, q, theta, target,
                linearize=True
            )

        elif state["max_error"] <= POINT_TOL:
            return q, state

        J = state["J"]
        e = state["error"]

        H = (
            J.T @ J
            + REGULARIZATION * np.eye(23)
        )

        g = J.T @ e

        lb = np.maximum(
            lo - q, -TRUST_RADIUS
        )

        ub = np.minimum(
            hi - q, TRUST_RADIUS
        )

        if constrained:
            A = state["A"]
            b = state["b"]
        else:
            A = np.empty((0, 23))
            b = np.empty(0)

        dq = solve_joint_qp(
            H, g, A, b, lb, ub,
            backend="osqp"
        )

        q = q + dq

    raise RuntimeError(
        f"Local continuation did not converge "
        f"at theta={theta * 1000:.3f} mm"
    )

def check_edge(
    geom, task,
    qa, theta_a,
    qb, theta_b,
    pc, theta_c,
    env_margin=ENV_MARGIN,
    point_tol=CONTACT_TOL
):
    min_clearance, min_pair = ENV_CUTOFF, "outside cutoff"
    for s in (0.25, 0.5, 0.75, 1.0):

        q = (1.0 - s) * qa + s * qb

        theta = (
            (1.0 - s) * theta_a
            + s * theta_b
        )

        target = (
            pc + (theta - theta_c) * task.e
        )

        state = evaluate_state(
            geom, task, q, theta, target
        )
        if state["env_clearance"] < min_clearance:
            min_clearance, min_pair = state["env_clearance"], state["env_pair"]

        if not is_valid(
            state,
            env_margin=env_margin,
            point_tol=point_tol
        ):
            return False, min_clearance, min_pair

    return True, min_clearance, min_pair

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--candidate", type=int, default=0)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--step-mm", type=float, default=1.0)
    parser.add_argument("--nominal", action="store_true")

    args = parser.parse_args()

    if args.step_mm <= 0:
        parser.error("--step-mm must be positive")

    goal = load_approach_goal(
        args.data, args.candidate
    )

    contact_file = (
        RESEARCH
        / "results/arm_hand/drawer/manipulation"
        / f"contact_candidate_{args.candidate:02d}.npz"
    )

    with np.load(contact_file, allow_pickle=False) as data:

        if str(data["status"]) != "contact_established":
            raise RuntimeError("C2 must succeed first")

        if tuple(data["fingers"].tolist()) != goal["fingers"]:
            raise RuntimeError("Finger selection mismatch")

        q0 = data["q"][0].copy()
        qc = data["q"][-1].copy()

        theta0 = float(data["theta"][0])
        theta_c = float(data["theta"][-1])
        theta_g = float(data["theta_goal"])

    env = ArmHandDrawerEnv(
        available_fingers=goal["fingers"]
    )

    initialize(env, goal)

    # Inspection only. No physical simulation.
    env.set_drawer_for_inspection(theta0)

    geom = DrawerCollisionGeometry(
        env,
        margin=ENV_MARGIN,
        activation_distance=ENV_CUTOFF,
        exclude_pairs=contact_pairs(goal["fingers"])
    )

    lo, hi = robot_joint_bounds(env, margin=0.0)

    # Reconstruct the same local material points
    # from the initial, positive-gap C2 state.
    task = HandleDistanceTask(
        env, q0, goal["fingers"], geom.dadr
    )

    _, _, pc, _, _, _ = task.evaluate(qc, theta_c)

    pc = pc.copy()

    constrained = not args.nominal

    q = qc.copy()

    print("Measured C2 theta [mm]:", theta_c * 1000)

    initial = evaluate_state(
        geom, task, qc, theta_c, pc
    )

    print(
        "Measured C2 environment clearance [mm]:",
        initial["env_clearance"] * 1000
    )

    # Recover the configured clearance at fixed drawer position. Keep the
    # measured points in the objective while allowing motion along the handle.
    if constrained:

        try:
            q, _ = solve_layer(
                geom, task, qc, theta_c, pc,
                lo, hi, point_tol=None
            )

            recovery_ok, _, _ = check_edge(
                geom, task,
                qc, theta_c,
                q, theta_c,
                pc, theta_c,
                env_margin=0.0018,
                point_tol=None
            )

            if not recovery_ok:
                raise RuntimeError(
                    "Initial recovery edge rejected"
                )

        except RuntimeError as exc:
            print("Initial recovery failed:", exc)
            return

        # Continue from the recovered contact points with the usual tracking tolerance.
        recovered_points = task.evaluate(q, theta_c)[2]
        print("Recovery point shift [mm]:",
              1000 * np.max(np.linalg.norm(recovered_points - pc, axis=1)))
        pc = recovered_points
        state = evaluate_state(geom, task, q, theta_c, pc)
        print(
            "Recovered clearance [mm]:",
            state["env_clearance"] * 1000
        )

    else:
        state = initial

    n_steps = int(np.ceil(
        (theta_g - theta_c)
        / (args.step_mm * 0.001)
    ))

    theta_list = np.linspace(
        theta_c, theta_g, n_steps + 1
    )

    Q = [q.copy()]
    TH = [theta_c]
    metrics = [[
        state["max_error"],
        state["env_clearance"],
        state["self_clearance"]
    ]]

    valid = [is_valid(state)]
    minimum = (state["env_clearance"], state["env_pair"])

    status = "complete"

    for k, theta in enumerate(theta_list[1:], start=1):

        target = (
            pc + (theta - theta_c) * task.e
        )

        try:

            q_next, state = solve_layer(
                geom, task, q,
                theta, target, lo, hi,
                constrained=constrained
            )

            edge_ok, edge_clearance, edge_pair = check_edge(
                geom, task,
                q, TH[-1],
                q_next, theta,
                pc, theta_c
            )

            if constrained and not edge_ok:
                raise RuntimeError(
                    "Intermediate configuration rejected"
                )

        except RuntimeError as exc:

            status = "stopped: " + str(exc)
            break

        q = q_next

        Q.append(q.copy())
        TH.append(theta)

        metrics.append([
            state["max_error"],
            state["env_clearance"],
            state["self_clearance"]
        ])

        valid.append(is_valid(state) and edge_ok)
        if edge_clearance < minimum[0]:
            minimum = edge_clearance, edge_pair

        if k % 5 == 0 or k == n_steps:

            print(
                f"theta={1000 * theta:.2f} mm, "
                f"error={1000 * state['max_error']:.3f} mm, "
                f"env={1000 * state['env_clearance']:.3f} mm, "
                f"self={1000 * state['self_clearance']:.3f} mm, "
                f"valid={valid[-1]}"
            )

    Q = np.asarray(Q)
    TH = np.asarray(TH)
    metrics = np.asarray(metrics)
    valid = np.asarray(valid)

    mode = (
        "nominal"
        if args.nominal
        else "constrained_buffered"
    )

    out = RESEARCH / "results" / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)

    file = out / (
        f"{mode}_candidate_{args.candidate:02d}.npz"
    )

    np.savez_compressed(
        file,
        q=Q,
        theta=TH,
        metrics=metrics,
        valid=valid,
        q_contact=qc,
        theta_contact=theta_c,
        reference_points=pc,
        planning_clearance=ENV_TARGET,
        acceptance_clearance=ENV_MARGIN,
        min_clearance=minimum[0],
        min_clearance_pair=minimum[1],
        reference_accepted=np.array(status == "complete" and np.all(valid)),
        status=np.array(status)
    )

    print("status:", status)
    print("Final theta [mm]:", TH[-1] * 1000)
    print("All sampled states/edges valid:", np.all(valid))
    print(f"Minimum sampled clearance [mm]: {1000*minimum[0]:.3f} ({minimum[1]})")
    print("Saved:", file)


if __name__ == "__main__":
    main()
