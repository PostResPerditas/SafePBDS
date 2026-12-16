"""Multi-start, bound-constrained IK with screening and diversity checks."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .drawer_approach_geometry import SELF_CLEARANCE_MARGIN
from .interaction_model import (
    FINGER_NAMES, contact_geometry_residual, contact_geometry_jacobian
)


@dataclass
class CandidateBatch:
    q: np.ndarray
    point_targets: np.ndarray
    max_tip_error: np.ndarray
    arm_distance: np.ndarray
    hand_distance: np.ndarray
    active_idx: np.ndarray
    stats: dict


def active_indices(fingers):
    # Existing V2.2 robot_env ordering: arm 7, then ff/mf/rf/th, each 4.
    return np.array(list(range(7)) + [
        j for f in FINGER_NAMES if f in fingers
        for j in range(7 + 4 * FINGER_NAMES.index(f),
                       11 + 4 * FINGER_NAMES.index(f))
    ], dtype=int)


def robot_joint_bounds(env, margin=0.02):
    """Read actual MuJoCo limits in the robot_env state ordering."""
    m = env.model
    q0, _ = env.state()
    q0 = np.asarray(q0).reshape(-1)
    if q0.size != 23:
        raise ValueError("Expected exactly 23 controlled robot joints.")
    if hasattr(env, "qadr"):
        adr = np.asarray(env.qadr, dtype=int).reshape(-1)
    else:
        # Previous scene has exactly one passive scalar drawer joint.
        if m.nq != 24:
            raise ValueError("Specify robot qpos addresses from robot_env explicitly.")
        adr = np.delete(np.arange(m.nq), int(env.drawer_qadr))
    if (adr.size != 23 or len(np.unique(adr)) != 23
            or not np.allclose(env.data.qpos[adr], q0)):
        raise ValueError("Robot qpos order mismatch; inspect robot_env.state().")
    jids = []
    for a in adr:
        matches = np.flatnonzero(m.jnt_qposadr == a)
        if len(matches) != 1:
            raise ValueError("Expected one scalar robot joint per qpos address.")
        jids.append(matches[0])
    jids = np.array(jids, dtype=int)
    if not np.all(m.jnt_limited[jids]):
        raise ValueError("Expected all controlled joints to have finite limits.")
    lo = m.jnt_range[jids, 0].copy() + margin
    hi = m.jnt_range[jids, 1].copy() - margin
    if np.any(lo >= hi):
        raise ValueError("Joint margin exceeds the allowed range.")
    return lo, hi


def robot_penetrations(env, q, tol=1e-4):
    """Check contacts enabled by the XML in separate kinematics data.

    Returns (geom1, geom2, penetration_depth_m) for each detected penetration
    deeper than tol involving a robot geom. Does not check excluded pairs.
    """
    import mujoco
    env.update_kinematics(q)
    m, data = env.model, env.kin_data
    mujoco.mj_fwdPosition(m, data)
    body_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        for i in range(m.nbody)
    ]
    robot_geoms = np.array([
        body_names[int(b)].startswith("robot-") for b in m.geom_bodyid
    ], dtype=bool)
    if not np.any(robot_geoms):
        raise ValueError("No robot-* bodies; update the robot geom classifier.")
    if not np.any(robot_geoms & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))):
        raise ValueError("No collision-enabled robot geoms; inspect XML collision masks.")

    def name(i):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"

    result = []
    for i in range(data.ncon):
        con = data.contact[i]
        a, b = int(con.geom1), int(con.geom2)
        if a < 0 or b < 0 or not (robot_geoms[a] or robot_geoms[b]):
            continue
        if con.dist < -tol:
            result.append((name(a), name(b), -float(con.dist)))
    return sorted(result, key=lambda v: v[2], reverse=True)


def normalized_rms(a, b, span, idx):
    z = (a[idx] - b[idx]) / span[idx]
    return float(np.sqrt(np.mean(z * z))) if z.size else 0.0


def _refine_clearance(env, geometry, q, task, active, lo, hi, pos_scale, tip_tol):
    """Make a local adjustment to an IK solution near the clearance margin."""
    target = min(geometry.margin + 0.0002, geometry.cutoff)
    nearby = min(geometry.margin + 0.004, geometry.cutoff)
    geometry.update(q)
    targets = {pair: target for pair in geometry.pairs
               if geometry._distance(pair, nearby, broadphase=True)[0] < nearby}
    targets.update(dict.fromkeys(geometry.self_contacts(0.004), SELF_CLEARANCE_MARGIN + 0.0002))
    thresholds = np.array(list(targets.values()))
    seed = q[active]
    joint_step = 0.05

    def residual(x):
        trial = q.copy()
        trial[active] = x
        # The fingertip FK also updates the kinematics used by geometry.
        tip_error = contact_geometry_residual(env, trial, task)
        distances = np.array([geometry._distance(pair, geometry.cutoff)[0]
                              for pair in targets])
        deficit = np.maximum(0.0, thresholds - distances)
        tip_excess = np.maximum(0.0, np.linalg.norm(tip_error, axis=1) - 0.95 * tip_tol)
        posture = 0.1 * (x - seed) / (hi - lo)[active]
        return np.r_[tip_error.ravel() / pos_scale, 20.0 * deficit / pos_scale,
                     20.0 * tip_excess / pos_scale, posture]

    sol = least_squares(
        residual, seed, tr_solver="lsmr", max_nfev=110,
        bounds=(np.maximum(lo[active], seed - joint_step),
                np.minimum(hi[active], seed + joint_step)),
    )
    refined = q.copy()
    refined[active] = sol.x
    return refined


def generate_configurations(
    env, task, q_start, lo, hi, *,
    n_candidates=3, n_trials=120, seed=7,
    tip_tol=0.003, pos_scale=0.003, posture_weight=0.10,
    diversity_tol=0.065, max_nfev=180, collision_check=robot_penetrations,
    geometry=None
):
    """Return distinct converged states; unselected fingers stay fixed.

    When geometry is supplied, refine near-margin solutions and screen them
    against the same collision distances used by the approach planner.
    """
    if n_candidates < 1 or n_trials < 1 or min(tip_tol, pos_scale) <= 0:
        raise ValueError("Invalid generation settings.")
    q_start = np.asarray(q_start, dtype=float).reshape(23)
    lo, hi = np.asarray(lo).reshape(23), np.asarray(hi).reshape(23)
    span = hi - lo
    if np.any(span <= 0):
        raise ValueError("Invalid bounds.")
    q_fixed = np.clip(q_start, lo, hi)
    active = active_indices(task.fingers)
    arm, hand = active[active < 7], active[active >= 7]
    rng = np.random.default_rng(seed)
    accepted, errors = [], []
    stats = dict(tried=0, geometric_reject=0, collision_reject=0, clearance_reject=0,
                 duplicate=0, best_error_mm=float("inf"), worst_pair=None)

    def compose(x):
        q = q_fixed.copy()
        q[active] = x
        return q

    for j in range(n_trials):
        stats["tried"] += 1
        if j == 0:
            s = q_fixed.copy()
        elif j % 4 == 0:
            s = rng.uniform(lo, hi)
        else:
            base = accepted[rng.integers(len(accepted))] if accepted and j % 2 else q_fixed
            s = base + rng.normal(0, rng.uniform(.10, .30), size=23) * span
        x_seed = np.clip(s[active], lo[active], hi[active])

        def residual(x):
            q = compose(x)
            e = contact_geometry_residual(env, q, task).ravel() / pos_scale
            r = posture_weight * (x - x_seed) / span[active]
            return np.r_[e, r]

        def jacobian(x):
            J = contact_geometry_jacobian(env, compose(x), task)[:, active] / pos_scale
            R = np.diag(posture_weight / span[active])
            return np.vstack((J, R))

        sol = least_squares(
            residual, x_seed, jac=jacobian, method="trf", tr_solver="lsmr",
            bounds=(lo[active], hi[active]), max_nfev=max_nfev,
            ftol=1e-8, xtol=1e-8, gtol=1e-8
        )
        q = compose(sol.x)
        e = contact_geometry_residual(env, q, task)
        max_error = float(np.max(np.linalg.norm(e, axis=1)))
        if np.isfinite(max_error):
            stats["best_error_mm"] = min(stats["best_error_mm"], 1000 * max_error)
        # Accept based on the actual residual instead of optimizer status alone.
        if not np.all(np.isfinite(q)) or not np.isfinite(max_error) or max_error > tip_tol:
            stats["geometric_reject"] += 1
            continue
        hits = collision_check(env, q)
        if hits:
            stats["collision_reject"] += 1
            p = hits[0]
            if stats["worst_pair"] is None or p[2] > stats["worst_pair"][2]:
                stats["worst_pair"] = p
            continue
        if geometry is not None and (geometry.clearance(q)[0] < geometry.margin
                                     or geometry.self_contacts()):
            q = _refine_clearance(env, geometry, q, task, active, lo, hi, pos_scale, tip_tol)
            e = contact_geometry_residual(env, q, task)
            max_error = float(np.max(np.linalg.norm(e, axis=1)))
            if (not np.isfinite(max_error) or max_error > tip_tol
                    or geometry.clearance(q)[0] < geometry.margin
                    or geometry.self_contacts()
                    or collision_check(env, q)):
                stats["clearance_reject"] += 1
                continue
        if any(normalized_rms(q, a, span, active) < diversity_tol for a in accepted):
            stats["duplicate"] += 1
            continue
        accepted.append(q.copy())
        errors.append(max_error)
        print(f"[trial {j+1}] candidate {len(accepted)}: "
              f"max tip residual = {1000*max_error:.2f} mm")
        if len(accepted) >= n_candidates:
            break

    # Baseline ranking: distance from start, not a path feasibility certificate.
    order = sorted(range(len(accepted)),
                   key=lambda i: normalized_rms(accepted[i], q_start, span, active))
    Q = np.array([accepted[i] for i in order]).reshape(-1, 23)
    points = np.array([env.point_positions(q) for q in Q]).reshape(-1, 5, 3)
    return CandidateBatch(
        Q, points, np.array([errors[i] for i in order]),
        np.array([normalized_rms(q, q_start, span, arm) for q in Q]),
        np.array([normalized_rms(q, q_start, span, hand) for q in Q]),
        active, stats
    )


def load_approach_goal(path, index=0):
    """Stable file interface for the existing V2.2 SafePBDS approach code."""
    with np.load(Path(path), allow_pickle=False) as data:
        if index < 0 or index >= len(data["q_candidates"]):
            raise IndexError("Candidate index out of range.")
        return dict(
            q_start=data["q_start"].copy(),
            q_goal=data["q_candidates"][index].copy(),
            point_targets=data["point_targets"][index].copy(),
            theta=float(data["theta"]),
            fingers=tuple(data["fingers"].tolist()),
        )
