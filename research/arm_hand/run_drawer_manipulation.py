"""V2.3C2/C3: replay successful C1, establish physical contact, pull passive drawer."""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj

from .drawer_scene import ArmHandDrawerEnv
from .configuration_generator import load_approach_goal, robot_joint_bounds
from .drawer_approach_geometry import DrawerCollisionGeometry, DEFAULT_MARGIN
from .drawer_approach_qp import acceleration_bounds, solve_joint_qp
from .drawer_rrt import quintic_reference
from .run_drawer_route import initialize, physics, load_plan, DEFAULT_DATA, RESEARCH
from .drawer_contact import contact_pairs, read_handle_contacts, HandleDistanceTask
from .drawer_manipulation_qp import ContactParameters, manipulation_objective

from dataclasses import replace

EXPERIMENT = "arm_hand/drawer/manipulation"


def load_guided(goal, args):
    base = RESEARCH/"results/arm_hand/drawer/route"
    tag = f"candidate_{args.candidate:02d}"
    load_plan(base/f"plan_{tag}.npz", goal, args)
    with np.load(base/f"guided_{tag}.npz", allow_pickle=False) as f:
        src = {k: f[k].copy() for k in f.files}
    if (str(src["status"]) != "goal_reached"
            or not np.allclose(src["q"][0], goal["q_start"], atol=1e-6)
            or not np.allclose(src["goal_q"], goal["q_goal"], atol=1e-6)
            or not np.allclose(src["goal_points"], goal["point_targets"], atol=1e-6)
            or not np.isclose(float(src["margin"]), args.margin)
            or not np.isclose(float(src["theta"][0]), goal["theta"])):
        raise RuntimeError("Guided source not successful or differs from candidate; regenerate C1")
    return src

def load_operation_reference(args, theta_goal):

    path = (
        RESEARCH
        / "results/arm_hand/drawer/continuation"
        / f"constrained_buffered_candidate_{args.candidate:02d}.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        if str(data["status"]) != "complete":
            raise RuntimeError(
                "Operation continuation is incomplete"
            )

        ref = {
            k: data[k].copy()
            for k in (
                "q",
                "theta",
                "valid",
                "q_contact",
                "theta_contact"
            )
        }

        min_clearance = float(
            np.min(data["metrics"][:, 1])
        )
        if "min_clearance" in data:
            min_clearance = min(min_clearance, float(data["min_clearance"]))

        required_clearance = (
            args.margin + 2.0 * args.clearance_tol
        )

        if min_clearance < required_clearance:

            raise RuntimeError(
                f"Reference clearance is insufficient: "
                f"{1000 * min_clearance:.3f} mm, "
                f"required "
                f"{1000 * required_clearance:.3f} mm"
            )

    if not np.all(ref["valid"]):
        raise RuntimeError(
            "Operation reference contains invalid states"
        )

    if (
        len(ref["theta"]) < 2
        or ref["q"].shape != (len(ref["theta"]), 23)
        or np.any(np.diff(ref["theta"]) <= 0)
        or not np.isclose(ref["theta"][-1], theta_goal)
    ):
        raise RuntimeError(
            "Invalid operation reference"
        )

    return ref


def sample_operation_reference(ref, theta):

    theta = np.clip(
        theta,
        ref["theta"][0],
        ref["theta"][-1]
    )

    q = np.array([
        np.interp(
            theta,
            ref["theta"],
            ref["q"][:, j]
        )
        for j in range(23)
    ])

    return q

def forbidden_hits(geom, data, allowed, penetration):
    """Exact pair whitelist; permitted pairs still have an ingress bound."""
    hits = []
    for name, d in geom.penetrations(data):
        pair = frozenset(name.split(" / "))
        if pair not in allowed or d < -penetration:
            hits.append((name, d))
    return hits


def check_configuration(geom, task, q, allowed, args, p, theta=None):
    """Sampled check at current object state, not continuous collision certification."""
    if theta is None:
        theta = float(task.env.drawer_state()[0])

    clearance, pair = geom.clearance(q, theta)
    if clearance < args.margin-args.clearance_tol:
        raise RuntimeError(f"environment margin at {pair}: {1000*clearance:.3f} mm")
    hits = forbidden_hits(geom, geom.data, allowed, p.penetration)
    if hits:
        raise RuntimeError(f"forbidden penetration: {hits[0]}")
    self_hits = geom.self_contacts()
    if self_hits:
        pair, d = min(self_hits.items(), key=lambda kv: kv[1])
        raise RuntimeError(f"self margin at {geom.pair_name(pair)}: {1000*d:.3f} mm")
    # exact = task.exact_distances(q)
    # Use the same kinematic state already updated by clearance().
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
    if np.min(exact) < -p.penetration:
        i = int(np.argmin(exact))
        raise RuntimeError(f"allowed-contact ingress at {task.fingers[i]}: {1000*exact[i]:.3f} mm")
    # theta = float(task.env.drawer_state()[0])
    _, _, _, _, n, axial = task.evaluate(q, theta)
    task.check_region(n, axial)
    return clearance, pair, exact


def check_servo_prediction(env, geom, scratch, previous, target, sub, floor, allowed, penetration):
    """Check the position command with the same interpolation and physics."""
    mj.mj_copyData(scratch, env.model, env.data)
    for j in range(sub):
        scratch.ctrl[env.actuator_ids] = previous + (j+1)/sub*(target-previous)
        mj.mj_step(env.model, scratch)
        mj.mj_forward(env.model, scratch)
        clear, pair = geom.clearance_from_data(scratch, floor)
        if clear < floor:
            raise RuntimeError(f"servo prediction at substep {j+1}: {pair}, {1000*clear:.3f} mm")
        hits = forbidden_hits(geom, scratch, allowed, penetration)
        if hits:
            raise RuntimeError(f"servo prediction at substep {j+1}: penetration {hits[0]}")


def run(env, goal, args):
    """Keep the live mjData after C1; no reset or scripted drawer displacement."""
    p = ContactParameters()
    pairs = contact_pairs(goal["fingers"])
    allowed = {frozenset(pair) for pair in pairs}
    # Give the position servo room to track within the sampled clearance tolerance.
    geom = DrawerCollisionGeometry(env, margin=args.margin+args.clearance_tol,
                                   activation_distance=args.activation_distance,
                                   exclude_pairs=pairs)
    q0, _ = env.state()
    q0 = np.asarray(q0, float).copy()
    lo, hi = robot_joint_bounds(env, margin=0.)
    # Leave 0.01 rad for position tracking near the physical joint stops.
    cmd_lo, cmd_hi = lo+.01, hi-.01
    task = HandleDistanceTask(env, q0, goal["fingers"], geom.dadr)
    theta_start = goal["theta"]
    theta_goal = theta_start+args.travel
    operation_ref = None

    p_guided = replace(
        p,
        kp_q=12.0,
        kd_q=7.0,
        posture_weight=0.025
    )

    if args.operation_guided:

        operation_ref = load_operation_reference(
            args, theta_goal
        )
        
    theta, _ = env.drawer_state()
    _, _, x, _, _, _ = task.evaluate(q0, float(theta))
    centroid_ref = x.mean(axis=0)
    q_cmd = q0.copy()

    dt_sim = float(env.model.opt.timestep)
    sub = max(1, round(args.dt/dt_sim))
    dt = sub*dt_sim
    floor = args.margin-args.clearance_tol
    substep_min = geom.clearance_from_data(env.data, geom.cutoff)[0]
    scratch = mj.MjData(env.model)
    lead = np.r_[np.full(7, .025), np.full(16, .06)]
    phase, status = "contact", "timeout"
    contact_hold, warm = 0., None
    theta_c, theta_ref, centroid_c = np.nan, float(theta), None
    t0 = float(env.data.time)
    phase_t = 0.
    pull_t = None
    log = {k: [] for k in ("t","q","v","q_ref","theta","theta_ref","phase",
                            "actual_contact","model_distance","clearance","closest_pair",
                            "h1_min","env_h0","env_h1","theta_dot","qp_residual","reference_scale")}
    while True:
        mj.mj_forward(env.model, env.data)
        q, v = [np.asarray(z, float).copy() for z in env.state()]
        theta, theta_dot = map(float, env.drawer_state()[:2])
        t = float(env.data.time)-t0
        actual = read_handle_contacts(env, goal["fingers"])
        # At least one load-bearing, positive-opening contact; not force closure.
        active = (actual[:,1] >= args.force_threshold) & (actual[:,2] > 0.)
        contact_hold = contact_hold+dt if np.any(active) else 0.
        sm = np.full(len(pairs), np.nan)
        clear, pair, h1, residual, scale = np.nan, "", np.nan, np.nan, np.nan
        env_h0, env_h1 = np.nan, np.nan
        next_cmd = None
        try:
            clear, pair, _ = check_configuration(geom, task, q, allowed, args, p)
            rows = geom.rows_moving(q, v, theta, theta_dot, self_cutoff=.005,
                                    environment_buffer=True)
            env_h0, env_h1 = clear-geom.margin, rows.env_h1
            environment_ready = env_h0 >= 0. and env_h1 >= 0.
            if phase == "contact":
                if contact_hold >= .10 and environment_ready:
                    if args.stage == "contact":
                        status = "contact_established"
                    else:

                        theta_c = theta
                        theta_ref = theta

                        _, _, x, _, _, _ = task.evaluate(q, theta)

                        centroid_c = x.mean(axis=0)

                        if operation_ref is not None:

                            q_contact_error = np.max(np.abs(
                                q - operation_ref["q_contact"]
                            ))

                            theta_contact_error = abs(
                                theta - float(operation_ref["theta_contact"])
                            )

                            print(
                                "Contact reference mismatch:",
                                q_contact_error,
                                "rad,",
                                theta_contact_error * 1000,
                                "mm"
                            )

                            if (
                                q_contact_error > 0.02
                                or theta_contact_error > 0.0005
                            ):
                                raise RuntimeError(
                                    "Measured contact differs from continuation seed"
                                )

                            phase = "recover"

                        else:
                            phase = "pull"

                        phase_t = t

                        print(
                            f"contact established at t={t:.2f}s, "
                            f"drawer={1000*(theta-theta_start):.2f}mm"
                        )
                elif t-phase_t >= args.contact_time:
                    status = "contact_timeout"
            
            if phase == "pull" and not environment_ready:
                phase, phase_t = "recover", t

            if phase == "recover":

                # Do not deliberately advance the object reference.
                theta_ref = theta

                centroid_ref = (
                    centroid_c
                    + (theta - theta_c) * task.e
                )

                tracking_error = 0.
                if operation_ref is not None:
                    qr = sample_operation_reference(operation_ref, theta)
                    tracking_error = np.max(np.abs(q - qr))

                if (
                    environment_ready
                    and tracking_error <= 0.02
                    and np.any(active)
                ):

                    phase = "pull"
                    phase_t = t

                    print(
                        f"Recovery completed at t={t:.2f}s, "
                        f"clearance={1000 * clear:.3f} mm"
                    )

                elif t - phase_t >= 5.0:

                    status = "recovery_timeout"
            
            if phase == "pull":
                if pull_t is None:
                    pull_t = t
                if theta >= theta_goal-args.travel_tol and np.any(active):
                    status = "goal_reached"
                else:
                    # Do not prescribe object qpos or let the reference run far ahead.
                    theta_ref = min(theta_goal, theta+args.object_lead,
                                    theta_ref+args.pull_speed*dt)
                    centroid_ref = centroid_c+(theta_ref-theta_c)*task.e
            if status == "timeout" and pull_t is not None and t-pull_t >= args.pull_time:
                status = "pull_timeout"

            sm = task.evaluate(q, theta)[0]
            if status == "timeout":
                # H, g, Acon, bcon, sm, hcon = manipulation_objective(
                #     task, q, v, theta, theta_dot, q0, centroid_ref, p, pulling=phase=="pull")
                q_posture = q0
                p_objective = p

                if (
                    operation_ref is not None
                    and phase in ("recover", "pull")
                ):

                    q_posture = sample_operation_reference(
                        operation_ref,
                        theta_ref
                    )

                    p_objective = p_guided

                H, g, Acon, bcon, sm, hcon = manipulation_objective(
                    task,
                    q,
                    v,
                    theta,
                    theta_dot,
                    q_posture,
                    centroid_ref,
                    p_objective,
                    pulling=phase == "pull"
                )
                A, b = np.vstack((rows.A, Acon)), np.r_[rows.b, bcon]
                h1 = min(rows.min_h1, float(np.min(hcon)))
                lb, ub = acceleration_bounds(q, v, lo, hi, dt, p)
                a = solve_joint_qp(H, g, A, b, lb, ub, backend=args.backend, warm=warm)
                warm = a.copy()
                residual = float(np.min(A@a-b))
                # for frac in (.5, 1.):
                #     tau = frac*dt
                #     check_configuration(geom, task, q+tau*v+.5*tau*tau*a, allowed, args, p)
                for frac in (0.5, 1.0):
                    tau = frac * dt

                    q_pred = q + tau * v + 0.5 * tau**2 * a

                    theta_pred = theta + tau * theta_dot

                    try:
                        check_configuration(geom, task, q_pred, allowed, args, p, theta=theta_pred)

                    except RuntimeError as exc:
                        raise RuntimeError(
                            f"joint-state prediction rejected "
                            f"at tau={tau:.4f}s: {exc}"
                        ) from exc
                # Bounded reference accumulation permits a contact load even at zero
                # measured velocity. This is an execution heuristic, not ideal ddot q.
                delta = dt*v+.5*dt*dt*a
                candidate = np.clip(q_cmd+delta, np.maximum(cmd_lo, q-lead),
                                    np.minimum(cmd_hi, q+lead))
                last_error = None
                for scale in (1., .5, .25, .125):
                    trial = q+scale*(candidate-q)
                    try:
                        check_configuration(geom, task, .5*(q+trial), allowed, args, p)
                        check_configuration(geom, task, trial, allowed, args, p)
                        check_servo_prediction(env, geom, scratch, q_cmd, trial, sub,
                                               floor, allowed, p.penetration)
                        next_cmd = trial
                        break
                    except RuntimeError as exc:
                        last_error = exc
                if next_cmd is None:
                    raise RuntimeError(f"position reference rejected: {last_error}")
        except RuntimeError as exc:
            status = "stopped: "+str(exc)

        for k, value in dict(t=t,q=q,v=v,q_ref=q_cmd.copy(),theta=theta,
                theta_ref=theta_ref,phase=phase,actual_contact=actual,model_distance=sm,
                clearance=clear,closest_pair=pair,h1_min=h1,qp_residual=residual,
                env_h0=env_h0,env_h1=env_h1,theta_dot=theta_dot,reference_scale=scale).items():
            log[k].append(value)
        if len(log["t"])%max(1,round(.5/dt)) == 1 or status != "timeout":
            print(f"{phase}, t={t:.2f}s, drawer={1000*(theta-theta_start):.2f}mm, "
                  f"tip d[mm]={np.round(1000*actual[:,0],2)}, "
                  f"Fn[N]={np.round(actual[:,1],2)}, Fopen[N]={np.round(actual[:,2],2)}")
        if status != "timeout":
            break
        previous = q_cmd.copy()
        q_cmd = next_cmd
        fault = None
        for j in range(sub):
            prev = float(env.data.time)
            env.step_position(previous+(j+1)/sub*(q_cmd-previous))
            if not np.isclose(float(env.data.time)-prev, dt_sim, atol=1e-9, rtol=1e-5):
                fault = "step_position did not advance one physics step"
                break
            # Refresh contact positions/forces at the actual integrated state.
            mj.mj_forward(env.model, env.data)
            hits = forbidden_hits(geom, env.data, allowed, p.penetration)
            if hits:
                fault = f"physics penetration: {hits[0]}"
                break
            distance, closest = geom.clearance_from_data(env.data, substep_min)
            substep_min = min(substep_min, distance)
            if distance < floor:
                fault = f"physics environment margin at {closest}: {1000*distance:.3f} mm"
                break
        if fault:
            status = "stopped: "+fault
            # Record actual stopped state rather than only the preceding state.
            q, v = [np.asarray(z, float).copy() for z in env.state()]
            theta = float(env.drawer_state()[0])
            try:
                clear, pair = geom.clearance(q)
            except RuntimeError:
                clear, pair = np.nan, ""
            for k, value in dict(t=float(env.data.time)-t0,q=q,v=v,q_ref=q_cmd.copy(),
                    theta=theta,theta_ref=theta_ref,phase=phase,
                    actual_contact=read_handle_contacts(env, goal["fingers"]),
                    model_distance=np.full(len(pairs),np.nan),clearance=clear,
                    closest_pair=pair,h1_min=np.nan,env_h0=clear-geom.margin,env_h1=np.nan,
                    theta_dot=env.drawer_state()[1],qp_residual=np.nan,reference_scale=np.nan).items():
                log[k].append(value)
            break
    result = {k: np.asarray(v) for k, v in log.items()}
    result.update(status=np.array(status), fingers=np.asarray(goal["fingers"]),
                  theta_start=np.array(theta_start), theta_goal=np.array(theta_goal),
                  margin=np.array(args.margin), penetration=np.array(p.penetration),
                  min_physical_clearance=np.array(substep_min))
    return result


def plot(data, name):
    import matplotlib.pyplot as plt
    from research.plot_utils import set_plot_style, save_figure
    set_plot_style()
    t, f = data["t"], data["actual_contact"]
    fig, ax = plt.subplots(3, 1, figsize=(86/25.4, 90/25.4), sharex=True)
    ax[0].plot(t, 1000*(data["theta"]-data["theta_start"]), label="Actual")
    ax[0].plot(t, 1000*(data["theta_ref"]-data["theta_start"]), "--", label="Ref.")
    ax[0].set_ylabel("Drawer (mm)")
    ax[0].legend(frameon=False)
    for i, finger in enumerate(data["fingers"]):
        ax[1].plot(t, 1000*f[:,i,0], label=finger, lw=.8)
        ax[2].plot(t, f[:,i,2], label=finger, lw=.8)
    ax[1].axhline(0., color="k", lw=.5, ls=":")
    ax[1].set_ylabel("Tip distance (mm)")
    ax[1].legend(frameon=False, ncol=3)
    ax[2].set_ylabel("Opening force (N)")
    ax[2].set_xlabel("Time (s)")
    fig.tight_layout(pad=.7)
    save_figure(fig, EXPERIMENT, name)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--candidate", type=int, default=0)
    p.add_argument("--stage", choices=("contact","full"), default="contact")
    p.add_argument("--backend", choices=("osqp","scipy"), default="osqp")
    p.add_argument("--dt", type=float, default=.02)
    p.add_argument("--replay-scale", type=float, default=2.)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--clearance-tol", type=float, default=.0002)
    p.add_argument("--goal-tol", type=float, default=.003)
    p.add_argument("--activation-distance", type=float, default=.06)
    p.add_argument("--force-threshold", type=float, default=.10)
    p.add_argument("--contact-time", type=float, default=12.)
    p.add_argument("--pull-time", type=float, default=25.)
    p.add_argument("--travel", type=float, default=.08)
    p.add_argument("--travel-tol", type=float, default=.002)
    p.add_argument("--pull-speed", type=float, default=.01)
    p.add_argument("--object-lead", type=float, default=.006)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--operation-guided", action="store_true")
    args = p.parse_args()
    if args.operation_guided and args.stage != "full":
        p.error("--operation-guided requires --stage full")
    if min(args.dt,args.contact_time,args.pull_time,args.travel,args.pull_speed,
           args.object_lead,args.force_threshold) <= 0 or args.replay_scale < 1:
        p.error("Invalid time, force or travel parameter")
    goal = load_approach_goal(args.data, args.candidate)
    source = load_guided(goal, args)
    env = ArmHandDrawerEnv(available_fingers=tuple(goal["fingers"]))
    initialize(env, goal)
    if not np.allclose(env.point_positions(goal["q_goal"]),goal["point_targets"],atol=5e-5):
        raise ValueError("Candidate FK mismatch")
    # Finish the physical approach at the screened joint posture for C2.
    tail = quintic_reference([source["q"][-1], goal["q_goal"]], dt=args.dt, min_duration=1.)
    source["q"] = np.vstack((source["q"], tail["q"][1:]))
    source["t"] = np.r_[source["t"], source["t"][-1]+tail["t"][1:]]
    approach = physics(env, goal, source, args)
    print("C1 physical approach:", str(approach["status"]))
    if str(approach["status"]) != "goal_reached":
        raise RuntimeError("C1 failed; not entering contact")
    # No reset here: same physical state, same passive drawer.
    data = run(env, goal, args)
    out = RESEARCH/"results"/EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    # name = f"{args.stage}_candidate_{args.candidate:02d}"
    suffix = "_guided" if args.operation_guided else ""

    name = (
        f"{args.stage}{suffix}"
        f"_candidate_{args.candidate:02d}"
    )
    np.savez_compressed(out/f"{name}.npz", **data)
    print("status:", str(data["status"]))
    print("drawer progress [mm]:", 1000*(data["theta"][-1]-goal["theta"]))
    print("min sampled non-contact clearance [mm]:", 1000*np.nanmin(data["clearance"]))
    print("min physical substep clearance [mm]:", 1000*float(data["min_physical_clearance"]))
    print("min sampled allowed tip distance [mm]:", 1000*np.min(data["actual_contact"][:,:,0]))
    print("final normal force [N]:", data["actual_contact"][-1,:,1])
    print("final opening force [N]:", data["actual_contact"][-1,:,2])
    if args.plot:
        plot(data, name)
    if args.show:
        import mujoco.viewer
        mujoco.viewer.launch(env.model, env.data)


if __name__ == "__main__":
    main()
