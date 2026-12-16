"""V2.3C1: fixed-object, pre-contact arm-hand approach.

Run kinematic first. Physics mode tracks references, not exact QP accelerations.
"""
import argparse
from pathlib import Path
import numpy as np
from .drawer_scene import ArmHandDrawerEnv
from .configuration_generator import load_approach_goal, robot_joint_bounds
from .drawer_approach_geometry import DEFAULT_MARGIN, DrawerCollisionGeometry
from .drawer_approach_qp import (
    ApproachParameters, pbds_objective, acceleration_bounds, solve_joint_qp
)

RESEARCH = Path(__file__).resolve().parents[1]
EXPERIMENT = "arm_hand/drawer/approach"
DEFAULT_DATA = RESEARCH / "results/arm_hand/drawer/configurations/candidates_ff_mf_rf_0mm.npz"


def check_endpoints(env, geom, goal):
    """Require the start and target to be geometrically compatible with margin."""
    q0,qg=goal["q_start"],goal["q_goal"]
    targets=env.point_positions(qg)
    if not np.allclose(targets, goal["point_targets"],atol=5e-5,rtol=0):
        raise ValueError("Candidate FK mismatch; use the same scene and robot ordering as V2.3B.")
    for name,q in (("start",q0),("goal",qg)):
        d,pair=geom.clearance(q)
        hits=geom.penetrations()
        print(f"{name}: capped clearance {1000*d:.3f} mm; {pair}; penetrating pairs={len(hits)}")
        if hits:
            raise RuntimeError(f"{name}: physical penetrating contact {hits[0]}")
        if d < geom.margin - 1e-6:
            raise RuntimeError(
                f"{name}: clearance {1000*d:.3f} mm below required "
                f"{1000*geom.margin:.3f} mm at {pair}. "
                "Regenerate candidates with inspect_configurations using the same margin."
            )
    # A local directional derivative check at the goal for the nearest pair.
    pairs,ds,J=geom._active(qg)
    if len(pairs):
        i=int(np.argmin(ds))
        rng=np.random.default_rng(4)
        w=rng.normal(size=23)
        w/=np.linalg.norm(w)
        eps=2e-5
        dfd=[]
        for s in (1.,-1.):
            geom.update(qg+s*eps*w)
            d,_=geom._distance(pairs[i],max(.12,2*geom.cutoff))
            dfd.append(d)
        geom.update(qg)
        approx=(dfd[0]-dfd[1])/(2*eps)
        analytic=J[i]@w
        print(f"goal distance directional derivative: Jacobian={analytic:.6g}, FD={approx:.6g} m/rad")
        if abs(analytic-approx)>max(5e-4,.1*abs(approx)):
            print("WARNING: gradient check differs; distance may be nonsmooth or collider approximate.")


def run_approach(env, geom, goal, args):
    params=ApproachParameters()
    lo,hi=robot_joint_bounds(env,margin=0.0)
    q0=np.asarray(goal["q_start"]).reshape(23)
    if np.any(q0 < lo-1e-6) or np.any(q0>hi+1e-6):
        raise ValueError("Start outside robot joint limits.")
    theta0=float(goal["theta"])
    env.reset(q0)
    env.set_drawer_for_inspection(theta0)
    q=q0.copy()
    v=np.zeros(23)
    qref=q.copy()
    vref=np.zeros(23)
    warm=None
    dt=float(args.dt)
    substeps=max(1,round(dt/env.model.opt.timestep))
    if args.mode=="physics":
        dt=substeps*float(env.model.opt.timestep)
    vmax=np.r_[np.full(7,params.max_vel_arm),np.full(16,params.max_vel_hand)]
    # Position command lead bounds; not a guarantee of acceleration tracking.
    lead=np.r_[np.full(7,.06),np.full(16,.10)]
    target=np.asarray(goal["point_targets"]).reshape(5,3)
    log={k:[] for k in ("t","q","v","q_ref","theta","point_error","clearance",
                       "closest_pair","active","h1_min","accel","qp_residual")}
    status="timeout"
    held=0.
    pending_stop=None
    time0=float(env.data.time)
    n=int(np.ceil(args.duration/dt))
    for k in range(n+1):
        t=k*dt
        if args.mode=="physics":
            t=float(env.data.time)-time0
            q,v=env.state()
            q=np.asarray(q).reshape(23).copy()
            v=np.asarray(v).reshape(23).copy()
        theta=float(env.drawer_state()[0])
        x=np.asarray(env.point_positions(q)).reshape(5,3)
        errors=np.linalg.norm(x-target,axis=1)
        d,pair=geom.clearance(q)
        hits=geom.penetrations()
        rows=None
        a=np.full(23,np.nan)
        residual=np.nan
        try:
            if pending_stop is not None:
                raise RuntimeError(pending_stop)
            if hits:
                raise RuntimeError(f"Enabled penetrating contact: {hits[0]}")
            if abs(theta-theta0)>.001:
                raise RuntimeError(f"Drawer moved {1000*(theta-theta0):.2f} mm in pre-contact phase.")
            if d < geom.margin-args.clearance_tol:
                raise RuntimeError(f"Clearance margin violated at {pair}: {1000*d:.3f} mm")
            if np.any(q<lo-1e-5) or np.any(q>hi+1e-5):
                raise RuntimeError("Joint limit violation.")
            rows=geom.rows(q,v)
            if k==0 and rows.min_h1 < -1e-6:
                raise RuntimeError("Initial ECBF velocity condition not satisfied.")
            if np.max(errors)<=args.goal_tol and np.max(np.abs(v))<=.08:
                held+=dt
            else:
                held=0.
            if held>=.20:
                status="goal_reached"
            elif k<n:
                H,g=pbds_objective(env,q,v,goal,params)
                lb,ub=acceleration_bounds(q,v,lo,hi,dt,params)
                a=solve_joint_qp(H,g,rows.A,rows.b,lb,ub,
                                 backend=args.backend,warm=warm)
                warm=a.copy()
                residual=float(np.min(rows.A@a-rows.b)) if rows.n_active else np.nan
        except RuntimeError as exc:
            status="stopped: "+str(exc)
        log["t"].append(t)
        log["q"].append(q.copy())
        log["v"].append(v.copy())
        log["q_ref"].append(qref.copy())
        log["theta"].append(theta)
        log["point_error"].append(errors.copy())
        log["clearance"].append(d)
        log["closest_pair"].append(pair)
        log["active"].append(0 if rows is None else rows.n_active)
        log["h1_min"].append(np.nan if rows is None else rows.min_h1)
        log["accel"].append(a.copy())
        log["qp_residual"].append(residual)
        if k%max(1,round(1./dt))==0 or status!="timeout":
            print(f"t={t:.2f}s, max point error={1000*np.max(errors):.2f} mm, "
                  f"clearance(capped)={1000*d:.2f} mm, rows={log['active'][-1]}")
        if status!="timeout" or k==n:
            break
        if args.mode=="kinematic":
            # Integrate the unmodified QP acceleration over the step.
            qnext=q+dt*v+.5*dt*dt*a
            vnext=v+dt*a
            # Check midpoint/end of each step. Not continuous collision detection.
            for alpha in (.5,1.):
                tau=alpha*dt
                qsample=q+tau*v+.5*tau*tau*a
                test_d,test_pair=geom.clearance(qsample)
                if test_d < geom.margin-args.clearance_tol or geom.penetrations():
                    status=(f"stopped: rejected predicted step at {test_pair}, "
                            f"distance={1000*test_d:.3f} mm")
                    break
            if status!="timeout":
                print(status)
                break
            q,v=qnext,vnext
            qref=q.copy()
        else:
            # Integrate a bounded position reference for existing position actuators.
            old=vref.copy()
            vref=np.clip(vref+dt*a,-vmax,vmax)
            qdesired=qref+.5*dt*(old+vref)
            qnext=np.clip(np.clip(qdesired,q-lead,q+lead),lo,hi)
            vref=np.clip((qnext-qref)/dt,-vmax,vmax)
            qref=qnext
            for _ in range(substeps):
                previous_time=float(env.data.time)
                env.step_position(qref)
                if not np.isclose(float(env.data.time)-previous_time,env.model.opt.timestep,rtol=1e-5,atol=1e-9):
                    pending_stop="step_position() does not advance exactly one physics step. Adapt substeps to robot_env."
                    break
                # Contact data from physics step; full modeled clearance also
                # checked at next planning step.
                hits_step=geom.penetrations(env.data)
                if hits_step:
                    pending_stop=f"Physics substep penetration: {hits_step[0]}"
                    break

    arrays={key:np.asarray(value) for key,value in log.items()}
    arrays["status"]=np.asarray(status)
    arrays["dt"]=np.asarray(dt)
    arrays["margin"]=np.asarray(geom.margin)
    arrays["activation_distance"]=np.asarray(geom.cutoff)
    arrays["goal_q"]=np.asarray(goal["q_goal"])
    arrays["goal_points"]=target
    arrays["fingers"]=np.asarray(goal["fingers"])
    arrays["start_theta"]=np.asarray(theta0)
    return arrays


def save_plots(data, name):
    import matplotlib.pyplot as plt
    from research.plot_utils import set_plot_style,save_figure
    set_plot_style()
    t=data["t"]
    fig,ax=plt.subplots(2,1,figsize=(86/25.4,82/25.4),sharex=True)
    for i,label in enumerate(("Palm","Index","Middle","Ring","Thumb")):
        ax[0].plot(t,1000*data["point_error"][:,i],label=label,linewidth=.9)
    ax[0].set_ylabel("Point error (mm)")
    ax[0].legend(ncol=2,loc="best",frameon=False)
    ax[1].plot(t,1000*data["clearance"],color="tab:blue",linewidth=1)
    ax[1].axhline(1000*float(data["margin"]),color="tab:red",ls="--",lw=.8)
    ax[1].set_ylabel("Clearance (mm)")
    ax[1].set_xlabel("Time (s)")
    fig.tight_layout(pad=.7)
    save_figure(fig,EXPERIMENT,name)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--candidate",type=int,default=0)
    p.add_argument("--mode",choices=("kinematic","physics"),default="kinematic")
    p.add_argument("--backend",choices=("scipy","osqp"),default="scipy")
    p.add_argument("--dt",type=float,default=.02)
    p.add_argument("--duration",type=float,default=15.)
    p.add_argument("--margin",type=float,default=DEFAULT_MARGIN)
    p.add_argument("--activation-distance",type=float,default=.06)
    p.add_argument("--goal-tol",type=float,default=.003)
    p.add_argument("--clearance-tol",type=float,default=.0002)
    p.add_argument("--exclude-pair",nargs=2,action="append",default=[])
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--plot",action="store_true")
    p.add_argument("--show",action="store_true",help="Show final state in MuJoCo viewer.")
    args=p.parse_args()
    if args.dt<=0 or args.duration<=0 or args.goal_tol<=0 or args.clearance_tol<0:
        p.error("Invalid time/error/tolerance.")
    goal=load_approach_goal(args.data,args.candidate)
    # Constructor adapter: preserve the V2.3B customized drawer parameters.
    env=ArmHandDrawerEnv(available_fingers=tuple(goal["fingers"]))
    env.reset(goal["q_start"])
    env.set_drawer_for_inspection(goal["theta"])
    geom=DrawerCollisionGeometry(env,margin=args.margin,
                               activation_distance=args.activation_distance,
                               exclude_pairs=args.exclude_pair)
    check_endpoints(env,geom,goal)
    if args.check_only:
        return
    data=run_approach(env,geom,goal,args)
    name=f"{args.mode}_candidate_{args.candidate:02d}"
    out=RESEARCH/"results"/EXPERIMENT
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/(name+".npz"),**data)
    print("status:",str(data["status"]))
    print("minimum capped clearance [mm]:",1000*float(np.min(data["clearance"])))
    print("final max point error [mm]:",1000*float(np.max(data["point_error"][-1])))
    print("drawer progress [mm]:",1000*float(data["theta"][-1]-goal["theta"]))
    print("saved:",out/(name+".npz"))
    if args.plot:
        save_plots(data,name)
    if args.show:
        import mujoco.viewer
        env.reset(data["q"][-1])
        env.set_drawer_for_inspection(data["theta"][-1])
        mujoco.viewer.launch(env.model,env.data)


if __name__=="__main__":
    main()
