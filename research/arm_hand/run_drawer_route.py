"""V2.3C1b: global route, moving-reference SafePBDS, position execution."""
import argparse
from pathlib import Path
import numpy as np
from .drawer_scene import ArmHandDrawerEnv
from .configuration_generator import load_approach_goal, robot_joint_bounds
from .drawer_approach_geometry import DEFAULT_MARGIN, DrawerCollisionGeometry
from .drawer_approach_qp import ApproachParameters, acceleration_bounds, solve_joint_qp
from .drawer_rrt import plan_rrt_connect, quintic_reference
from .drawer_guided_qp import guided_pbds_objective

RESEARCH=Path(__file__).resolve().parents[1]
DEFAULT_DATA=RESEARCH/"results/arm_hand/drawer/configurations/candidates_ff_mf_rf_0mm.npz"
EXPERIMENT="arm_hand/drawer/route"


def initialize(env,goal):
    env.reset(goal["q_start"])
    env.set_drawer_for_inspection(goal["theta"])


def reference(path,args):
    return quintic_reference(
        path,dt=args.dt,
        vmax=np.r_[np.full(7,.25),np.full(16,.45)],
        amax=np.r_[np.full(7,1.),np.full(16,2.)],
        speed_scale=args.speed_scale,
    )


def plan(env,goal,args,out):
    lo,hi=robot_joint_bounds(env,margin=0.)
    geom=DrawerCollisionGeometry(env,margin=args.margin,activation_distance=.02)
    # Use true model geometry and enabled contacts; same convention as C1.
    def valid(q):
        if np.any(q<lo-1e-7) or np.any(q>hi+1e-7):
            return False
        d,_=geom.clearance(q)
        return d>=args.margin and not geom.penetrations() and not geom.self_contacts()
    for k in ("q_start","q_goal"):
        d,which=geom.clearance(goal[k])
        print(f"{k}: capped clearance={1000*d:.3f}mm ({which})")
    path,dense,stats=plan_rrt_connect(
        goal["q_start"],goal["q_goal"],lo,hi,valid,seed=args.seed,
        step=args.rrt_step,edge_resolution=args.resolution,
        time_limit=args.time_limit,max_iterations=args.iterations,
    )
    ref=reference(path,args)
    # Verify exact time-parametrized reference samples as well.
    clear=[]
    for q in ref["q"]:
        d,_=geom.clearance(q)
        if d<args.margin or geom.penetrations() or geom.self_contacts():
            raise RuntimeError("Time-parameterized reference failed collision check.")
        clear.append(d)
    ref["clearance"]=np.asarray(clear)
    ref["point_error"]=np.array([
        np.linalg.norm(env.point_positions(q)-goal["point_targets"],axis=1)
        for q in ref["q"]
    ])
    ref["route"]=path
    ref["dense_route"]=dense
    ref["theta"]=np.full(len(ref["q"]),goal["theta"])
    ref["margin"]=np.array(args.margin)
    ref["goal_q"]=goal["q_goal"]
    ref["goal_points"]=goal["point_targets"]
    ref["fingers"]=np.asarray(goal["fingers"])
    ref["status"]=np.array("route_found")
    np.savez_compressed(out,**ref)
    print(stats)
    print("waypoints:",len(path),"reference duration [s]:",ref["t"][-1])
    print("minimum sampled capped clearance [mm]:",1000*min(clear))
    print("saved:",out)
    return ref


def load_plan(path,goal,args):
    with np.load(path,allow_pickle=False) as f:
        data={k:f[k].copy() for k in f.files}
    if (str(data["status"])!="route_found"
            or not np.allclose(data["route"][0],goal["q_start"],atol=1e-6)
            or not np.allclose(data["route"][-1],goal["q_goal"],atol=1e-6)
            or not np.isclose(data["theta"][0],goal["theta"])
            or not np.allclose(data["goal_points"],goal["point_targets"],atol=1e-6)
            or not np.isclose(float(data["margin"]),args.margin)):
        raise ValueError("Route does not match current candidate/margin; replan.")
    return data


def _record(log,t,q,v,qr,theta,env,geom,goal):
    e=np.linalg.norm(env.point_positions(q)-goal["point_targets"],axis=1)
    d,pair=geom.clearance(q)
    for k,z in (("t",t),("q",q.copy()),("v",v.copy()),("q_ref",qr.copy()),
                ("theta",theta),("point_error",e),("clearance",d),("closest_pair",pair)):
        log[k].append(z)
    return d,pair,e,geom.penetrations()


def _finish(log,status,goal,args):
    arrays={k:np.asarray(v) for k,v in log.items()}
    arrays.update(status=np.array(status),goal_q=goal["q_goal"],
                  goal_points=goal["point_targets"],fingers=np.asarray(goal["fingers"]),
                  margin=np.array(args.margin))
    return arrays


def guided(env,goal,route,args):
    """Actual QP acceleration integration; no simulated position controller yet."""
    # Keep redundant joints close to the collision-checked route posture.
    params=ApproachParameters(posture_weight=.025)
    lo,hi=robot_joint_bounds(env,margin=0.)
    ref=reference(route["route"],args)
    geom=DrawerCollisionGeometry(env,margin=args.margin,
                                activation_distance=args.activation_distance)
    dt=args.dt
    q=goal["q_start"].copy()
    v=np.zeros(23)
    warm=None
    log={k:[] for k in ("t","q","v","q_ref","theta","point_error","clearance",
                        "closest_pair","h1_min","active","qp_residual")}
    status="timeout"
    held=0.
    last=len(ref["q"])-1
    for k in range(last+int(np.ceil(2./dt))+1):
        i=min(k,last)
        qr,vr,ar=(ref[key][i] for key in ("q","v","a"))
        d,pair,e,hits=_record(log,k*dt,q,v,qr,goal["theta"],env,geom,goal)
        rows=None
        residual=np.nan
        try:
            if hits or d<args.margin-args.clearance_tol:
                raise RuntimeError(f"clearance/penetration at {pair}: {1000*d:.3f}mm")
            rows=geom.rows(q,v)
            if rows.min_h1 < -1e-4:
                raise RuntimeError(f"negative h1={rows.min_h1:g}; inspect speed or activation")
            if k>=last and np.max(e)<=args.goal_tol and np.max(np.abs(v))<=.08:
                held+=dt
            else:
                held=0.
            if held>=.2:
                status="goal_reached"
            else:
                H,g=guided_pbds_objective(env,q,v,qr,vr,ar,params)
                lb,ub=acceleration_bounds(q,v,lo,hi,dt,params)
                a=solve_joint_qp(H,g,rows.A,rows.b,lb,ub,backend=args.backend,warm=warm)
                warm=a.copy()
                residual=float(np.min(rows.A@a-rows.b)) if rows.n_active else np.nan
                for frac in (.5,1.):
                    tau=frac*dt
                    z=q+tau*v+.5*tau*tau*a
                    cd,cp=geom.clearance(z)
                    predicted_hits=geom.penetrations()
                    if predicted_hits:
                        contact_pair, depth = predicted_hits[0]
                        raise RuntimeError(f"predicted penetration at {contact_pair}, d={1000*depth:.3f}mm")
                    if cd<args.margin-args.clearance_tol:
                        raise RuntimeError(f"rejected predicted step at {cp}, d={1000*cd:.3f}mm")
                qnext=q+dt*v+.5*dt*dt*a
                vnext=v+dt*a
        except RuntimeError as exc:
            status="stopped: "+str(exc)
        log["h1_min"].append(np.nan if rows is None else rows.min_h1)
        log["active"].append(0 if rows is None else rows.n_active)
        log["qp_residual"].append(residual)
        if k%max(1,round(1./dt))==0 or status!="timeout":
            print(f"t={k*dt:.2f}s, e_goal={1000*np.max(e):.2f}mm, clearance={1000*d:.2f}mm")
        if status!="timeout":
            break
        q,v=qnext,vnext
    return _finish(log,status,goal,args)


def physics(env,goal,source,args):
    """Replay a verified reference with the position servo, monitoring actual state."""
    geom=DrawerCollisionGeometry(env,margin=args.margin,activation_distance=.06)
    dt_sim=float(env.model.opt.timestep)
    log={k:[] for k in ("t","q","v","q_ref","theta","point_error","clearance","closest_pair")}
    rt=np.asarray(source["t"])*args.replay_scale
    rq=np.asarray(source["q"])
    steps=int(np.ceil((rt[-1]+2.)/dt_sim))
    sub=max(1,round(args.dt/dt_sim))
    status="timeout"
    held=0.
    pending=None
    t0=float(env.data.time)
    for k in range(steps+1):
        t=float(env.data.time)-t0
        qr=np.array([np.interp(t,rt,rq[:,j]) for j in range(23)])
        if k%sub==0 or k==steps or pending is not None:
            q,v=map(lambda x:np.asarray(x).reshape(23).copy(),env.state())
            theta=float(env.drawer_state()[0])
            d,pair,e,hits=_record(log,t,q,v,qr,theta,env,geom,goal)
            if pending or hits or d<args.margin-args.clearance_tol or abs(theta-goal["theta"])>.001:
                status="stopped: "+str(pending or f"clearance/contact/drawer movement at {pair}, {1000*d:.3f}mm")
                break
            if t>=rt[-1] and np.max(e)<=args.goal_tol and np.max(np.abs(v))<=.08:
                held+=sub*dt_sim
            else:
                held=0.
            if held>=.2:
                status="goal_reached"
                break
        if k==steps:
            break
        prev=float(env.data.time)
        env.step_position(qr)
        if not np.isclose(float(env.data.time)-prev,dt_sim,atol=1e-9,rtol=1e-5):
            pending="step_position does not advance exactly one physics step"
        elif geom.penetrations(env.data):
            pending=f"physics contact penetration: {geom.penetrations(env.data)[0]}"
    return _finish(log,status,goal,args)


def plot(data,name):
    import matplotlib.pyplot as plt
    from research.plot_utils import set_plot_style,save_figure
    set_plot_style()
    fig,ax=plt.subplots(2,1,figsize=(86/25.4,82/25.4),sharex=True)
    t=data["t"]
    for i,label in enumerate(("Palm","Index","Middle","Ring","Thumb")):
        ax[0].plot(t,1000*data["point_error"][:,i],lw=.9,label=label)
    ax[0].set_ylabel("Point error (mm)")
    ax[0].legend(ncol=2,frameon=False)
    ax[1].plot(t,1000*data["clearance"],lw=.9)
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
    p.add_argument("--mode",choices=("plan","guided","physics"),default="plan")
    p.add_argument("--source",choices=("guided","plan"),default="guided",
                   help="Physics reference source. plan is conventional tracking, not guided SafePBDS.")
    p.add_argument("--backend",choices=("osqp","scipy"),default="osqp")
    p.add_argument("--margin",type=float,default=DEFAULT_MARGIN)
    p.add_argument("--clearance-tol",type=float,default=.0002)
    p.add_argument("--goal-tol",type=float,default=.003)
    p.add_argument("--activation-distance",type=float,default=.10)
    p.add_argument("--dt",type=float,default=.02)
    p.add_argument("--speed-scale",type=float,default=1.)
    p.add_argument("--replay-scale",type=float,default=2.)
    p.add_argument("--time-limit",type=float,default=120.)
    p.add_argument("--rrt-step",type=float,default=.12)
    p.add_argument("--resolution",type=float,default=.025)
    p.add_argument("--iterations",type=int,default=4000)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--plot",action="store_true")
    p.add_argument("--show",action="store_true")
    args=p.parse_args()
    if args.dt<=0 or args.replay_scale<1 or not 0<args.speed_scale<=1:
        p.error("Invalid time scaling.")
    goal=load_approach_goal(args.data,args.candidate)
    # Keep the user's V2.3B/V2.3C1 scene constructor parameters.
    env=ArmHandDrawerEnv(available_fingers=tuple(goal["fingers"]))
    initialize(env,goal)
    if not np.allclose(env.point_positions(goal["q_goal"]),goal["point_targets"],atol=5e-5):
        raise ValueError("Candidate FK mismatch. Match the scene/robot ordering.")
    out=RESEARCH/"results"/EXPERIMENT
    out.mkdir(parents=True,exist_ok=True)
    tag=f"candidate_{args.candidate:02d}"
    routefile=out/f"plan_{tag}.npz"
    name=f"{args.mode}_{tag}"
    if args.mode=="plan":
        data=plan(env,goal,args,routefile)
    else:
        route=load_plan(routefile,goal,args)
        if args.mode=="guided":
            data=guided(env,goal,route,args)
        else:
            if args.source=="plan":
                source=route
            else:
                with np.load(out/f"guided_{tag}.npz",allow_pickle=False) as f:
                    source={k:f[k].copy() for k in f.files}
                if str(source["status"])!="goal_reached":
                    raise RuntimeError(f"Guided approach status: {source['status'].item()}. "
                                       "Regenerate the guided run before physics replay.")
                if (not np.allclose(source["q"][0],goal["q_start"],atol=1e-6)
                        or not np.allclose(source["goal_q"],goal["q_goal"],atol=1e-6)
                        or not np.allclose(source["goal_points"],goal["point_targets"],atol=1e-6)
                        or not np.isclose(float(source["margin"]),args.margin)):
                    raise ValueError("Guided output does not match current route/goal/margin.")
            name=f"physics_{args.source}_{tag}"
            data=physics(env,goal,source,args)
        np.savez_compressed(out/f"{name}.npz",**data)
    print("status:",str(data["status"]))
    print("min sampled capped clearance [mm]:",1000*float(np.min(data["clearance"])))
    print("final max point error [mm]:",1000*float(np.max(data["point_error"][-1])))
    if args.plot:
        plot(data,name)
    if args.show:
        import mujoco.viewer
        env.reset(data["q"][-1])
        env.set_drawer_for_inspection(data["theta"][-1])
        mujoco.viewer.launch(env.model,env.data)


if __name__=="__main__":
    main()
