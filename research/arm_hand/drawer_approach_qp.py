"""Euclidean autonomous SafePBDS specialization with joint and collision ECBFs.

Assembles the complete weighted PBDS objective, not an Euclidean postfilter.
The default solver is scipy SLSQP; optional OSQP backend if installed.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint


@dataclass
class ApproachParameters:
    kp: float = 25.
    kd: float = 10.
    kp_q: float = 12.
    kd_q: float = 7.
    posture_weight: float = .0025
    point_weights: tuple = (1., 1., 1., 1., .4)
    joint_poles: tuple = (4., 4.)
    max_accel_arm: float = 8.
    max_accel_hand: float = 20.
    max_vel_arm: float = .8
    max_vel_hand: float = 1.5
    fd_time: float = 1e-4


def pbds_objective(env,q,v,goal,p):
    """Return H,g in 0.5*a^T H a + g^T a."""
    target = np.asarray(goal["point_targets"]).reshape(5,3)
    qgoal = np.asarray(goal["q_goal"]).reshape(23)
    x = np.asarray(env.point_positions(q)).reshape(5,3)
    J = np.asarray(env.point_jacobians(q)).reshape(15,23)
    if np.linalg.norm(v) < 1e-10:
        Jdotv = np.zeros(15)
    else:
        eps = p.fd_time / max(1.,np.max(np.abs(v)))
        Jp = np.asarray(env.point_jacobians(q+eps*v)).reshape(15,23)
        Jm = np.asarray(env.point_jacobians(q-eps*v)).reshape(15,23)
        Jdotv = ((Jp-Jm)/(2*eps))@v
    desired = -p.kp*(x-target).ravel()-p.kd*(J@v)
    a_q = -p.kp_q*(q-qgoal)-p.kd_q*v
    W = np.repeat(np.asarray(p.point_weights),3)
    H = J.T@(W[:,None]*J) + p.posture_weight*np.eye(23)
    g = J.T@(W*(Jdotv-desired)) - p.posture_weight*a_q
    return H,g


def acceleration_bounds(q,v,lo,hi,dt,p):
    """Exact box combination: joint ECBFs, acceleration/velocity, next q bounds."""
    k1,k2=p.joint_poles
    amax=np.r_[np.full(7,p.max_accel_arm),np.full(16,p.max_accel_hand)]
    vmax=np.r_[np.full(7,p.max_vel_arm),np.full(16,p.max_vel_hand)]
    lb=np.maximum.reduce([
        -amax,
        (-vmax-v)/dt,
        -(k1+k2)*v-k1*k2*(q-lo),
        2*(lo-q-dt*v)/dt**2,
    ])
    ub=np.minimum.reduce([
        amax,
        (vmax-v)/dt,
        -(k1+k2)*v+k1*k2*(hi-q),
        2*(hi-q-dt*v)/dt**2,
    ])
    if np.any(lb > ub+1e-9):
        i=int(np.argmax(lb-ub))
        raise RuntimeError(f"Infeasible joint/velocity/accel bounds at joint {i}: {lb[i]:g}>{ub[i]:g}")
    return lb,np.maximum(lb,ub)


def solve_joint_qp(H,g,A,b,lb,ub,backend="scipy",warm=None):
    """Strict feasibility check, no slack or silent fallback."""
    H=(np.asarray(H)+np.asarray(H).T)*.5
    g=np.asarray(g)
    n=len(g)
    A=np.asarray(A,dtype=float).reshape(-1,n)
    b=np.asarray(b,dtype=float).reshape(-1)
    lb,ub=np.asarray(lb),np.asarray(ub)
    norm=np.linalg.norm(A,axis=1)
    zero=norm<1e-10
    if np.any(b[zero]>1e-7):
        raise RuntimeError("Infeasible zero-gradient collision row.")
    A,b,norm=A[~zero],b[~zero],norm[~zero]
    AS=A/norm[:,None] if len(b) else A
    bS=b/norm if len(b) else b
    # Scale objective to avoid small overall SI-scale coefficients.
    scale=max(float(np.max(np.diag(H))),1e-8)
    HS,gS=H/scale,g/scale
    x0=np.clip(np.linalg.solve(H,-g) if warm is None else warm,lb,ub)
    if backend=="osqp":
        import osqp
        from scipy.sparse import csc_matrix, vstack, eye
        solver=osqp.OSQP()
        M=vstack((csc_matrix(AS),eye(n,format="csc")),format="csc")
        solver.setup(P=csc_matrix(HS),q=gS,A=M,
                     l=np.r_[bS,lb],u=np.r_[np.full(len(bS),np.inf),ub],
                     verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=10000)
        solver.warm_start(x=x0)
        res=solver.solve()
        if res.info.status_val not in (1,2):
            raise RuntimeError("OSQP: "+str(res.info.status))
        a=np.asarray(res.x)
    elif backend=="scipy":
        constraints=[LinearConstraint(AS,bS,np.inf)] if len(bS) else []
        res=minimize(lambda a:.5*a@HS@a+gS@a,x0,
                     jac=lambda a:HS@a+gS,method="SLSQP",
                     constraints=constraints,bounds=Bounds(lb,ub),
                     options=dict(ftol=1e-10,maxiter=120,disp=False))
        if not res.success:
            raise RuntimeError("QP: "+str(res.message))
        a=np.asarray(res.x)
    else:
        raise ValueError("backend must be scipy or osqp")
    if not np.all(np.isfinite(a)):
        raise RuntimeError("Nonfinite QP acceleration.")
    violation=max(float(np.max(lb-a)),float(np.max(a-ub)),
                  float(np.max(bS-AS@a)) if len(bS) else -np.inf)
    if violation>1e-5:
        raise RuntimeError(f"QP constraint violation: {violation:g} in scaled rows")
    return a
