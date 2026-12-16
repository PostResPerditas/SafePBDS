"""Time-varying point and joint targets for the existing Euclidean PBDS QP."""
import numpy as np


def _point_data(env,q,v,fd_time):
    x=np.asarray(env.point_positions(q)).reshape(15)
    J=np.asarray(env.point_jacobians(q)).reshape(15,23)
    if np.linalg.norm(v)<1e-10:
        jd_v=np.zeros(15)
    else:
        eps=fd_time/max(1.,np.max(np.abs(v)))
        jp=np.asarray(env.point_jacobians(q+eps*v)).reshape(15,23)
        jm=np.asarray(env.point_jacobians(q-eps*v)).reshape(15,23)
        jd_v=((jp-jm)/(2*eps))@v
    return x,J,jd_v


def guided_pbds_objective(env,q,v,qr,vr,ar,p):
    """Moving task reference: x_r=f(qr), dx_r=J(qr)vr, ddx_r=J(qr)ar+Jdot*vr."""
    x,J,jdv=_point_data(env,q,v,p.fd_time)
    xr,Jr,jdrv=_point_data(env,qr,vr,p.fd_time)
    task_acc=Jr@ar+jdrv+p.kp*(xr-x)+p.kd*(Jr@vr-J@v)
    joint_acc=ar+p.kp_q*(qr-q)+p.kd_q*(vr-v)
    W=np.repeat(np.asarray(p.point_weights),3)
    H=J.T@(W[:,None]*J)+p.posture_weight*np.eye(23)
    g=J.T@(W*(jdv-task_acc))-p.posture_weight*joint_acc
    return H,g
