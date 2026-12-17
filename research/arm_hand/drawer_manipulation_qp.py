"""V2.3C2/C3: Euclidean PBDS scalar distance + centroid + contact ECBF."""
from dataclasses import dataclass
import numpy as np
from .drawer_approach_qp import ApproachParameters


@dataclass
class ContactParameters(ApproachParameters):
    kp: float = 25.
    kd: float = 10.
    kp_q: float = 2.
    kd_q: float = 3.
    posture_weight: float = .001
    max_vel_arm: float = .18
    max_vel_hand: float = .35
    max_accel_arm: float = 1.
    max_accel_hand: float = 2.
    distance_target: float = -.001
    penetration: float = .003
    centroid_weight: float = 1.
    contact_poles: tuple = (8., 8.)


def pullback(J, bias, desired, W):
    """Return H,g for 1/2 ||J a + bias - desired||^2_W."""
    J, W = np.asarray(J), np.asarray(W)
    return J.T @ (W[:, None]*J), J.T @ (W*(bias-desired))


def manipulation_objective(task, q, v, theta, theta_dot, q0, centroid_ref,
                           p, pulling=False):
    d, J, x, Jx, n, axial = task.evaluate(q, theta)
    task.check_region(n, axial)
    zvel = np.r_[v, theta_dot]
    eps = p.fd_time / max(1., np.max(np.abs(zvel)))
    _, Jp, _, Jxp, _, _ = task.evaluate(q+eps*v, theta+eps*theta_dot)
    _, Jm, _, Jxm, _, _ = task.evaluate(q-eps*v, theta-eps*theta_dot)
    # Relative distance derivative; object acceleration is not controlled/known.
    rate = J @ zvel
    bias = ((Jp-Jm)/(2*eps)) @ zvel
    Jq = J[:, :-1]
    desired = -p.kp*(d-p.distance_target)-p.kd*rate
    H, g = pullback(Jq, bias, desired, np.ones(len(d)))

    # C2 maintains only transverse centroid; C3 also drives opening progress.
    P = np.eye(3) if pulling else np.eye(3)-np.outer(task.e, task.e)
    c, Jc = x.mean(axis=0), Jx.mean(axis=0)
    bc = ((Jxp.mean(axis=0)-Jxm.mean(axis=0))/(2*eps)) @ v
    ac = -p.kp*P@(c-centroid_ref)-p.kd*P@(Jc@v)
    Hc, gc = pullback(P@Jc, P@bc, ac, np.full(3, p.centroid_weight))
    aq = -p.kp_q*(q-q0)-p.kd_q*v
    H = H+Hc+p.posture_weight*np.eye(len(q))
    g = g+gc-p.posture_weight*aq

    k1, k2 = p.contact_poles
    h = d+p.penetration
    b = -bias-(k1+k2)*rate-k1*k2*h
    return H, g, Jq, b, d, rate+k1*h
