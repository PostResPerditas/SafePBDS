"""Independent numerical tests for V2.3C1 objective, constraints and solver."""
import numpy as np
from research.arm_hand.drawer_approach_geometry import ecbf_rows
from research.arm_hand.drawer_approach_qp import (
    ApproachParameters, pbds_objective, acceleration_bounds, solve_joint_qp
)


class LinearEnv:
    def __init__(self):
        self.J=np.random.default_rng(1).normal(size=(15,23))*.05
    def point_positions(self,q): return (self.J@q).reshape(5,3)
    def point_jacobians(self,q): return self.J.reshape(5,3,23)


def test_objective():
    env=LinearEnv()
    rng=np.random.default_rng(2)
    q=rng.normal(size=23)*.1
    v=rng.normal(size=23)*.05
    goal=dict(q_goal=np.zeros(23),point_targets=np.zeros((5,3)))
    p=ApproachParameters()
    H,g=pbds_objective(env,q,v,goal,p)
    assert np.linalg.eigvalsh(H).min()>0
    a=rng.normal(size=23)*.2
    z=rng.normal(size=23)
    W=np.repeat(p.point_weights,3)
    a_des=-p.kp*(env.J@q)-p.kd*(env.J@v)
    aq=-p.kp_q*q-p.kd_q*v
    def cost(x):
        e=env.J@x-a_des
        return .5*(W*e)@e+.5*p.posture_weight*np.sum((x-aq)**2)
    eps=1e-6
    assert np.isclose((cost(a+eps*z)-cost(a-eps*z))/(2*eps),(H@a+g)@z,rtol=1e-6)
    lb,ub=acceleration_bounds(q,v,-np.ones(23),np.ones(23),.02,p)
    ac=solve_joint_qp(H,g,np.empty((0,23)),np.empty(0),lb,ub)
    assert np.all(ac>=lb-1e-5) and np.all(ac<=ub+1e-5)


def test_joint_qp_not_euclidean_projection():
    H=np.diag([1.,4.])
    g=np.array([-2.,-8.])
    # a1+a2 <= 2. Nominal [2,2]; weighted optimum [.4,1.6].
    A=np.array([[-1.,-1.]])
    b=np.array([-2.])
    a=solve_joint_qp(H,g,A,b,-10*np.ones(2),10*np.ones(2))
    assert np.allclose(a,[.4,1.6],atol=1e-5),a
    try:
        solve_joint_qp(H,g,A,np.array([100.]),-np.ones(2),np.ones(2))
        raise AssertionError("Infeasible QP should fail.")
    except RuntimeError:
        pass


def test_ecbf():
    J=np.array([[1.,0.]])
    v=np.array([-.01,0.])
    A,b,h1=ecbf_rows(J,np.array([.004]),np.array([.002]),v,.002,(4.,4.))
    assert np.allclose(A,J)
    assert np.allclose(h1,-.002)
    assert np.allclose(b,.046)
    a=solve_joint_qp(np.eye(2),np.array([1.,0.]),A,b,-2*np.ones(2),2*np.ones(2))
    assert np.allclose(a,[.046,0.],atol=1e-5)


if __name__=="__main__":
    test_objective()
    test_joint_qp_not_euclidean_projection()
    test_ecbf()
    print("PASS: PBDS objective derivative, joint bounds, active weighted QP, infeasible QP, ECBF rows.")
