"""Pure numerical tests for RRT-Connect, time scaling and moving PBDS objective."""
from types import SimpleNamespace
import numpy as np
from research.arm_hand.drawer_rrt import plan_rrt_connect,quintic_reference,densify
from research.arm_hand.drawer_guided_qp import guided_pbds_objective


def test_rrt():
    lo=np.zeros(2)
    hi=np.ones(2)
    q0=np.array([.1,.1])
    qg=np.array([.9,.9])
    def valid(q):
        return np.all((q>=0)&(q<=1)) and not (.35<=q[0]<=.65 and .20<=q[1]<=.8)
    path,dense,stats=plan_rrt_connect(
        q0,qg,lo,hi,valid,seed=7,step=.12,edge_resolution=.02,
        max_iterations=1000,time_limit=5.,shortcut_attempts=50
    )
    assert stats["mode"]=="rrt_connect",stats
    assert np.allclose(path[0],q0) and np.allclose(path[-1],qg)
    assert all(valid(x) for x in dense)
    ref=quintic_reference(path,dt=.02,vmax=np.full(2,.25),amax=np.full(2,1.))
    assert np.allclose(ref["q"][[0,-1]],np.array([q0,qg]))
    assert np.allclose(ref["v"][[0,-1]],0.)
    assert np.allclose(ref["a"][[0,-1]],0.)
    assert np.max(abs(ref["v"]))<=.25+1e-8
    assert np.max(abs(ref["a"]))<=1.+1e-8
    assert all(valid(x) for x in ref["q"])
    direct,_,stats2=plan_rrt_connect(q0,qg,lo,hi,lambda q:True)
    assert stats2["mode"]=="direct_edge" and len(direct)==2
    print("PASS: RRT-Connect, direct edge, shortcut checks, quintic path/velocity/acceleration")


def test_moving_pbds():
    rng=np.random.default_rng(7)
    mat=rng.normal(size=(15,23))*.05
    class Env:
        def point_positions(self,q):
            return (mat@q+.01*np.sin(q[:15])).reshape(5,3)
        def point_jacobians(self,q):
            J=mat.copy()
            J[np.arange(15),np.arange(15)]+=.01*np.cos(q[:15])
            return J.reshape(5,3,23)
    p=SimpleNamespace(fd_time=1e-4,kp=25.,kd=10.,kp_q=12.,kd_q=7.,
                      point_weights=(1.,1.,1.,1.,.4),posture_weight=.0025)
    qr,vr,ar=(rng.normal(size=23)*.1 for _ in range(3))
    H,g=guided_pbds_objective(Env(),qr,vr,qr,vr,ar,p)
    assert np.allclose(np.linalg.solve(H,-g),ar,atol=1e-8),np.linalg.solve(H,-g)-ar
    assert np.linalg.eigvalsh(H).min()>0
    print("PASS: moving-reference PBDS exact feedforward at zero tracking error")


if __name__=="__main__":
    test_rrt()
    test_moving_pbds()
