"""Independent numerical checks; no scene, MuJoCo, or hardware required."""
import numpy as np
from research.arm_hand.drawer_contact import radial_task
from research.arm_hand.drawer_manipulation_qp import (
    ContactParameters, pullback, manipulation_objective
)


class TestTask:
    e = np.array([1.,0.,0.])
    t = np.array([0.,1.,0.])
    radius = np.array([.022,.022,.022])
    points = np.array([[-.030,-.025,.001],[-.031,0.,0.],[-.029,.025,-.001]])
    J = np.zeros((3,3,23))
    for i in range(3):
        J[i,:,3*i:3*i+3] = np.eye(3)*.2

    def evaluate(self,q,theta):
        x = self.points+np.einsum("kij,j->ki",self.J,q)
        d,J,n,axial = radial_task(x,self.J,theta*self.e,self.t,self.e,self.radius)
        return d,J,x,self.J,n,axial

    def check_region(self,n,axial):
        assert np.all(n@self.e<-.3)


def main():
    task = TestTask()
    q = np.zeros(23)
    theta = .001
    v = np.linspace(-.04,.04,23)
    td = .006
    eps = 1e-5
    d,J,x,_,_,_ = task.evaluate(q,theta)
    zp = task.evaluate(q+eps*v,theta+eps*td)
    zm = task.evaluate(q-eps*v,theta-eps*td)
    fd = (zp[0]-zm[0])/(2*eps)
    np.testing.assert_allclose(fd,J@np.r_[v,td],atol=1e-10)
    bias = ((zp[1]-zm[1])/(2*eps))@np.r_[v,td]
    np.testing.assert_allclose(bias,(zp[0]-2*d+zm[0])/eps**2,atol=2e-7)
    rng = np.random.default_rng(1)
    a = rng.normal(size=23)
    W = np.array([1.,2.,3.])
    desired = np.array([.1,-.2,.3])
    H,g = pullback(J[:,:-1],bias,desired,W)
    np.testing.assert_allclose(H@a+g,J[:,:-1].T@(W*(J[:,:-1]@a+bias-desired)),atol=1e-12)
    p = ContactParameters()
    c = x.mean(axis=0)
    H,g,A,b,d,h1 = manipulation_objective(task,q,v,theta,td,q,c,p)
    assert np.linalg.eigvalsh(H).min()>0
    np.testing.assert_allclose(A,J[:,:-1])
    k1,k2 = p.contact_poles
    np.testing.assert_allclose(A@a-b,
        J[:,:-1]@a+bias+(k1+k2)*(J@np.r_[v,td])+k1*k2*(d+p.penetration),atol=1e-8)
    H0,g0,*_ = manipulation_objective(task,q,np.zeros(23),theta,0.,q,c,p,pulling=True)
    H1,g1,*_ = manipulation_objective(task,q,np.zeros(23),theta,0.,q,c+.006*task.e,p,pulling=True)
    np.testing.assert_allclose(H0,H1)
    delta = -np.linalg.solve(H1,g1)+np.linalg.solve(H0,g0)
    assert task.e@(task.J.mean(axis=0)@delta)>0
    print("PASS: mixed q/theta derivative, second derivative, PBDS pullback, ECBF residual, pull reference")


if __name__ == "__main__":
    main()
