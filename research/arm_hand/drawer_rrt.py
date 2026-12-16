"""Discrete collision-checked RRT-Connect and rest-to-rest joint references."""
from dataclasses import dataclass
from time import monotonic
import numpy as np


@dataclass
class Tree:
    nodes: list
    parent: list
    from_start: bool

    def append(self, x, parent):
        self.nodes.append(x.copy())
        self.parent.append(parent)
        return len(self.nodes)-1

    def path(self, idx):
        p=[]
        while idx>=0:
            p.append(self.nodes[idx])
            idx=self.parent[idx]
        return p[::-1]


def edge_samples(q1,q2,resolution=.025):
    """Maximum absolute joint-coordinate increment, including both endpoints."""
    if resolution<=0:
        raise ValueError("resolution must be positive")
    n=max(1,int(np.ceil(np.max(np.abs(q2-q1))/resolution)))
    return np.linspace(q1,q2,n+1)


def densify(path,resolution=.02):
    path=np.asarray(path)
    return np.concatenate([edge_samples(a,b,resolution)[:-1]
                           for a,b in zip(path[:-1],path[1:])]
                          + [path[-1:]],axis=0)


def plan_rrt_connect(q0,qg,lo,hi,valid,*,seed=7,step=.12,
                     edge_resolution=.025,max_iterations=4000,
                     time_limit=120.,shortcut_attempts=50):
    """Plan in normalized joint coordinates, checking actual q along edges.

    valid(q) must implement all desired joint and collision checks.
    This finite-resolution planner is not a continuous collision certificate.
    """
    q0,qg,lo,hi=map(lambda x:np.asarray(x,dtype=float).reshape(-1),(q0,qg,lo,hi))
    span=hi-lo
    if np.any(span<=0) or step<=0 or max_iterations<1 or time_limit<=0:
        raise ValueError("Invalid RRT parameters")
    if np.any(q0<lo-1e-8) or np.any(q0>hi+1e-8) or np.any(qg<lo-1e-8) or np.any(qg>hi+1e-8):
        raise ValueError("Endpoint outside joint limits")
    start=monotonic()
    checks=0
    rng=np.random.default_rng(seed)
    s=(q0-lo)/span
    g=(qg-lo)/span

    def q(x): return lo+span*x

    def v(x):
        nonlocal checks
        checks+=1
        return bool(valid(q(x)))

    def expired(): return monotonic()-start>time_limit

    validation_resolution = edge_resolution * .5

    def edge(a,b):
        samples=edge_samples(q(a),q(b),validation_resolution)
        for x in samples[1:]:
            if expired() or not v((x-lo)/span):
                return False
        return True

    if not v(s): raise RuntimeError("RRT start is invalid")
    if not v(g): raise RuntimeError("RRT goal is invalid")
    path=None
    mode="rrt_connect"
    if edge(s,g):
        path=[s,g]
        mode="direct_edge"
        it=0
    else:
        A=Tree([s],[-1],True)
        B=Tree([g],[-1],False)

        def extend(tree,target):
            nodes=np.asarray(tree.nodes)
            idx=int(np.argmin(np.linalg.norm(nodes-target,axis=1)))
            x=nodes[idx]
            r=np.linalg.norm(target-x)
            if r<1e-10: return idx,True
            z=target if r<=step else x+(step/r)*(target-x)
            if not edge(x,z): return None,False
            return tree.append(z,idx),r<=step

        for it in range(1,max_iterations+1):
            if expired(): break
            chance=rng.random()
            if chance<.10:
                target=B.nodes[0]
            elif chance<.65:
                # Bias toward the corridor connecting the two root states;
                # retain uniform sampling on remaining iterations.
                z=rng.random()
                target=np.clip((1-z)*s+z*g+rng.normal(0,.12,size=len(s)),0,1)
            else:
                target=rng.random(len(s))
            idx,reached=extend(A,target)
            if idx is not None:
                target2=A.nodes[idx]
                while not expired():
                    jdx,joined=extend(B,target2)
                    if jdx is None: break
                    if joined:
                        ap,bp=A.path(idx),B.path(jdx)
                        if A.from_start:
                            path=ap+bp[-2::-1]
                        else:
                            path=bp+ap[-2::-1]
                        break
                if path is not None: break
            A,B=B,A
    if path is None:
        raise RuntimeError(f"RRT found no route within budget; state checks={checks}, "
                           f"elapsed={monotonic()-start:.1f}s")
    # Shortcut only if the replacement edge is checked.
    for _ in range(shortcut_attempts):
        if expired() or len(path)<3: break
        i,j=sorted(rng.choice(len(path),2,replace=False))
        if j-i>1 and edge(path[i],path[j]):
            path=path[:i+1]+path[j:]
    Q=np.array([q(x) for x in path])
    Q[0]=q0
    Q[-1]=qg
    dense=densify(Q,validation_resolution)
    # Recheck the final route with the same resolution used for tree edges.
    for x in dense:
        checks+=1
        if not valid(x):
            raise RuntimeError("Route failed denser final collision verification")
    return Q,dense,dict(mode=mode,iterations=it,state_checks=checks,
                        wall_time=monotonic()-start)


def quintic_reference(path,*,dt=.02,vmax=None,amax=None,min_duration=.35,speed_scale=1.):
    """Rest-to-rest, no corner cutting; each segment follows its straight edge."""
    path=np.asarray(path,dtype=float)
    if path.ndim!=2 or len(path)<2 or dt<=0 or not 0<speed_scale<=1:
        raise ValueError("Invalid path/time scaling")
    n=path.shape[1]
    vmax=np.full(n,.3) if vmax is None else np.asarray(vmax).reshape(n)
    amax=np.full(n,1.) if amax is None else np.asarray(amax).reshape(n)
    if np.any(vmax<=0) or np.any(amax<=0):
        raise ValueError("Invalid velocity/acceleration limits")
    q=[path[0].copy()]; v=[np.zeros(n)]; a=[np.zeros(n)]
    for x,y in zip(path[:-1],path[1:]):
        d=y-x
        T=max(min_duration,1.875*np.max(np.abs(d)/vmax),
              np.sqrt(5.774*np.max(np.abs(d)/amax)))/speed_scale
        steps=max(1,int(np.ceil(T/dt)))
        T=steps*dt
        for k in range(1,steps+1):
            u=k/steps
            f=10*u**3-15*u**4+6*u**5
            fd=(30*u**2-60*u**3+30*u**4)/T
            fdd=(60*u-180*u**2+120*u**3)/T**2
            q.append(x+f*d); v.append(fd*d); a.append(fdd*d)
    return dict(t=np.arange(len(q))*dt,q=np.asarray(q),v=np.asarray(v),a=np.asarray(a))
