"""Collision geometry for fixed-drawer pre-contact planning, using MuJoCo."""
from dataclasses import dataclass
import numpy as np

DEFAULT_MARGIN = 0.002
SELF_CLEARANCE_MARGIN = 0.001


@dataclass
class GeometryRows:
    A: np.ndarray
    b: np.ndarray
    clearance: float  # Capped from above by activation_distance
    min_h1: float
    closest_pair: str
    n_active: int
    env_h1: float = float("inf")


def ecbf_rows(J, d, Jdot_v, v, margin, poles=(4., 4.)):
    """J: (m,n), d: (m,), Jdot_v: (m,), v: (n,), return A a >= b."""
    J = np.asarray(J, dtype=float)
    d = np.asarray(d, dtype=float)
    h = d - margin
    rate = J @ v
    k1, k2 = poles
    return J, -Jdot_v - (k1 + k2)*rate - k1*k2*h, rate + k1*h


class DrawerCollisionGeometry:
    """Actual robot-environment geoms, not the kinematic fingertip markers.

    Uses signed distances for pairs selected by collision masks/explicit pairs.
    Nearby enabled self-collision pairs can also contribute ECBF rows.
    """
    def __init__(self, env, margin=DEFAULT_MARGIN, activation_distance=.06,
                 poles=(4., 4.), fd_time=2e-4, exclude_pairs=()):
        import mujoco
        self.mj = mujoco
        self.env, self.m, self.data = env, env.model, env.kin_data
        self.margin, self.cutoff = float(margin), float(activation_distance)
        self.poles, self.fd_time = tuple(poles), float(fd_time)
        if not 0 <= self.margin < self.cutoff:
            raise ValueError("Need 0 <= margin < activation distance.")
        m = self.m
        if hasattr(env, "dadr"):
            self.dadr = np.asarray(env.dadr, dtype=int).reshape(-1)
        else:
            if m.nv != 24:
                raise ValueError("Specify robot dadr in robot_env.")
            self.dadr = np.delete(np.arange(m.nv), int(env.drawer_dadr))
        _, vel = env.state()
        if (self.dadr.size != 23 or len(np.unique(self.dadr)) != 23
                or not np.allclose(env.data.qvel[self.dadr], np.asarray(vel).reshape(-1))):
            raise ValueError("Velocity address order mismatch.")
        
        # Drawer velocity and position addresses.
        self.drawer_dadr = int(env.drawer_dadr)

        joint_ids = np.flatnonzero(
            self.m.jnt_dofadr == self.drawer_dadr
        )

        if len(joint_ids) != 1:
            raise ValueError("Cannot identify drawer joint")

        self.drawer_qadr = int(
            self.m.jnt_qposadr[joint_ids[0]]
        )

        body_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            for i in range(m.nbody)
        ]
        self.robot = np.array([
            body_names[int(b)].startswith("robot-") for b in m.geom_bodyid
        ], dtype=bool)
        if not self.robot.any():
            raise ValueError("No robot-* bodies; inspect geom classifier.")
        self.names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
            for i in range(m.ngeom)
        ]
        ct, ca = m.geom_contype, m.geom_conaffinity
        explicit = {tuple(sorted((int(a), int(b)))) for a,b in
                    zip(m.pair_geom1, m.pair_geom2)}
        excluded = {frozenset(pair) for pair in exclude_pairs}
        pairs = []
        for a in np.flatnonzero(self.robot):
            for b in np.flatnonzero(~self.robot):
                if tuple(sorted((int(a), int(b)))) not in explicit and not (
                        (int(ct[a]) & int(ca[b])) or (int(ct[b]) & int(ca[a]))):
                    continue
                if frozenset((self.names[a], self.names[b])) in excluded:
                    continue
                # Two geoms rigidly welded to the same body cannot change clearance.
                if m.body_weldid[m.geom_bodyid[a]] == m.body_weldid[m.geom_bodyid[b]]:
                    continue
                pairs.append((int(a), int(b)))
        self.pairs = pairs
        if not pairs:
            raise ValueError("No monitored robot-environment collision geometry pairs.")
        print("monitored robot-environment pairs:", len(pairs))

    def update(self, q, theta=None):
        self.env.update_kinematics(q)

        if theta is None:
            theta = self.env.data.qpos[self.drawer_qadr]

        self.data.qpos[self.drawer_qadr] = float(theta)

        self.mj.mj_fwdPosition(self.m, self.data)

    def pair_name(self, pair):
        return f"{self.names[pair[0]]} / {self.names[pair[1]]}"

    def _distance(self, pair, cutoff, broadphase=False):
        a,b = pair
        # Bounding spheres provide a cheap sufficient test for distant pairs.
        # Planes and other unbounded/zero-radius geoms bypass it.
        if broadphase:
            ra,rb = self.m.geom_rbound[[a,b]]
            if ra > 0 and rb > 0:
                if np.linalg.norm(self.data.geom_xpos[a]-self.data.geom_xpos[b]) > ra+rb+cutoff:
                    return cutoff, None
        seg = np.zeros(6)
        d = float(self.mj.mj_geomDistance(self.m, self.data, a, b, cutoff, seg))
        if not np.isfinite(d):
            raise RuntimeError(f"Nonfinite geom distance: {self.pair_name(pair)}")
        return d, seg

    def _gradient(self, pair, d, seg):
        """Positive-separation witness-point derivative, evaluated at fixed theta."""
        a,b = pair
        delta = seg[3:] - seg[:3]
        length = np.linalg.norm(delta)
        if d <= 0 or length <= 1e-10:
            raise RuntimeError(f"Distance gradient undefined: {self.pair_name(pair)}, d={d:g}")
        if abs(length-d) > max(2e-4, .02*d):
            raise RuntimeError(f"Inconsistent positive distance/witness segment: {self.pair_name(pair)}")
        normal = delta / length
        ja = np.zeros((3,self.m.nv))
        jb = np.zeros((3,self.m.nv))
        self.mj.mj_jac(self.m, self.data, ja, None, seg[:3], int(self.m.geom_bodyid[a]))
        self.mj.mj_jac(self.m, self.data, jb, None, seg[3:], int(self.m.geom_bodyid[b]))
        return (normal @ (jb-ja))[self.dadr]

    def _joint_gradient(self, pair, d, seg):
        """Distance Jacobian with respect to [q, theta]."""

        a, b = pair

        delta = seg[3:] - seg[:3]
        length = np.linalg.norm(delta)

        if d <= 0.0 or length <= 1e-10:
            raise RuntimeError(
                f"Invalid distance gradient: "
                f"{self.pair_name(pair)}, d={d}"
            )

        if abs(length - d) > max(2e-4, 0.02 * d):
            raise RuntimeError(
                f"Inconsistent witness points: "
                f"{self.pair_name(pair)}"
            )

        normal = delta / length

        Ja = np.zeros((3, self.m.nv))
        Jb = np.zeros((3, self.m.nv))

        self.mj.mj_jac(
            self.m,
            self.data,
            Ja,
            None,
            seg[:3],
            int(self.m.geom_bodyid[a])
        )

        self.mj.mj_jac(
            self.m,
            self.data,
            Jb,
            None,
            seg[3:],
            int(self.m.geom_bodyid[b])
        )

        J_full = normal @ (Jb - Ja)

        return np.r_[
            J_full[self.dadr],
            J_full[self.drawer_dadr]
        ]

    def _active(self, q, self_cutoff=0., theta=None):
        self.update(q, theta)
        pairs, ds, js = [], [], []
        candidates = [(pair, self.cutoff) for pair in self.pairs]
        if self_cutoff:
            candidates.extend((pair, self_cutoff) for pair in self.self_contacts(self_cutoff))
        for pair, cutoff in candidates:
            d, seg = self._distance(pair, cutoff, broadphase=True)
            if d >= cutoff:
                continue
            if d <= 0.0:
                raise RuntimeError(f"Nonpositive modeled clearance: {self.pair_name(pair)}, d={d:g} m")
            pairs.append(pair)
            ds.append(d)
            js.append(self._gradient(pair, d, seg))
        return pairs, np.asarray(ds), np.asarray(js).reshape(-1,23)

    def _gradients_same_pairs(self, q, pairs):
        self.update(q)
        js = []
        for pair in pairs:
            d,seg = self._distance(pair, max(2*self.cutoff,.12))
            if d >= max(2*self.cutoff,.12):
                raise RuntimeError(f"Pair left FD distance range: {self.pair_name(pair)}")
            js.append(self._gradient(pair,d,seg))
        return np.asarray(js).reshape(-1,23)

    def rows(self, q, v, *, self_cutoff=0.):
        """Use the same geom pair at q +/- epsilon*v for directional FD."""
        q,v = np.asarray(q).reshape(23),np.asarray(v).reshape(23)
        pairs,d,J = self._active(q, self_cutoff)
        if not len(pairs):
            return GeometryRows(np.empty((0,23)), np.empty(0), self.cutoff,
                                float("inf"), "outside cutoff", 0)
        if np.linalg.norm(v) < 1e-10:
            Jdotv = np.zeros(len(pairs))
        else:
            eps = self.fd_time / max(1.,np.max(np.abs(v)))
            try:
                jp = self._gradients_same_pairs(q + eps*v, pairs)
                jm = self._gradients_same_pairs(q - eps*v, pairs)
                Jdotv = ((jp-jm)/(2*eps)) @ v
            finally:
                self.update(q)
        is_self = np.array([self.robot[a] and self.robot[b] for a, b in pairs])
        margins = np.where(is_self, SELF_CLEARANCE_MARGIN, self.margin)
        A,b,h1 = ecbf_rows(J,d,Jdotv,v,margins,self.poles)
        env_indices = np.flatnonzero(~is_self)
        clearance, closest = self.cutoff, "outside cutoff"
        if len(env_indices):
            idx = env_indices[np.argmin(d[env_indices])]
            clearance, closest = float(d[idx]), self.pair_name(pairs[idx])
        return GeometryRows(A,b,clearance,float(np.min(h1)),closest,len(pairs))

    def _moving_pair_geometry(self, q, theta, pairs):
        self.update(q, theta)

        distances = []
        gradients = []

        cutoff = max(2.0 * self.cutoff, 0.12)

        for pair in pairs:
            d, seg = self._distance(pair, cutoff)

            if d >= cutoff:
                raise RuntimeError(
                    f"Pair outside FD range: "
                    f"{self.pair_name(pair)}"
                )

            distances.append(d)

            gradients.append(
                self._joint_gradient(pair, d, seg)
            )

        return (
            np.asarray(distances),
            np.asarray(gradients).reshape(-1, 24)
        )

    def rows_moving(
        self,
        q,
        v,
        theta,
        theta_dot,
        theta_ddot=0.0,
        *,
        self_cutoff=0.0,
        environment_buffer=False
    ):
        """
        ECBF for moving drawer geometry.

        Decision variable:
            robot acceleration, 23-dimensional.
        """

        pairs, _, _ = self._active(q, self_cutoff, theta)

        if not pairs:
            return GeometryRows(
                np.empty((0, 23)),
                np.empty(0),
                self.cutoff,
                float("inf"),
                "outside cutoff",
                0
            )

        zvel = np.r_[v, theta_dot]

        eps = self.fd_time / max(
            1.0, np.max(np.abs(zvel))
        )

        try:
            d, J = self._moving_pair_geometry(
                q, theta, pairs
            )

            _, Jp = self._moving_pair_geometry(
                q + eps * v,
                theta + eps * theta_dot,
                pairs
            )

            _, Jm = self._moving_pair_geometry(
                q - eps * v,
                theta - eps * theta_dot,
                pairs
            )

        finally:
            self.update(q, theta)

        # First-order total distance derivative.
        rate = J @ zvel

        # Second-order geometric contribution.
        Jdot_z = ((Jp - Jm) / (2.0 * eps)) @ zvel

        Jq = J[:, :-1]
        Jtheta = J[:, -1]

        # Different safety margins for environment
        # and robot self-collision pairs.
        is_self = np.array([
            self.robot[a] and self.robot[b]
            for a, b in pairs
        ], dtype=bool)

        margins = np.where(
            is_self,
            SELF_CLEARANCE_MARGIN,
            self.margin
        )

        h = d - margins

        k1, k2 = self.poles

        A = Jq

        b = (
            -Jdot_z
            -Jtheta * theta_ddot
            -(k1 + k2) * rate
            -k1 * k2 * h
        )

        h1 = rate + k1 * h

        if environment_buffer:
            # Begin damping the approach before reaching the barrier. Keep
            # the original ECBF lower bound whenever it is stronger.
            buffer = np.clip((.004 - d) / .0008, 0., 1.)
            buffer = np.where(is_self, 0., buffer**2 * (3. - 2. * buffer))
            brake = (80. * (self.margin + .0005 - d) - 18. * rate
                     - Jdot_z - Jtheta * theta_ddot)
            b = b + buffer * np.maximum(brake - b, 0.)

        # Report environment clearance separately.
        env_indices = np.flatnonzero(~is_self)

        clearance = self.cutoff
        closest = "outside cutoff"

        if len(env_indices):
            idx = env_indices[
                np.argmin(d[env_indices])
            ]

            clearance = float(d[idx])
            closest = self.pair_name(pairs[idx])

        return GeometryRows(
            A,
            b,
            clearance,
            float(np.min(h1)),
            closest,
            len(pairs),
            float(np.min(h1[env_indices], initial=np.inf))
        )

    def clearance_from_data(self, data, cutoff):
        """Exact environment clearance below cutoff in a physical state."""
        a, b = np.asarray(self.pairs).T
        ra, rb = self.m.geom_rbound[a], self.m.geom_rbound[b]
        center_distance = np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b], axis=1)
        nearby = (ra <= 0.) | (rb <= 0.) | (center_distance <= ra + rb + cutoff)
        closest = "outside cutoff"
        for i, j in zip(a[nearby], b[nearby]):
            d = self.mj.mj_geomDistance(self.m, data, int(i), int(j), cutoff, None)
            if d < cutoff:
                cutoff, closest = float(d), self.pair_name((i, j))
        return cutoff, closest

    def clearance(self, q, theta=None):
        """Exact queried distances below cutoff; return cutoff if all are farther."""
        self.update(q, theta)
        best, closest = self.cutoff, "outside cutoff"
        for pair in self.pairs:
            d,_ = self._distance(pair,self.cutoff,broadphase=True)
            if d < best:
                best,closest = d,self.pair_name(pair)
        return best,closest

    def self_contacts(self, cutoff=SELF_CLEARANCE_MARGIN):
        """Query self-contact distances below cutoff in the kinematic state."""
        margins = self.m.geom_margin
        original = margins[self.robot].copy()
        distances = {}
        try:
            # Ask the collision detector for near contacts as well as overlaps.
            margins[self.robot] = np.maximum(original, cutoff)
            self.mj.mj_collision(self.m, self.data)
            for con in self.data.contact[:self.data.ncon]:
                a, b = int(con.geom1), int(con.geom2)
                if min(a, b) < 0 or not (self.robot[a] and self.robot[b]) or con.dist >= cutoff:
                    continue
                pair = tuple(sorted((a, b)))
                distances[pair] = min(distances.get(pair, np.inf), float(con.dist))
        finally:
            margins[self.robot] = original
            self.mj.mj_collision(self.m, self.data)
        return distances

    def penetrations(self, data=None, tol=1e-4):
        """All enabled physical robot contacts, including self-collision."""
        if data is None:
            data = self.data
        hits=[]
        for i in range(data.ncon):
            c=data.contact[i]
            a,b=int(c.geom1),int(c.geom2)
            if min(a,b)<0 or not (self.robot[a] or self.robot[b]):
                continue
            if c.dist < -tol:
                hits.append((self.pair_name((a,b)),float(c.dist)))
        return sorted(hits,key=lambda item:item[1])
