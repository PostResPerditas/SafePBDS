"""V2.3C2: local smooth fingertip/handle distance and physical contact observation."""
import numpy as np

TIP_NAMES = dict(ff="robot-ff-fingertip-collision",
                 mf="robot-mf-fingertip-collision",
                 rf="robot-rf-fingertip-collision",
                 th="robot-thumb-fingertip-collision")
HANDLE_NAME = "research_handle_bar"


def contact_pairs(fingers):
    return tuple((TIP_NAMES[f], HANDLE_NAME) for f in fingers)


def read_handle_contacts(env, fingers):
    """Columns: capped signed distance [m], normal load [N], opening force [N]."""
    import mujoco as mj
    m, data = env.model, env.data
    axis = np.asarray(env.handle_geometry()["opening_axis"], float)
    axis = axis / np.linalg.norm(axis)
    hid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, HANDLE_NAME)
    out = []
    for tip, _ in contact_pairs(fingers):
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, tip)
        if min(hid, gid) < 0:
            raise ValueError(f"Missing geometry: {tip} / {HANDLE_NAME}")
        d = mj.mj_geomDistance(m, data, gid, hid, .1, np.zeros(6))
        normal, opening = 0., 0.
        for k in range(data.ncon):
            con = data.contact[k]
            if {int(con.geom1), int(con.geom2)} != {gid, hid}:
                continue
            w = np.zeros(6)
            mj.mj_contactForce(m, data, k, w)
            f = np.asarray(con.frame).reshape(3, 3).T @ w[:3]
            if int(con.geom1) == hid:
                f = -f
            normal += max(0., w[0])
            opening += float(axis @ f)
        out.append((float(d), normal, opening))
    return np.asarray(out)


def radial_task(points, jac, center, bar_axis, opening_axis, radii):
    """Smooth side-of-cylinder distance of material centerline points.
    jac: (k,3,23), radii: handle radius + each fingertip capsule radius.
    Returns d, partial Jacobian [J_q,J_theta], outward normals, axial coordinates.
    """
    t, e = np.asarray(bar_axis), np.asarray(opening_axis)
    P = np.eye(3) - np.outer(t, t)
    rel = points - center
    radial = rel @ P
    length = np.linalg.norm(radial, axis=1)
    if np.any(length < 1e-8):
        raise RuntimeError("Local cylinder distance undefined on bar axis")
    n = radial / length[:, None]
    Jq = np.einsum("ki,kij->kj", n, jac)
    return length - radii, np.column_stack((Jq, -n @ e)), n, rel @ t


class HandleDistanceTask:
    """Freeze each initial closest centerline material point, not a world contact target.
    The exact capsule distance is separately monitored. Valid only on cylindrical side.
    """
    def __init__(self, env, q, fingers, dadr):
        import mujoco as mj
        self.env, self.mj = env, mj
        self.m, self.data = env.model, env.kin_data
        self.fingers, self.dadr = tuple(fingers), np.asarray(dadr)
        g = env.handle_geometry()
        self.c0 = np.asarray(g["center"], float).copy()
        self.t = np.asarray(g["bar_axis"], float).copy()
        self.t /= np.linalg.norm(self.t)
        self.e = np.asarray(g["opening_axis"], float).copy()
        self.e /= np.linalg.norm(self.e)
        self.theta0 = float(env.drawer_state()[0])
        self.half = float(g["half_length"])
        if abs(self.t @ self.e) > .05:
            raise ValueError("This baseline requires a transverse drawer bar")
        self.hid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, HANDLE_NAME)
        if self.hid < 0:
            raise ValueError("Missing handle geometry")
        self.gids, self.local, self.radii = [], [], []
        self.update(q)
        capsule_type = int(mj.mjtGeom.mjGEOM_CAPSULE)
        sphere_type = int(mj.mjtGeom.mjGEOM_SPHERE)
        for tip, _ in contact_pairs(fingers):
            gid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, tip)
            if gid < 0:
                raise ValueError(f"Missing fingertip geometry: {tip}")
            geom_type = int(self.m.geom_type[gid])
            if geom_type not in (capsule_type, sphere_type):
                raise ValueError(f"Expected capsule/sphere: {tip}")
            r = float(self.m.geom_size[gid, 0])
            seg = np.zeros(6)
            d = mj.mj_geomDistance(self.m, self.data, gid, self.hid, .1, seg)
            delta = seg[3:] - seg[:3]
            length = np.linalg.norm(delta)
            if not 0 < d < .1 or abs(length-d) > .0002:
                raise RuntimeError(f"Cannot initialize positive witness for {tip}: {d:g}")
            # First geom witness is on tip; subtract radius along tip->handle normal.
            centerline = seg[:3] - r * delta / length
            R = self.data.geom_xmat[gid].reshape(3, 3)
            local = R.T @ (centerline - self.data.geom_xpos[gid])
            half = float(self.m.geom_size[gid, 1]) if geom_type == capsule_type else 0.
            projected = np.array([0., 0., np.clip(local[2], -half, half)])
            if np.linalg.norm(local-projected) > .001:
                raise RuntimeError(f"Unexpected capsule witness for {tip}: {local}")
            self.gids.append(gid)
            self.local.append(projected)
            self.radii.append(float(g["radius"]) + r)
        self.radii = np.asarray(self.radii)
        d, _, _, _, _, _ = self.evaluate(q, self.theta0)
        exact = self.exact_distances(q)
        print("initial smooth / exact distance [mm]:", np.round(1000*d, 3),
              np.round(1000*exact, 3))
        if np.max(np.abs(d-exact)) > .002:
            raise RuntimeError("Local distance differs from actual geometry by >2 mm")

    def update(self, q):
        self.env.update_kinematics(q)
        self.mj.mj_fwdPosition(self.m, self.data)

    def exact_distances(self, q):
        self.update(q)
        return np.array([self.mj.mj_geomDistance(
            self.m, self.data, gid, self.hid, .1, np.zeros(6)) for gid in self.gids])

    def evaluate(self, q, theta):
        self.update(q)
        points, jac = [], []
        for gid, local in zip(self.gids, self.local):
            R = self.data.geom_xmat[gid].reshape(3, 3)
            p = self.data.geom_xpos[gid] + R @ local
            J = np.zeros((3, self.m.nv))
            self.mj.mj_jac(self.m, self.data, J, None, p,
                           int(self.m.geom_bodyid[gid]))
            points.append(p)
            jac.append(J[:, self.dadr])
        p, Jp = np.asarray(points), np.asarray(jac)
        c = self.c0 + (theta-self.theta0)*self.e
        d, J, n, axial = radial_task(p, Jp, c, self.t, self.e, self.radii)
        return d, J, p, Jp, n, axial

    def check_region(self, n, axial):
        if np.any(n @ self.e > -.3) or np.any(np.abs(axial) > self.half):
            raise RuntimeError("Tip left the rear cylindrical interaction region")
