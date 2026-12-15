from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj


REPO_DIR = Path(__file__).resolve().parents[2]

SOURCE_XML = (
    REPO_DIR / "models/robot/panda_allegro_pbds.xml"
)

MODEL_DIR = Path(__file__).resolve().parent / "models"

FINGERS = ("ff", "mf", "rf", "th")

POINT_NAMES = (
    "palm", "ff_tip", "mf_tip", "rf_tip", "th_tip"
)

DT = 0.002
PLAN_DT = 0.02


def get_id(model, obj_type, name):

    idx = mj.mj_name2id(model, obj_type, name)

    if idx < 0:
        raise ValueError(f"Unknown model item: {name}")

    return idx


def build_scene():

    tree = ET.parse(SOURCE_XML)
    root = tree.getroot()

    compiler = root.find("compiler")

    meshdir = compiler.get("meshdir", "")

    compiler.set(
        "meshdir",
        str((SOURCE_XML.parent / meshdir).resolve())
    )

    root.find("option").set("timestep", str(DT))

    # Simplify physical position-control tests.
    for body in root.find("worldbody").iter("body"):
        body.set("gravcomp", "1")

    # Use Panda-style velocity feedback on the arm position servos.
    for i in range(1, 8):
        actuator = root.find(f"./actuator/position[@joint='robot-joint{i}']")
        actuator.set("kv", str(0.1 * float(actuator.attrib["kp"])))

    # White background.
    asset = root.find("asset")

    for texture in list(asset.findall("texture")):
        if texture.get("type") == "skybox":
            asset.remove(texture)

    ET.SubElement(
        asset, "texture",
        type="skybox",
        builtin="gradient",
        rgb1="1 1 1",
        rgb2="1 1 1",
        width="128",
        height="768"
    )

    world = root.find("worldbody")

    # Visual-only floor.
    ET.SubElement(
        world, "geom",
        name="research_floor",
        type="plane",
        size="2 2 0.05",
        rgba="0.94 0.94 0.94 1",
        contype="0",
        conaffinity="0"
    )

    # Target markers do not produce contacts.
    for name in POINT_NAMES:

        ET.SubElement(
            world, "site",
            name=f"target_{name}",
            pos="0 0 0",
            size="0.007",
            rgba="0.95 0.45 0.05 0.8",
            group="0"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    path = MODEL_DIR / "approach.xml"

    tree.write(path, encoding="unicode")

    return path

class ArmHandEnv:

    def __init__(self, scene_path=None):

        if scene_path is None:
            scene_path = build_scene()

        self.model = mj.MjModel.from_xml_path(
            str(scene_path)
        )

        self.data = mj.MjData(self.model)

        # Independent FK and Jacobian query data.
        self.kin_data = mj.MjData(self.model)

        self.joint_names = [
            f"robot-joint{i}"
            for i in range(1, 8)
        ] + [
            f"robot-{finger}j{j}"
            for finger in FINGERS
            for j in range(4)
        ]

        self.joint_ids = np.array([
            get_id(
                self.model,
                mj.mjtObj.mjOBJ_JOINT,
                name
            )
            for name in self.joint_names
        ])

        self.qadr = self.model.jnt_qposadr[
            self.joint_ids
        ]

        self.dadr = self.model.jnt_dofadr[
            self.joint_ids
        ]

        self.nq = len(self.joint_ids)

        assert self.nq == 23

        # Resolve actuator order by its joint transmission.
        actuator_ids = []

        for jid in self.joint_ids:

            ids = np.flatnonzero(
                (
                    self.model.actuator_trntype
                    == mj.mjtTrn.mjTRN_JOINT
                )
                & (
                    self.model.actuator_trnid[:, 0]
                    == jid
                )
            )

            if len(ids) != 1:
                raise RuntimeError(
                    f"Invalid actuator mapping: {jid}"
                )

            actuator_ids.append(ids[0])

        self.actuator_ids = np.array(actuator_ids)

        self.q_min = self.model.jnt_range[
            self.joint_ids, 0
        ].copy()

        self.q_max = self.model.jnt_range[
            self.joint_ids, 1
        ].copy()

        # Palm and fingertip center geometry.
        self.palm_id = get_id(
            self.model,
            mj.mjtObj.mjOBJ_BODY,
            "robot-palm"
        )

        self.tip_geom_ids = {}

        for finger in FINGERS:

            prefix = (
                "thumb" if finger == "th" else finger
            )

            self.tip_geom_ids[finger] = get_id(
                self.model,
                mj.mjtObj.mjOBJ_GEOM,
                f"robot-{prefix}-fingertip-center-collision"
            )

        # All candidate interaction bodies.
        self.link_ids = {"palm": self.palm_id}

        for finger in FINGERS:

            for link in (
                "base", "proximal", "medial",
                "distal", "tip"
            ):

                name = f"{finger}_{link}"

                self.link_ids[name] = get_id(
                    self.model,
                    mj.mjtObj.mjOBJ_BODY,
                    f"robot-{name}"
                )

        home_id = get_id(
            self.model,
            mj.mjtObj.mjOBJ_KEY,
            "home"
        )

        mj.mj_resetDataKeyframe(
            self.model, self.data, home_id
        )

        # Ensure initial state lies within CBF margins.
        self.q_home = np.clip(
            self.data.qpos[self.qadr],
            self.q_min + 0.06,
            self.q_max - 0.06
        )

        self.reset(self.q_home)

    def reset(self, q):

        mj.mj_resetData(self.model, self.data)

        self.data.qpos[self.qadr] = q

        self.data.ctrl[self.actuator_ids] = q

        mj.mj_forward(self.model, self.data)

    def state(self):

        return (
            self.data.qpos[self.qadr].copy(),
            self.data.qvel[self.dadr].copy()
        )

    def update_kinematics(self, q):

        self.kin_data.qpos[:] = self.data.qpos

        self.kin_data.qpos[self.qadr] = (
            np.asarray(q).reshape(-1)
        )

        mj.mj_fwdPosition(
            self.model, self.kin_data
        )

    def point_positions(self, q):

        self.update_kinematics(q)

        positions = [
            self.kin_data.xpos[self.palm_id]
        ]

        positions.extend([
            self.kin_data.geom_xpos[
                self.tip_geom_ids[finger]
            ]
            for finger in FINGERS
        ])

        return np.array(positions).copy()

    def point_jacobians(self, q):

        self.update_kinematics(q)

        Jp = np.zeros((3, self.model.nv))

        jacobians = []

        mj.mj_jacBody(
            self.model,
            self.kin_data,
            Jp, None,
            self.palm_id
        )

        jacobians.append(
            Jp[:, self.dadr].copy()
        )

        for finger in FINGERS:

            Jp.fill(0.0)

            mj.mj_jacGeom(
                self.model,
                self.kin_data,
                Jp, None,
                self.tip_geom_ids[finger]
            )

            jacobians.append(
                Jp[:, self.dadr].copy()
            )

        return np.array(jacobians)

    def link_pose(self, q, name):

        self.update_kinematics(q)

        bid = self.link_ids[name]

        return (
            self.kin_data.xpos[bid].copy(),
            self.kin_data.xmat[bid]
            .reshape(3, 3).copy()
        )

    def link_jacobian(self, q, name):

        self.update_kinematics(q)

        Jp = np.zeros((3, self.model.nv))
        Jr = np.zeros((3, self.model.nv))

        mj.mj_jacBody(
            self.model,
            self.kin_data,
            Jp, Jr,
            self.link_ids[name]
        )

        return np.vstack([
            Jp[:, self.dadr],
            Jr[:, self.dadr]
        ])

    def set_targets(self, points):

        for name, p in zip(POINT_NAMES, points):

            sid = get_id(
                self.model,
                mj.mjtObj.mjOBJ_SITE,
                f"target_{name}"
            )

            self.model.site_pos[sid] = p

        mj.mj_forward(self.model, self.data)

    def step_position(self, q_ref):

        self.data.ctrl[self.actuator_ids] = q_ref

        mj.mj_step(self.model, self.data)

        mj.mj_forward(self.model, self.data)

    def step_kinematic(self, a, dt):

        q, v = self.state()

        self.data.qpos[self.qadr] = (
            q + dt*v + 0.5*dt**2*a
        )

        self.data.qvel[self.dadr] = v + dt*a

        self.data.time += dt

        mj.mj_forward(self.model, self.data)

    def contact_records(self, read_force=True):

        records = []

        for i in range(self.data.ncon):

            c = self.data.contact[i]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if min(g1, g2) < 0:
                continue

            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])

            force = np.full(6, np.nan)

            if read_force and c.efc_address >= 0:

                mj.mj_contactForce(
                    self.model, self.data,
                    i, force
                )

            records.append({
                "geom_ids": (g1, g2),
                "geom_names": (
                    self.model.geom(g1).name,
                    self.model.geom(g2).name
                ),
                "body_names": (
                    self.model.body(b1).name,
                    self.model.body(b2).name
                ),
                "position": c.pos.copy(),
                "normal": c.frame[:3].copy(),
                "distance": float(c.dist),
                "force_contact_frame": force.copy(),
                "normal_force": float(force[0]),
                "tangent_force": float(
                    np.linalg.norm(force[1:3])
                )
            })

        return records


