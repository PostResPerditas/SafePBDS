from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj

from scipy.spatial.transform import Rotation


RESEARCH_DIR = Path(__file__).resolve().parents[1]

PANDA_DIR = (
    RESEARCH_DIR
    / "third_party"
    / "mujoco_menagerie"
    / "franka_emika_panda"
)

MODEL_DIR = Path(__file__).resolve().parent / "models"

DT = 0.002
TRAVEL = 0.10
GOAL = 0.08

AXIS = np.array([-1.0, 0.0, 0.0])

TCP_OFFSET = 0.1029
APPROACH_DISTANCE = 0.045


def xml_vector(x):
    return " ".join(f"{v:.10g}" for v in x)


def get_id(model, obj_type, name):

    idx = mj.mj_name2id(
        model, obj_type, name
    )

    if idx < 0:
        raise ValueError(f"Object not found: {name}")

    return idx


def build_scene():

    source = PANDA_DIR / "panda.xml"

    # 1. Inspect the original robot.
    robot_model = mj.MjModel.from_xml_path(
        str(source)
    )

    robot_data = mj.MjData(robot_model)

    home_id = get_id(
        robot_model,
        mj.mjtObj.mjOBJ_KEY,
        "home"
    )

    mj.mj_resetDataKeyframe(
        robot_model, robot_data, home_id
    )

    mj.mj_forward(robot_model, robot_data)

    home_qpos = robot_data.qpos.copy()

    hand_id = get_id(
        robot_model,
        mj.mjtObj.mjOBJ_BODY,
        "hand"
    )

    R = robot_data.xmat[hand_id].reshape(3, 3)

    p_tcp = (
        robot_data.xpos[hand_id]
        + R @ np.array([0, 0, TCP_OFFSET])
    )

    # Place the handle below the initial TCP.
    handle_pos = (
        p_tcp + APPROACH_DISTANCE * R[:, 2]
    )

    quat = Rotation.from_matrix(R).as_quat()
    quat_wxyz = quat[[3, 0, 1, 2]]

    # 2. Parse the original Panda XML.
    tree = ET.parse(source)
    root = tree.getroot()

    root.set("model", "panda_drawer")

    compiler = root.find("compiler")

    compiler.set(
        "meshdir",
        str((PANDA_DIR / "assets").resolve())
    )

    root.find("option").set(
        "timestep", str(DT)
    )

    # Remove the original 9-DOF keyframe.
    # The new model contains 10 position variables.
    keyframe = root.find("keyframe")

    if keyframe is not None:
        root.remove(keyframe)

    world = root.find("worldbody")

    # Gravity compensation for robot bodies only.
    for body in world.iter("body"):
        body.set("gravcomp", "1")

    # 3. Add an explicit grasp TCP.
    hand = root.find(".//body[@name='hand']")

    ET.SubElement(
        hand, "site",
        name="grasp_tcp",
        pos=f"0 0 {TCP_OFFSET}",
        size="0.004",
        rgba="0.1 0.7 0.2 1"
    )

    # 4. White background and light floor.
    asset = root.find("asset")

    ET.SubElement(
        asset, "texture",
        type="skybox",
        builtin="gradient",
        rgb1="1 1 1",
        rgb2="1 1 1",
        width="128",
        height="768"
    )

    ET.SubElement(
        world, "geom",
        name="floor",
        type="plane",
        size="2 2 0.05",
        rgba="0.92 0.92 0.92 1"
    )

    # 5. Passive drawer body.
    drawer = ET.SubElement(
        world, "body",
        name="drawer",
        pos=xml_vector(handle_pos)
    )

    ET.SubElement(
        drawer, "joint",
        name="drawer_slide",
        type="slide",
        axis=xml_vector(AXIS),
        range=f"0 {TRAVEL}",
        damping="2.0",
        frictionloss="0.15"
    )

    # Moving drawer base.
    ET.SubElement(
        drawer, "geom",
        name="drawer_base",
        type="box",
        pos="0 0 -0.075",
        size="0.085 0.07 0.012",
        mass="0.4",
        rgba="0.42 0.55 0.68 1"
    )

    # Handle: aligned with the gripper TCP frame.
    ET.SubElement(
        drawer, "geom",
        name="drawer_handle",
        type="box",
        size="0.045 0.012 0.008",
        quat=xml_vector(quat_wxyz),
        mass="0.02",
        friction="1.5 0.005 0.0001",
        condim="4",
        rgba="0.25 0.28 0.32 1"
    )

    # Two handle supports, away from the grasp center.
    for sign in [-1.0, 1.0]:

        pos = (
            sign * 0.038 * R[:, 0]
            + np.array([0, 0, -0.037])
        )

        ET.SubElement(
            drawer, "geom",
            type="box",
            pos=xml_vector(pos),
            size="0.007 0.007 0.035",
            mass="0.01",
            rgba="0.3 0.3 0.3 1"
        )

    ET.SubElement(
        drawer, "site",
        name="handle_site",
        quat=xml_vector(quat_wxyz),
        size="0.004",
        rgba="0.1 0.4 0.9 1"
    )

    # 6. Visual fixed rail.
    # The slide joint determines the actual motion.
    ET.SubElement(
        world, "geom",
        name="drawer_rail",
        type="box",
        pos=xml_vector(
            handle_pos + np.array([0, 0, -0.10])
        ),
        size="0.20 0.09 0.012",
        contype="0",
        conaffinity="0",
        rgba="0.65 0.65 0.65 1"
    )

    # No drawer actuator is added.

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    path = MODEL_DIR / "panda_drawer.xml"

    tree.write(path, encoding="unicode")

    return path, home_qpos

class PhysicalDrawerEnv:

    def __init__(self):

        path, home = build_scene()

        self.model = mj.MjModel.from_xml_path(
            str(path)
        )

        self.data = mj.MjData(self.model)

        self.kin_data = mj.MjData(self.model)

        self.arm_joint_ids = np.array([
            get_id(
                self.model,
                mj.mjtObj.mjOBJ_JOINT,
                f"joint{i}"
            )
            for i in range(1, 8)
        ])

        self.arm_qadr = (
            self.model.jnt_qposadr[
                self.arm_joint_ids
            ]
        )

        self.arm_dadr = (
            self.model.jnt_dofadr[
                self.arm_joint_ids
            ]
        )

        self.arm_actuators = np.array([
            get_id(
                self.model,
                mj.mjtObj.mjOBJ_ACTUATOR,
                f"actuator{i}"
            )
            for i in range(1, 8)
        ])

        self.gripper_actuator = get_id(
            self.model,
            mj.mjtObj.mjOBJ_ACTUATOR,
            "actuator8"
        )

        drawer_joint = get_id(
            self.model,
            mj.mjtObj.mjOBJ_JOINT,
            "drawer_slide"
        )

        self.drawer_qadr = (
            self.model.jnt_qposadr[drawer_joint]
        )

        self.tcp_id = get_id(
            self.model,
            mj.mjtObj.mjOBJ_SITE,
            "grasp_tcp"
        )

        self.handle_id = get_id(
            self.model,
            mj.mjtObj.mjOBJ_SITE,
            "handle_site"
        )

        self.handle_geom = get_id(
            self.model,
            mj.mjtObj.mjOBJ_GEOM,
            "drawer_handle"
        )

        self.finger_bodies = [
            get_id(
                self.model,
                mj.mjtObj.mjOBJ_BODY,
                name
            )
            for name in [
                "left_finger",
                "right_finger"
            ]
        ]

        # Initialize original robot state.
        self.data.qpos[:len(home)] = home

        self.data.ctrl[self.arm_actuators] = (
            self.arm_q()
        )

        self.data.ctrl[self.gripper_actuator] = 255

        mj.mj_forward(self.model, self.data)

        self.kin_data.qpos[:] = self.data.qpos

        self.q_min = self.model.jnt_range[
            self.arm_joint_ids, 0
        ]

        self.q_max = self.model.jnt_range[
            self.arm_joint_ids, 1
        ]

    def arm_q(self):
        return self.data.qpos[self.arm_qadr].copy()

    def drawer_position(self):
        return float(self.data.qpos[self.drawer_qadr])

    def tcp_pose(self):

        return (
            self.data.site_xpos[self.tcp_id].copy(),
            self.data.site_xmat[self.tcp_id]
            .reshape(3, 3).copy()
        )

    def handle_pose(self):

        return (
            self.data.site_xpos[self.handle_id].copy(),
            self.data.site_xmat[self.handle_id]
            .reshape(3, 3).copy()
        )

    def forward_kinematics(self, q):

        # Use separate data to avoid modifying
        # the actual physics simulation.
        self.kin_data.qpos[self.arm_qadr] = q

        mj.mj_forward(
            self.model, self.kin_data
        )

        return (
            self.kin_data.site_xpos[self.tcp_id].copy(),
            self.kin_data.site_xmat[self.tcp_id]
            .reshape(3, 3).copy()
        )

    def contact_state(self):

        flags = np.zeros(2, dtype=bool)
        forces = np.zeros(2)

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if contact.efc_address < 0:
                continue

            g1, g2 = contact.geom1, contact.geom2

            if self.handle_geom == g1:
                other = g2
            elif self.handle_geom == g2:
                other = g1
            else:
                continue

            body = self.model.geom_bodyid[other]

            for j, finger in enumerate(
                self.finger_bodies
            ):

                if body == finger:

                    force = np.zeros(6)

                    mj.mj_contactForce(
                        self.model,
                        self.data,
                        i,
                        force
                    )

                    forces[j] += max(0.0, force[0])

        flags[:] = forces > 0.01

        return flags, forces

    def step(self, q_ref, grip):

        self.data.ctrl[self.arm_actuators] = q_ref

        self.data.ctrl[self.gripper_actuator] = grip

        mj.mj_step(self.model, self.data)

        mj.mj_forward(self.model, self.data)

