from pathlib import Path
import copy
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj

from .robot_env import (
    ArmHandEnv,
    build_scene as build_robot_scene,
    get_id,
    FINGERS
)


RESEARCH_DIR = Path(__file__).resolve().parents[1]

ASSET_DIR = (
    RESEARCH_DIR
    / "third_party/metaworld"
    / "metaworld/assets/objects"
)

MODEL_DIR = Path(__file__).resolve().parent / "models"

TRAVEL = 0.16
GOAL = 0.08

DRAWER_BASE = np.array([
    0.70, 0.0, 0.35
])

DRAWER_MASS = 0.40

JOINT_NAME = "goal_slidey"

HANDLE_GEOM = "research_handle_bar"

HANDLE_SITE = "research_handle_site"


def xml_vector(x):

    return " ".join(
        f"{v:.10g}" for v in x
    )

def append_drawer_assets(root):

    path = (
        ASSET_DIR
        / "assets/drawer_dependencies.xml"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    dependencies = ET.parse(path).getroot()

    robot_asset = root.find("asset")

    robot_default = root.find("default")

    # Import drawer-specific defaults only.
    # Do not import the original compiler.
    for default in dependencies.findall("default"):

        for child in default:

            robot_default.append(
                copy.deepcopy(child)
            )

    # Import material and mesh resources.
    for asset in dependencies.findall("asset"):

        for item in asset:

            item = copy.deepcopy(item)

            if item.tag == "mesh":

                mesh_name = Path(
                    item.attrib["file"]
                ).name

                mesh_path = (
                    ASSET_DIR
                    / "meshes/drawer"
                    / mesh_name
                ).resolve()

                if not mesh_path.exists():

                    raise FileNotFoundError(
                        mesh_path
                    )

                item.set(
                    "file", str(mesh_path)
                )

            robot_asset.append(item)

def build_drawer_scene(
    base_position=DRAWER_BASE,
    travel=TRAVEL,
    drawer_mass=DRAWER_MASS,
    damping=2.0,
    frictionloss=0.15,
    handle_friction=1.2,
    available_fingers=("ff", "mf", "rf")
):

    available_fingers = tuple(available_fingers)

    if (
        not available_fingers
        or len(set(available_fingers))
            != len(available_fingers)
        or not set(available_fingers)
            <= set(FINGERS)
    ):

        raise ValueError(
            "Invalid available finger set"
        )

    if min(travel, drawer_mass) <= 0:
        raise ValueError("Invalid drawer parameters")

    if min(damping, frictionloss, handle_friction) < 0:
        raise ValueError("Invalid friction/damping")

    # 1. Reuse the validated arm-hand scene.
    tree = ET.parse(build_robot_scene())
    root = tree.getroot()

    root.set("model", "panda_allegro_drawer")

    append_drawer_assets(root)

    world = root.find("worldbody")

    # Hide old virtual approach target markers.
    for site in world.findall("site"):

        if site.get("name", "").startswith("target_"):

            site.set("rgba", "0 0 0 0")

    # 2. Read the original drawer body.
    source = (
        ASSET_DIR / "assets/drawer.xml"
    )

    drawer_root = copy.deepcopy(
        ET.parse(source).getroot().find("body")
    )

    drawer_root.set(
        "name", "research_drawer_root"
    )

    drawer_root.set(
        "pos", xml_vector(base_position)
    )

    # Rotation about world Z: -90 degrees.
    drawer_root.set(
        "quat",
        "0.7071067812 0 0 -0.7071067812"
    )

    world.append(drawer_root)

    moving_body = drawer_root.find(
        ".//body[@name='drawer_link']"
    )

    # 3. Positive drawer opening coordinate.
    joint = moving_body.find(
        f"joint[@name='{JOINT_NAME}']"
    )

    joint.set("axis", "0 -1 0")
    joint.set("range", f"0 {travel}")
    joint.set("ref", "0")
    joint.set("limited", "true")

    joint.set("damping", str(damping))

    joint.set(
        "frictionloss", str(frictionloss)
    )

    # 4. Visual meshes should not add duplicate mass.
    for geom in drawer_root.iter("geom"):

        if "mesh" in geom.attrib:

            geom.set("mass", "0")

            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    # Scale only the moving collision geometry mass.
    collision_geoms = [
        geom for geom in moving_body.findall("geom")
        if geom.get("class") == "drawer_col"
    ]

    original_mass = sum(
        float(geom.get("mass", "0"))
        for geom in collision_geoms
    )

    if original_mass <= 0:
        raise RuntimeError("Invalid original mass")

    bar = None

    for i, geom in enumerate(collision_geoms):

        mass = float(geom.get("mass"))

        geom.set(
            "mass",
            str(mass * drawer_mass / original_mass)
        )

        geom.set(
            "name", f"drawer_collision_{i}"
        )

        # Original horizontal handle capsule.
        if (
            geom.get("type") == "capsule"
            and np.allclose(
                np.fromstring(
                    geom.get("pos"), sep=" "
                ),
                [0, -0.15, 0]
            )
        ):

            bar = geom

    if bar is None:
        raise RuntimeError("Handle bar not found")

    bar.set("name", HANDLE_GEOM)

    bar.set(
        "friction",
        f"{handle_friction} 0.005 0.0001"
    )

    # 5. Add an explicit object-side handle frame.
    bar_pos = np.fromstring(
        bar.get("pos"), sep=" "
    )

    radius, half_length = np.fromstring(
        bar.get("size"), sep=" "
    )

    ET.SubElement(
        moving_body,
        "site",
        name=HANDLE_SITE,
        pos=xml_vector(bar_pos),
        size="0.003",
        rgba="0.1 0.4 0.9 1"
    )

    # Candidate surface markers on the inner
    # side of the horizontal handle.
    if len(available_fingers) == 1:

        offsets = np.array([0.0])

    else:

        # Keep the outer fingertips inside the handle's two side supports.
        offsets = np.linspace(
            -0.5 * half_length,
             0.5 * half_length,
            len(available_fingers)
        )

    for finger, offset in zip(
        available_fingers, offsets
    ):

        p = bar_pos + np.array([
            offset, radius, 0.0
        ])

        ET.SubElement(
            moving_body,
            "site",
            name=f"interaction_{finger}",
            pos=xml_vector(p),
            size="0.003",
            rgba="0.1 0.8 0.3 1"
        )

    # 6. Fixed pedestal supporting the cabinet.
    height = float(base_position[2])

    if height > 0:

        ET.SubElement(
            drawer_root,
            "geom",
            name="drawer_stand",
            type="box",
            pos=f"0 0 {-height/2}",
            size=f"0.13 0.12 {height/2}",
            rgba="0.65 0.65 0.65 1",
            contype="1",
            conaffinity="1",
            group="0",
            mass="0"
        )

    # 7. Extend robot keyframes by one passive joint.
    for key in root.findall("./keyframe/key"):

        for attr in ("qpos", "qvel"):

            if attr in key.attrib:

                key.set(
                    attr,
                    key.get(attr) + " 0"
                )

    # No actuator is added for the drawer.

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    path = (
        MODEL_DIR / "panda_allegro_drawer.xml"
    )

    tree.write(path, encoding="unicode")

    return path

class ArmHandDrawerEnv(ArmHandEnv):

    def __init__(
        self,
        base_position=DRAWER_BASE,
        available_fingers=("ff", "mf", "rf"),
        **scene_options
    ):

        self.available_fingers = tuple(
            available_fingers
        )

        path = build_drawer_scene(
            base_position=base_position,
            available_fingers=self.available_fingers,
            **scene_options
        )

        super().__init__(scene_path=path)

        self.drawer_jid = get_id(
            self.model,
            mj.mjtObj.mjOBJ_JOINT,
            JOINT_NAME
        )

        self.drawer_qadr = int(
            self.model.jnt_qposadr[
                self.drawer_jid
            ]
        )

        self.drawer_dadr = int(
            self.model.jnt_dofadr[
                self.drawer_jid
            ]
        )

        self.drawer_body_id = get_id(
            self.model,
            mj.mjtObj.mjOBJ_BODY,
            "drawer_link"
        )

        self.handle_gid = get_id(
            self.model,
            mj.mjtObj.mjOBJ_GEOM,
            HANDLE_GEOM
        )

        self.handle_sid = get_id(
            self.model,
            mj.mjtObj.mjOBJ_SITE,
            HANDLE_SITE
        )

        self.interaction_sites = {
            finger: get_id(
                self.model,
                mj.mjtObj.mjOBJ_SITE,
                f"interaction_{finger}"
            )
            for finger in self.available_fingers
        }

        # Geometric inspection only.
        self.theta_min, self.theta_max = (
            self.model.jnt_range[
                self.drawer_jid
            ]
        )

    def drawer_state(self):

        return (
            float(
                self.data.qpos[self.drawer_qadr]
            ),
            float(
                self.data.qvel[self.drawer_dadr]
            )
        )

    def drawer_axis(self):

        return self.data.xaxis[
            self.drawer_jid
        ].copy()

    def handle_pose(self):

        return (
            self.data.site_xpos[
                self.handle_sid
            ].copy(),
            self.data.site_xmat[
                self.handle_sid
            ].reshape(3, 3).copy()
        )

    def handle_geometry(self):

        center = self.data.geom_xpos[
            self.handle_gid
        ].copy()

        R = self.data.geom_xmat[
            self.handle_gid
        ].reshape(3, 3)

        return {
            "center": center,
            "bar_axis": R[:, 2].copy(),
            "opening_axis": self.drawer_axis(),
            "radius": float(
                self.model.geom_size[
                    self.handle_gid, 0
                ]
            ),
            "half_length": float(
                self.model.geom_size[
                    self.handle_gid, 1
                ]
            )
        }

    def interaction_points(self):

        return {
            finger: self.data.site_xpos[sid].copy()
            for finger, sid
            in self.interaction_sites.items()
        }

    def set_drawer_for_inspection(self, theta):

        if not (
            self.theta_min
            <= theta
            <= self.theta_max
        ):

            raise ValueError(
                "Drawer state outside joint limits"
            )

        self.data.qpos[self.drawer_qadr] = theta

        self.data.qvel[self.drawer_dadr] = 0.0

        mj.mj_forward(
            self.model, self.data
        )

    def object_contact_records(self):

        records = self.contact_records(
            read_force=True
        )

        object_contacts = []

        for item in records:

            bodies = item["body_names"]

            is_drawer = [
                b in (
                    "research_drawer_root",
                    "drawercase_link",
                    "drawer_link"
                )
                for b in bodies
            ]

            is_robot = [
                b.startswith("robot-")
                for b in bodies
            ]

            if any(is_drawer) and any(is_robot):

                object_contacts.append(item)

        return object_contacts


