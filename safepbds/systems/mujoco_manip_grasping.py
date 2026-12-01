import mujoco as mj
import numpy as np
from typing import Optional, List, Dict
import time
import torch
import enum
import json
import os
import scipy
from safepbds.utils.transforms import quaternion_to_matrix
from safepbds.systems.mujoco_utils import *
from safepbds.systems.base_system import BaseSystem
from safepbds.utils.grasping_utils import (
    compute_lstar_from_p_W_and_normals,
    compute_contact_wrenches_from_p_W_and_normals,
)
import safepbds.utils.json_utils as json_utils
import safepbds.utils.math_utils as math_utils
import copy
from scipy.spatial.transform import Rotation as R

# Hardware interface
try:
    from allegro_zmq.allegro import AllegroHandClient, AllegroCommand, AllegroMotionType

    HARDWARE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Hardware interface not available: {e}")
    HARDWARE_AVAILABLE = False

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


class FINGERS(enum.Enum):
    INDEX = 0
    MIDDLE = 1
    RING = 2
    THUMB = 3


class HAND_TYPES(enum.Enum):
    LEAP = "leap"
    ALLEGRO = "allegro"


def get_finger_link_name_template(finger: FINGERS, hand_type: HAND_TYPES):
    if hand_type == HAND_TYPES.LEAP:
        if finger == FINGERS.THUMB:
            return "hand-thumb_LINK"
        elif finger == FINGERS.INDEX:
            return "hand-LINK"
        elif finger == FINGERS.MIDDLE:
            return "hand-LINK_2"
        elif finger == FINGERS.RING:
            return "hand-LINK_3"
    elif hand_type == HAND_TYPES.ALLEGRO:
        # In combined model, allegro fingers don't have "hand-" prefix
        if finger == FINGERS.THUMB:
            return "th_LINK"
        elif finger == FINGERS.INDEX:
            return "ff_LINK"
        elif finger == FINGERS.MIDDLE:
            return "mf_LINK"
        elif finger == FINGERS.RING:
            return "rf_LINK"
    else:
        raise ValueError(f"Invalid hand type: {hand_type}")


LEAP_FINGER_LINK_NAMES = ["pip", "dip", "fingertip"]
ALLEGRO_FINGER_LINK_NAMES = ["base", "proximal", "medial", "distal", "tip"]


class MujocoManipManifoldType(enum.Enum):
    """
    Common manifold types for the PBDS computation tree
    """

    # 16D (hand-only) or 23D (arm+hand) robot joint angles
    SIGMA_SPACE = "sigma_space"
    # FINGER_LINKS_POS_ORN_SPACE = "finger_links_pos_orn_space"
    # FINGER_LINKS_AND_OBJECT_POS_ORN_SPACE = "finger_links_and_object_pos_orn_space"
    FINGER_OBJECT_CONTACTS_SPACE = (
        "finger_object_contact_space"  # output of get_object_contact_autograd
    )
    FINGER_CENTER_OBJECT_CONTACTS_SPACE = (
        "finger_center_object_contact_space"  # output of get_object_contact_autograd
    )
    # 16x2D (hand-only) or 23x2D (arm+hand) space of joint limit violations, ordered as (j0~jN)x(lb, ub). Positive = no violation
    JOINT_LIMIT_DISTANCE_SPACE = "joint_limit_space"

    FINGERTIP_CENTER_WORLD_POSE_SPACE = "fingertip_center_world_pose_space"
    # FINGERTIP_CENTER_WORLD_POSE_SPACE_S2 = "fingertip_center_world_pose_space_S2"

    FINGERTIP_PLANES_EXCLUDE_INDEX_SPACE = "fingertip_planes_exclude_INDEX_space"
    FINGERTIP_PLANES_EXCLUDE_MIDDLE_SPACE = "fingertip_planes_exclude_MIDDLE_space"
    FINGERTIP_PLANES_EXCLUDE_RING_SPACE = "fingertip_planes_exclude_RING_space"
    FINGERTIP_PLANES_EXCLUDE_THUMB_SPACE = "fingertip_planes_exclude_THUMB_space"

    # New manifold types for arm support
    ARM_JOINT_SPACE = "arm_joint_space"  # 7D arm configuration (Franka)
    # 7D end-effector pose (pos + quat)
    END_EFFECTOR_POSE_SPACE = "end_effector_pose_space"

    # FINGERTIPS_POS_ORN_SPACE = "fingertips_pos_orn_space"
    @classmethod
    def slice_pos_orn_for_fingers_links(
        cls,
        state: torch.Tensor,
        finger_indices: List[int],
        link_indices: List[int],
    ) -> torch.Tensor:
        """
        Slice the relevant positions and orientations for the given finger names and link names
        A state in FINGER_LINKS_POS_ORN_SPACE is of shape (84, 1) from 4 fingers x 3 links x (3 pos + 4 orn)
        """
        return (state.view((4, 3, 7))[:, link_indices][finger_indices]).view(-1, 1)

    @classmethod
    def slice_jac_pos_orn_for_fingers_links(
        cls, jac: torch.Tensor, finger_indices: List[int], link_indices: List[int]
    ) -> torch.Tensor:
        """
        Convert a Jacobian, which is of shape (4*3*7, 16)
        """
        return jac.view((4, 3, 7, jac.shape[-1]))[finger_indices][
            :, link_indices
        ].reshape(
            -1, jac.shape[-1]
        )  # use reshape instead of view to avoid contiguous error

    @classmethod
    def get_manifold_n(cls, manifold_type, robot_nq: int = 16) -> int:
        """Get manifold dimension

        Args:
            manifold_type: The manifold type
            robot_nq: Total robot DOF (16 for hand-only, 23 for arm+hand)

        Returns:
            int: Dimension of the manifold
        """
        if manifold_type == cls.SIGMA_SPACE:
            return robot_nq  # 16 or 23 depending on arm presence
        elif manifold_type == cls.FINGER_OBJECT_CONTACTS_SPACE:
            return 41  # 28 fingertip (4x7) + 12 link dist (4x3) + 1 palm = 41
        elif manifold_type == cls.FINGER_CENTER_OBJECT_CONTACTS_SPACE:
            return 28  # 4 fingertips x 7 values
        elif manifold_type == cls.JOINT_LIMIT_DISTANCE_SPACE:
            return robot_nq * 2  # 32 or 46 depending on arm presence
        elif manifold_type == cls.FINGERTIP_CENTER_WORLD_POSE_SPACE:
            return 28
        elif manifold_type == cls.ARM_JOINT_SPACE:
            return 7  # Franka has 7 DOF
        elif manifold_type == cls.END_EFFECTOR_POSE_SPACE:
            return 7  # 3 position + 4 quaternion
        elif "fingertip_planes_exclude_" in manifold_type.value:
            return 10
        else:
            raise ValueError(f"Invalid manifold type: {manifold_type}")


def get_finger_link_str(finger: FINGERS, link: str, hand_type: HAND_TYPES) -> str:
    name = get_finger_link_name_template(finger, hand_type)
    return name.replace("LINK", link)


class MujocoManip(BaseSystem):
    def __init__(
        self,
        config: dict,
        render_mode="human",
    ):
        self.config = config
        self.id = 0
        # Create the arena with MjSpec, see
        # https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/mjspec.ipynb
        # for example usage
        # Load the full YCB spec to get access to meshes and materials
        ycb_full_spec = mj.MjSpec.from_file(
            os.path.join(CURRENT_DIR, "../../external/YCB_sim/ycb_objects.xml")
        )

        # Create a new clean spec with only what we need
        ycb_objects_spec = mj.MjSpec()

        # Copy all assets (meshes, materials, textures) from the full spec
        # This is necessary for the mesh references to work
        # Copy textures first (materials may reference them)
        ycb_texture_dir = os.path.join(CURRENT_DIR, "../../external/YCB_sim")
        for texture in ycb_full_spec.textures:
            new_texture = ycb_objects_spec.add_texture()
            if texture.name:
                new_texture.name = texture.name

            # Handle texture file paths
            if texture.file:
                # Resolve relative paths
                if not os.path.isabs(texture.file):
                    resolved_path = os.path.normpath(
                        os.path.join(ycb_texture_dir, texture.file)
                    )
                    new_texture.file = resolved_path
                else:
                    new_texture.file = texture.file

            # Copy other texture properties (skip cubefiles to avoid 2D texture error)
            for attr in [
                "type",
                "builtin",
                "rgb1",
                "rgb2",
                "mark",
                "markrgb",
                "random",
                "width",
                "height",
            ]:
                if hasattr(texture, attr):
                    val = getattr(texture, attr)
                    if val is not None:
                        setattr(new_texture, attr, val)

        # Copy materials (may reference textures)
        for material in ycb_full_spec.materials:
            new_material = ycb_objects_spec.add_material()
            if material.name:
                new_material.name = material.name
            # Copy material properties
            for attr in [
                "emission",
                "specular",
                "shininess",
                "rgba",
                "metallic",
                "roughness",
                "reflectance",
                "texrepeat",
                "texuniform",
            ]:
                if hasattr(material, attr):
                    val = getattr(material, attr)
                    if val is not None:
                        setattr(new_material, attr, val)
            # Handle textures separately (MjStringVec is a fixed-size array)
            if hasattr(material, "textures"):
                for i, tex in enumerate(material.textures):
                    # Only copy non-empty texture refs
                    if tex and i < len(new_material.textures):
                        new_material.textures[i] = tex

        # Copy meshes with corrected paths and scale
        # The mesh files have paths like "../YCB_sim/meshes/file.msh"
        # We need to resolve them relative to the YCB_sim directory
        ycb_base_dir = os.path.join(CURRENT_DIR, "../../external/YCB_sim")
        for mesh in ycb_full_spec.meshes:
            new_mesh = ycb_objects_spec.add_mesh()
            if mesh.name:
                new_mesh.name = mesh.name
            if mesh.file:
                # Resolve the relative path from the YCB_sim directory
                if not os.path.isabs(mesh.file):
                    # The path is relative to where the XML file is
                    resolved_path = os.path.normpath(
                        os.path.join(ycb_base_dir, mesh.file)
                    )
                    new_mesh.file = resolved_path
                else:
                    new_mesh.file = mesh.file
            # Copy mesh scale if present
            if hasattr(mesh, "scale") and mesh.scale is not None:
                new_mesh.scale = mesh.scale

        # Load object based on configuration
        tabletop = self.config["sim"].get("tabletop", False)
        if tabletop:
            ycb_objects_spec.add_texture(
                type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
                rgb1=[1.0, 1.0, 1.0],
                rgb2=[1.0, 1.0, 1.0],
                width=32,
                height=32,
            )
            # The headlight fills shadows while the fixed light defines the shapes.
            headlight = ycb_objects_spec.visual.headlight
            headlight.ambient[:] = [0.30, 0.30, 0.30]
            headlight.diffuse[:] = [0.25, 0.25, 0.25]
            headlight.specular[:] = [0.05, 0.05, 0.05]
            ycb_objects_spec.worldbody.add_light(
                name="tabletop_key_light",
                pos=[0.2, -0.65, 1.5],
                dir=[0.3, 0.65, -1.3],
                diffuse=[0.55, 0.55, 0.55],
                specular=[0.12, 0.12, 0.12],
                cutoff=65,
                exponent=0,
                castshadow=True,
            )
            ycb_objects_spec.worldbody.add_geom(
                name="table",
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[0.50, 0, -0.025],
                size=[0.28, 0.32, 0.025],
                rgba=[0.55, 0.48, 0.38, 1],
            )

        if "custom_mesh" in self.config["object"] and self.config["object"][
            "custom_mesh"
        ].get("enabled", False):
            self._load_custom_mesh_object(ycb_objects_spec)
        else:
            self._load_ycb_object(ycb_objects_spec, ycb_full_spec)

        # Detect arm type and configure accordingly
        self.arm_type = self.config.get("arm_type", None)
        if self.arm_type is not None:
            self.arm_config = self.config["arm"]
            self.arm_nq = self.arm_config["num_joints"]
        else:
            self.arm_config = None
            self.arm_nq = 0

        # Add the hand model (or arm+hand model)
        self.hand_type = HAND_TYPES(self.config["hand"]["type"])
        hand_orientation = self.config["hand"].get("hand_orientation", "right")
        self.hand_nq = 16  # Always 16 for Allegro hand

        # Check if we need to load arm+hand or just hand
        if self.arm_type == "franka" and self.hand_type == HAND_TYPES.ALLEGRO:
            # Load the standalone combined Panda-Allegro model (not via MjSpec attachment)
            # This model already has the "robot-" prefix baked into all body/geom names
            panda_allegro_spec = mj.MjSpec.from_file(
                os.path.join(CURRENT_DIR, "../../models/robot/panda_allegro_pbds.xml")
            )
            # Directly attach the robot base body (robot-link0) without adding another prefix
            # Use empty strings for both prefix and suffix since the XML already has "robot-" prefix
            robot_attachment_site = ycb_objects_spec.worldbody.add_site(
                pos=[0, 0, 0], quat=[1, 0, 0, 0]
            )
            # Get the first body from worldbody (robot-link0) instead of attaching worldbody itself
            robot_base_body = panda_allegro_spec.worldbody.first_body()
            robot_attachment_site.attach_body(
                robot_base_body, "", ""
            )  # No prefix/suffix needed

            # For visualization, we still need to get the palm body for adding markers
            hand_spec = panda_allegro_spec  # Use the combined spec for finding palm
        else:
            # Original hand-only loading logic
            if self.hand_type == HAND_TYPES.LEAP:
                hand_file = f"{hand_orientation}_hand.xml"
                hand_spec = mj.MjSpec.from_file(
                    os.path.join(CURRENT_DIR, "../../models/robot", hand_file)
                )
            elif self.hand_type == HAND_TYPES.ALLEGRO:
                hand_file = f"{hand_orientation}_hand.xml"
                hand_spec = mj.MjSpec.from_file(
                    os.path.join(
                        CURRENT_DIR,
                        "../../external/mujoco_menagerie/wonik_allegro",
                        hand_file,
                    )
                )

        # Add palm frame visualization (only for hand-only mode)
        # In arm+hand mode, palm visualization should be added to the XML directly if needed
        palm_body = None
        if self.arm_type is None:
            # Only add palm visualization for hand-only mode
            for body in hand_spec.bodies:
                if body.name == "palm":
                    palm_body = body
                    break
            assert palm_body is not None, "Palm body not found in hand model!"

        if palm_body is not None:
            # Add origin marker
            palm_body.add_site(
                name="palm_origin",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[0.015, 0, 0],
                rgba=[1, 1, 0, 1],
                pos=[0, 0, 0],
            )

            # X-axis (red)
            palm_body.add_geom(
                name="palm_x_axis",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.003, 0.06, 0],
                pos=[0.06, 0, 0],
                quat=[0.707107, 0, 0.707107, 0],
                rgba=[1, 0, 0, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )
            palm_body.add_geom(
                name="palm_x_cone",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.008, 0.02, 0],
                pos=[0.13, 0, 0],
                quat=[0.707107, 0, 0.707107, 0],
                rgba=[1, 0, 0, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )

            # Y-axis (green)
            palm_body.add_geom(
                name="palm_y_axis",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.003, 0.06, 0],
                pos=[0, 0.06, 0],
                quat=[0.707107, -0.707107, 0, 0],
                rgba=[0, 1, 0, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )
            palm_body.add_geom(
                name="palm_y_cone",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.008, 0.02, 0],
                pos=[0, 0.13, 0],
                quat=[0.707107, -0.707107, 0, 0],
                rgba=[0, 1, 0, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )

            # Z-axis (blue)
            palm_body.add_geom(
                name="palm_z_axis",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.003, 0.06, 0],
                pos=[0, 0, 0.06],
                quat=[1, 0, 0, 0],
                rgba=[0, 0, 1, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )
            palm_body.add_geom(
                name="palm_z_cone",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.008, 0.02, 0],
                pos=[0, 0, 0.13],
                quat=[1, 0, 0, 0],
                rgba=[0, 0, 1, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )

            # Add Franka end-effector frame (E) visualization
            # X_EH describes pose of H in E frame, so X_HE = inv(X_EH) gives E in H frame
            from safepbds.utils.franka_config_loader import load_default_config

            franka_config = load_default_config()
            # Get X_HE which describes E frame's pose in H coordinates
            T_HE = franka_config.get_X_HE()
            p_HE = T_HE[:3, 3]  # E origin position in H coordinates
            R_HE = T_HE[:3, :3]  # Columns are E axes in H coordinates

            # E frame axes in H coordinates (columns of R_HE)
            X_E_in_H = R_HE[:, 0]  # E's X-axis in H coordinates
            Y_E_in_H = R_HE[:, 1]  # E's Y-axis in H coordinates
            Z_E_in_H = R_HE[:, 2]  # E's Z-axis in H coordinates

            # E frame origin marker (cyan sphere)
            palm_body.add_site(
                name="ee_origin",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[0.012, 0, 0],
                rgba=[0, 1, 1, 1],
                pos=list(p_HE),
            )

            # Helper to add axis.
            def add_axis_from_p_E(axis_name, axis_dir, color, axis_length=0.1):
                # We
                start_point = p_HE
                end_point = p_HE + axis_length * axis_dir

                # Main axis cylinder using fromto
                palm_body.add_geom(
                    name=f"ee_{axis_name}_axis",
                    type=mj.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.002, 0, 0],
                    fromto=list(start_point) + list(end_point),
                    rgba=color + [1],
                    contype=0,
                    conaffinity=0,
                    group=0,
                )

                # Thick end marker
                marker_end = p_HE + (axis_length + 0.015) * axis_dir
                palm_body.add_geom(
                    name=f"ee_{axis_name}_cone",
                    type=mj.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.006, 0, 0],
                    fromto=list(end_point) + list(marker_end),
                    rgba=color + [1],
                    contype=0,
                    conaffinity=0,
                    group=0,
                )

            # Add E frame axes
            add_axis_from_p_E("x", X_E_in_H, [0, 1, 1])  # Cyan for X
            add_axis_from_p_E("y", Y_E_in_H, [1, 0, 1])  # Magenta for Y
            add_axis_from_p_E("z", Z_E_in_H, [1, 0.5, 0])  # Orange for Z

        # Add the fingertip sites
        # for body in hand_spec.bodies:
        #     # Expected names are "thumb_fingertip", "fingertip", "fingertip_2", "fingertip_3"
        #     if "fingertip" in body.name:
        #         # Attach a site
        #         geom_name = body.name.replace("fingertip", "fingertip-center")
        #         body.add_geom(
        #             pos=np.array([0.2, 0, 0]),
        #             name=geom_name,
        #             type=mujoco.mjtGeom.mjGEOM_SPHERE,
        #             size=[1e-6, 1e-6, 1e-6],
        #             contype=16,  # Contacts object but not hand
        #             conaffinity=0,
        #         )

        # Attach hand to world (only for hand-only mode; arm+hand is already attached)
        if self.arm_type is None:
            # The palm body is the one that actually matches the Allegro convention
            # However, the attachment acts on the worldbody B, so we need to compensate for the
            # transform from palm to worldbody
            X_BE = np.eye(4)
            X_BE[:3, 3] = palm_body.pos
            X_BE[:3, :3] = R.from_quat(palm_body.quat, scalar_first=True).as_matrix()
            X_WE_desired = np.eye(4)
            X_WE_desired[:3, 3] = self.config["hand"]["pos"]
            X_WE_desired[:3, :3] = R.from_quat(
                self.config["hand"]["quat"], scalar_first=True
            ).as_matrix()
            X_WB = X_WE_desired @ np.linalg.inv(X_BE)
            hand_attachment_site = ycb_objects_spec.worldbody.add_site(
                pos=X_WB[:3, 3],
                quat=R.from_matrix(X_WB[:3, :3]).as_quat(scalar_first=True),
            )
            # MuJoCo 3.3.5 uses attach_body instead of attach
            hand_attachment_site.attach_body(hand_spec.worldbody, "hand-", "")

        # Add collision pairs for arm+hand configuration with object
        # Use margin=0.2 for all geoms to ensure contacts are detected at typical grasp distances
        if self.arm_type is not None and self.hand_type == HAND_TYPES.ALLEGRO:
            finger_geom_pairs = [
                # Distal geoms
                ("ff-distal", "robot-ff-distal-collision", 0.2),
                ("mf-distal", "robot-mf-distal-collision", 0.2),
                ("rf-distal", "robot-rf-distal-collision", 0.2),
                ("thumb-distal", "robot-thumb-distal-collision", 0.2),
                # Proximal geoms
                ("ff-proximal", "robot-ff-proximal-collision", 0.2),
                ("mf-proximal", "robot-mf-proximal-collision", 0.2),
                ("rf-proximal", "robot-rf-proximal-collision", 0.2),
                ("thumb-proximal", "robot-thumb-proximal-collision", 0.2),
                # Regular fingertip geoms
                ("ff-fingertip", "robot-ff-fingertip-collision", 0.2),
                ("mf-fingertip", "robot-mf-fingertip-collision", 0.2),
                ("rf-fingertip", "robot-rf-fingertip-collision", 0.2),
                ("thumb-fingertip", "robot-thumb-fingertip-collision", 0.2),
                # Fingertip-center geoms (use same margin=0.2 for consistent detection)
                ("ff-fingertip-center", "robot-ff-fingertip-center-collision", 0.2),
                ("mf-fingertip-center", "robot-mf-fingertip-center-collision", 0.2),
                ("rf-fingertip-center", "robot-rf-fingertip-center-collision", 0.2),
                (
                    "thumb-fingertip-center",
                    "robot-thumb-fingertip-center-collision",
                    0.2,
                ),
                # Palm collision
                ("palm", "robot-palm-collision", 0.2),
            ]
            for name, geom_name, margin in finger_geom_pairs:
                pair = ycb_objects_spec.add_pair()
                pair.geomname1 = geom_name
                pair.geomname2 = "object-collision"
                # The tabletop demo queries proximity with mj_geomDistance.
                # Only surface contact should produce physical forces.
                pair.margin = 0.0 if tabletop else margin
                pair.gap = pair.margin
                pair.name = f"{name}-object-pair"

        # Note: fingertip-center geoms keep contype=0 from the XML, and collision pairs
        # are used to enable collisions with the object (matching hand-only setup)

        # Compile the model
        self.model = ycb_objects_spec.compile()
        # Configure as torque control
        self.model.actuator_gaintype[:] = 0
        self.model.actuator_biastype[:] = 0
        self.model.actuator_gainprm[:] = 0.0
        self.model.actuator_gainprm[:, 0] = 1.0
        self.model.actuator_biasprm[:] = 0.0
        self.model.actuator_ctrlrange[:, 0] = -1000.0
        self.model.actuator_ctrlrange[:, 1] = 1000.0
        self.data = mj.MjData(self.model)
        self.dt = self.config["sim"]["dt"]
        self.control_hold = self.config["sim"]["control_hold"]
        self.model.opt.timestep = self.dt
        self.model.opt.gravity = np.array([0.0, 0.0, 0.0])
        # Disable warmstarting for determinism
        self.model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_WARMSTART
        # Additional deterministic settings
        self.model.opt.tolerance = 1e-8  # Stricter solver tolerance
        self.model.opt.ls_tolerance = 1e-8  # Stricter linesearch tolerance
        self.model.opt.iterations = 50  # Fixed number of iterations
        self.model.opt.ls_iterations = 20  # Fixed linesearch iterations
        # Set deterministic contact parameters
        self.model.opt.o_solimp[0] = 0.9  # Constraint impedance dmin
        self.model.opt.o_solimp[1] = 0.95  # Constraint impedance dmax
        self.model.opt.o_solimp[2] = 0.001  # Constraint impedance width
        self.model.opt.o_solref[0] = 0.002  # Constraint reference timeconst
        self.model.opt.o_solref[1] = 1.0  # Constraint reference dampratio
        self.nq = self.model.nq
        self.nv = self.model.nv

        # Get the relevant body ids
        self.object_body_id = self.data.body("object").id
        self.object_geom_id = None
        # Debug: Track all object geoms
        object_geom_ids = []
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            if body_id == self.object_body_id:
                geom_name = self.model.geom(geom_id).name
                geom_contype = self.model.geom(geom_id).contype
                geom_conaffinity = self.model.geom(geom_id).conaffinity
                if self.arm_type is not None:
                    print(
                        f"Object geom '{geom_name}' (ID={geom_id}): contype={geom_contype}, conaffinity={geom_conaffinity}"
                    )
                if geom_contype != 0:  # drop visual geoms
                    object_geom_ids.append(geom_id)
                    if self.object_geom_id is None:
                        self.object_geom_id = geom_id
        if self.arm_type is not None and len(object_geom_ids) > 1:
            print(
                f"WARNING: Found {len(object_geom_ids)} object collision geoms, only using first one (ID={self.object_geom_id})"
            )

        # Compute mesh geometric center and store transform
        self._compute_mesh_geometric_center()

        self.finger_body_ids = dict()
        self.finger_geom_ids = dict()

        # Update joint indexing based on arm presence
        if self.arm_type is not None:
            # Arm+hand mode: 7 arm joints + 16 hand joints = 23 total
            self.robot_nq = self.arm_nq + self.hand_nq
            # World has 7 DOF (free joint), then arm joints, then hand joints
            self.arm_joint_q_indices = 7 + np.arange(self.arm_nq)
            self.arm_joint_qdot_indices = 6 + np.arange(self.arm_nq)
            self.finger_joint_q_indices = 7 + self.arm_nq + np.arange(self.hand_nq)
            self.finger_joint_qdot_indices = 6 + self.arm_nq + np.arange(self.hand_nq)
        else:
            # Hand-only mode: 16 hand joints
            self.robot_nq = self.hand_nq
            # World has 7 DOF (free joint), then hand joints
            self.arm_joint_q_indices = None
            self.arm_joint_qdot_indices = None
            self.finger_joint_q_indices = 7 + np.arange(self.robot_nq)
            self.finger_joint_qdot_indices = 6 + np.arange(self.robot_nq)
        self.hand_pip_geom_ids = dict()
        self.hand_dip_geom_ids = dict()
        for finger in FINGERS:
            self.finger_geom_ids[finger] = dict()
            self.finger_body_ids[finger] = dict()
            if self.hand_type == HAND_TYPES.LEAP:
                finger_link_names = LEAP_FINGER_LINK_NAMES
            elif self.hand_type == HAND_TYPES.ALLEGRO:
                finger_link_names = ALLEGRO_FINGER_LINK_NAMES
            for link_idx, link in enumerate(finger_link_names):
                self.finger_geom_ids[finger][link] = None
                finger_link_name = get_finger_link_str(finger, link, self.hand_type)
                # Add appropriate prefix based on mode
                if self.arm_type is not None:
                    # In arm+hand mode, prefix is "robot-"
                    finger_link_name = "robot-" + finger_link_name
                else:
                    # In hand-only mode, prefix is "hand-" (added by attach_body)
                    finger_link_name = "hand-" + finger_link_name
                self.finger_body_ids[finger][link] = self.data.body(finger_link_name).id
                # Non-fingertip links have 2 geoms, one visual one collision
                # fingertip has an additional center geom
                for i in range(
                    self.model.body_geomnum[self.finger_body_ids[finger][link]]
                ):
                    geom_id = (
                        self.model.body_geomadr[self.finger_body_ids[finger][link]] + i
                    )
                    if self.hand_type == HAND_TYPES.LEAP:
                        if "center" in self.model.geom(geom_id).name:
                            self.finger_geom_ids[finger]["fingertip-center"] = geom_id
                        elif self.model.geom(geom_id).contype != 0:
                            assert self.finger_geom_ids[finger][link] is None
                            self.finger_geom_ids[finger][link] = geom_id
                            # Color
                        elif "center" not in self.model.geom(geom_id).name:
                            color = np.array([0.0, 0.0, 0.0, 1.0])
                            color[link_idx] = 1.0
                            if link_idx == 0:
                                color[-1] = 0.3
                            self.model.geom_rgba[geom_id] = color
                        else:
                            raise AssertionError
                    elif self.hand_type == HAND_TYPES.ALLEGRO:
                        # Allegro hand geoms do not have name. Thus, we use information from the corresponding body.
                        geom_name = self.model.geom(geom_id).name
                        if "center" in geom_name:
                            self.finger_geom_ids[finger]["fingertip-center"] = geom_id
                            # TODO: mark the colors
                            # color = np.array([0.0, 0.0, 0.0, 1.0])
                            # color[link_idx] = 1.0
                            # if link_idx == 0:
                            #     color[-1] = 0.3
                            # self.model.geom_rgba[geom_id] = color
                            pass
                        elif self.model.geom(geom_id).contype != 0:
                            # For arm+hand model, geoms have names we can use
                            if (
                                self.arm_type is not None
                                and "fingertip-collision" in geom_name
                            ):
                                # This is specifically the fingertip collision geom
                                self.finger_geom_ids[finger]["fingertip"] = geom_id
                            elif (
                                self.arm_type is not None
                                and "distal-collision" in geom_name
                            ):
                                # This is the distal collision geom
                                if link == "distal":
                                    self.finger_geom_ids[finger][link] = geom_id
                            elif (
                                self.arm_type is not None
                                and "proximal-collision" in geom_name
                            ):
                                # This is the proximal collision geom
                                if link == "proximal":
                                    self.finger_geom_ids[finger][link] = geom_id
                            else:
                                # Original logic for hand-only or other geoms
                                assert self.finger_geom_ids[finger][link] is None
                                self.finger_geom_ids[finger][link] = geom_id
                                if "tip" in self.model.body(body_id).name:
                                    # For hand-only mode or when we can't distinguish by name
                                    self.finger_geom_ids[finger]["fingertip"] = geom_id

                    # self.model.geom_rgba[geom_id][-1] = 1.0

        # Find palm collision geom ID for palm-object collision detection
        self.palm_geom_id = None
        palm_body_id = None
        for body_id in range(self.model.nbody):
            body_name = self.model.body(body_id).name
            if "palm" in body_name.lower():
                palm_body_id = body_id
                break

        if palm_body_id is not None:
            for geom_id in range(self.model.ngeom):
                if self.model.geom_bodyid[geom_id] == palm_body_id:
                    if self.model.geom(geom_id).contype != 0:
                        geom_name = self.model.geom(geom_id).name
                        if (
                            "collision" in geom_name.lower()
                            or "palm" in geom_name.lower()
                        ):
                            self.palm_geom_id = geom_id
                            break
                        if self.palm_geom_id is None:
                            self.palm_geom_id = geom_id

        # self.model.jnt_range is the joint limits
        # With our clean model, we can use the original logic (skip world joint)
        self.joint_q_range_torch = torch.tensor(self.model.jnt_range[1:])

        # Initialize visualizer to None before forward pass
        self.visualizer = None
        self.visualization_arrows = []

        # Optimized caching with size management
        self.fingertips_object_mjcontact_cache = {}
        self.max_contact_cache_size = 150
        # Set initial joint positions
        if self.arm_type is not None:
            # Set arm to home position
            self.data.qpos[self.arm_joint_q_indices] = self.arm_config["home_qpos"]
            self.data.qvel[self.arm_joint_qdot_indices][:] = 0.0
        # Set finger joint positions
        self.data.qpos[self.finger_joint_q_indices] = self.config["hand"]["finger_qpos"]
        self.data.qvel[self.finger_joint_qdot_indices][:] = 0.0
        # Run forward
        self.forward(data=self.data)
        self.default_data = copy.copy(self.data)
        self.contact_query_data = copy.copy(self.data)

        # Initialize viewer after forward pass so object position is updated
        if render_mode == "human":
            # Update viewer config to focus on object position
            viewer_config = self.config["sim"]["viewer"].copy()
            object_pos = self.data.body("object").xpos.copy()
            viewer_config["cam"]["lookat"] = object_pos.tolist()

            # Adjust camera distance if arm is present (zoom out more for full system view)
            if self.arm_type is not None:
                # Increase distance by 50% when arm is present to show whole system
                base_distance = viewer_config["cam"]["distance"]
                viewer_config["cam"]["distance"] = base_distance * 1.5

            self.visualizer = MuJoCoViewer(self.model, self.data, viewer_config)

        # Initialize hardware interface if enabled
        self.hardware_enabled = False
        self.hardware_client = None
        self.hardware_connected = False
        self.hardware_kp_gains = None
        self.hardware_kd_gains = None
        self.hardware_fingertip_kp_gains = None
        self.hardware_fingertip_kd_gains = None
        self.hardware_null_space_kp_gains = None
        self.hardware_null_space_kd_gains = None
        self.latest_hardware_measured_positions = None

        # Initialize arm hardware interface (Franka via Deoxys)
        self.arm_hardware_enabled = False
        self.arm_controller = None
        self.arm_hardware_control_freq = 20.0
        self.arm_command_queue = None
        self.arm_command_thread = None
        self.arm_thread_running = False

        if "hardware" in self.config and self.config["hardware"]["enabled"]:
            self._init_hardware_interface()

    def _load_ycb_object(self, ycb_objects_spec, ycb_full_spec):
        """
        Load an object from the YCB dataset.

        Args:
            ycb_objects_spec: The MjSpec to add the object to
            ycb_full_spec: The full YCB spec containing all assets

        Returns:
            object_body: The created object body
        """
        object_body = None
        object_body_name = self.config["object"]["body_name"]
        for src_body in ycb_full_spec.worldbody.find_all(mj.mjtObj.mjOBJ_BODY):
            if src_body.geoms and object_body_name == src_body.geoms[0].meshname:
                object_body = ycb_objects_spec.worldbody.add_body()
                object_body.name = "object"

                object_body.add_freejoint()
                if hasattr(src_body, "pos"):
                    object_body.pos = src_body.pos
                if hasattr(src_body, "quat"):
                    object_body.quat = src_body.quat

                for src_geom in src_body.geoms:
                    geom = object_body.add_geom()
                    for attr in [
                        "type",
                        "size",
                        "pos",
                        "quat",
                        "meshname",
                        "contype",
                        "conaffinity",
                        "rgba",
                        "material",
                        "fitscale",
                        "mass",
                        "density",
                        "group",
                        "name",
                        "condim",
                        "solmix",
                    ]:
                        if hasattr(src_geom, attr):
                            val = getattr(src_geom, attr)
                            if val is not None:
                                setattr(geom, attr, val)
                break

        if object_body is None:
            raise ValueError(f"Object {object_body_name} not found in YCB_sim")

        object_body.pos = self.config["object"]["pos"]
        object_body.quat = self.config["object"]["quat"]
        object_body.name = "object"
        for geom in object_body.geoms:
            if geom.contype != 0:
                geom.conaffinity = 3
                geom.name = "object-collision"

        return object_body

    def _load_custom_mesh_object(self, spec):
        """
        Load a custom mesh object from arbitrary file path.

        IMPORTANT: The mesh origin is assumed to be at the geometric center of the object.
        Ensure your mesh files have their origin properly centered before loading.

        Args:
            spec: The MjSpec to add the object to

        Returns:
            object_body: The created object body
        """
        custom_mesh_config = self.config["object"]["custom_mesh"]
        mesh_path = custom_mesh_config["mesh_path"]

        if not os.path.isabs(mesh_path):
            mesh_path = os.path.abspath(mesh_path)

        if not os.path.exists(mesh_path):
            raise ValueError(f"Custom mesh file not found: {mesh_path}")

        mesh_name = "custom_object_mesh"
        mesh = spec.add_mesh()
        mesh.name = mesh_name
        mesh.file = mesh_path

        if "scale" in custom_mesh_config:
            mesh.scale = custom_mesh_config["scale"]

        texture_name = None
        material_name = None

        # Manual texture specification takes priority if provided
        manual_texture_specified = False
        if "texture_path" in custom_mesh_config and custom_mesh_config["texture_path"]:
            texture_path = custom_mesh_config["texture_path"]
            if not os.path.isabs(texture_path):
                texture_path = os.path.abspath(texture_path)

            if os.path.exists(texture_path):
                print(f"Loading texture from config: {texture_path}")
                texture_name = "custom_object_texture"
                texture = spec.add_texture()
                texture.name = texture_name
                texture.type = mj.mjtTexture.mjTEXTURE_2D
                texture.file = texture_path

                material_name = "custom_object_material"
                material = spec.add_material()
                material.name = material_name
                material.textures[0] = texture_name
                material.texrepeat = [1, 1]
                print(
                    f"Created material '{material_name}' with texture '{texture_name}'"
                )
                manual_texture_specified = True

        # Auto-detect MTL file for OBJ meshes if no manual texture specified
        if not manual_texture_specified and mesh_path.lower().endswith(".obj"):
            # Try multiple MTL file naming patterns
            mtl_candidates = [
                mesh_path + ".mtl",  # 3DModel.obj.mtl
                mesh_path[:-4] + ".mtl",  # 3DModel.mtl
            ]

            mtl_path = None
            for candidate in mtl_candidates:
                if os.path.exists(candidate):
                    mtl_path = candidate
                    break

            if mtl_path:
                print(f"Found MTL file: {mtl_path}")
                # Parse MTL to extract material name and texture references
                mtl_dir = os.path.dirname(mtl_path)
                current_material = None
                with open(mtl_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("newmtl "):
                            # Material definition
                            current_material = line.split(None, 1)[1]
                        elif line.startswith("map_Kd") and current_material:
                            # Diffuse texture map
                            tex_file = line.split(None, 1)[1]
                            texture_path = os.path.join(mtl_dir, tex_file)
                            if os.path.exists(texture_path):
                                print(f"Loading texture from MTL: {texture_path}")
                                print(f"MTL material name: {current_material}")
                                texture_name = "custom_object_texture"
                                texture = spec.add_texture()
                                texture.name = texture_name
                                texture.type = mj.mjtTexture.mjTEXTURE_2D
                                texture.file = texture_path

                                # Use the material name from the MTL file
                                material_name = current_material
                                material = spec.add_material()
                                material.name = material_name
                                material.textures[0] = texture_name
                                material.texrepeat = [1, 1]
                                print(
                                    f"Created material '{material_name}' with texture '{texture_name}'"
                                )
                                break
            else:
                print(f"No MTL file found for: {mesh_path}")

        object_body = spec.worldbody.add_body()
        object_body.name = "object"
        object_body.pos = self.config["object"]["pos"]
        object_body.quat = self.config["object"]["quat"]

        object_body.add_freejoint()

        viz_geom = object_body.add_geom()
        viz_geom.type = mj.mjtGeom.mjGEOM_MESH
        viz_geom.meshname = mesh_name
        viz_geom.contype = 0
        viz_geom.conaffinity = 0
        viz_geom.group = 0
        if material_name:
            print(f"Applying material '{material_name}' to visualization geometry")
            viz_geom.material = material_name
        else:
            print("No material available, using default RGBA color")
            viz_geom.rgba = [0.8, 0.6, 0.4, 1.0]

        collision_type = custom_mesh_config.get("collision_type", "mesh")
        col_geom = object_body.add_geom()
        col_geom.name = "object-collision"

        if collision_type == "mesh":
            col_geom.type = mj.mjtGeom.mjGEOM_MESH
            col_geom.meshname = mesh_name
        elif collision_type == "box":
            col_geom.type = mj.mjtGeom.mjGEOM_BOX
            col_geom.size = custom_mesh_config.get("size", [0.05, 0.05, 0.05])
        elif collision_type == "sphere":
            col_geom.type = mj.mjtGeom.mjGEOM_SPHERE
            col_geom.size = [custom_mesh_config.get("size", [0.05])[0]]
        elif collision_type == "cylinder":
            col_geom.type = mj.mjtGeom.mjGEOM_CYLINDER
            col_geom.size = custom_mesh_config.get("size", [0.03, 0.05])

        col_geom.contype = 1
        col_geom.conaffinity = 3

        if "mass" in custom_mesh_config:
            col_geom.mass = custom_mesh_config["mass"]
        elif "density" in custom_mesh_config:
            col_geom.density = custom_mesh_config["density"]
        else:
            col_geom.mass = 0.5

        return object_body

    def _clear_cache(self):
        self.fingertips_object_mjcontact_cache = {}

    def _fast_array_hash(self, array: np.ndarray) -> int:
        """
        Generate efficient hash keys for numpy array caching.
        Optimized for different array sizes.

        CRITICAL: Must hash ALL elements to avoid collisions during finite difference
        Jacobian computation, where only one element changes at a time.
        """
        try:
            # For small to medium arrays (up to 64 elements), use direct tuple hashing
            # This ensures all elements are included in the hash
            if array.size <= 64:
                return hash(tuple(array.flatten()))
            # For large arrays, use memory view (fastest)
            else:
                # Ensure contiguous memory for faster hashing
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
                return hash(array.data.tobytes())
        except Exception:
            # Fallback to object id
            return id(array)

    def _manage_contact_cache_size(self):
        """Efficiently manage contact cache size."""
        if len(self.fingertips_object_mjcontact_cache) >= self.max_contact_cache_size:
            # Remove oldest third of cache to reduce eviction frequency
            keys_to_remove = list(self.fingertips_object_mjcontact_cache.keys())[
                : self.max_contact_cache_size // 3
            ]
            for key in keys_to_remove:
                del self.fingertips_object_mjcontact_cache[key]

    def _init_hardware_interface(self):
        """Initialize hardware interface for real Allegro hand"""
        if not HARDWARE_AVAILABLE:
            print(
                "Warning: Hardware interface not available but hardware mode enabled in config. Running in simulation-only mode."
            )
            return

        if self.hand_type != HAND_TYPES.ALLEGRO:
            print(
                "Warning: Hardware mode only supported for Allegro hand. Running in simulation-only mode."
            )
            return

        # Check if hardware config exists and is properly configured
        if "hardware" not in self.config:
            print("Warning: Hardware config missing. Running in simulation-only mode.")
            return

        if not self.config["hardware"]["enabled"]:
            print(
                "Hardware explicitly disabled in config. Running in simulation-only mode."
            )
            return

        try:
            # Load control gains based on hand orientation
            import os

            hand_orientation = self.config["hand"].get("hand_orientation", "right")
            config_filename = f"allegro_{hand_orientation}_hand_default.json"
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "..",
                "..",
                "robot_libraries",
                "allegro_zmq_python",
                "config",
                config_filename,
            )
            # Fall back to the Allegro ZMQ config dir if the relative path does
            # not exist. Set ALLEGRO_ZMQ_CONFIG_DIR to your install location.
            if not os.path.exists(config_path):
                allegro_zmq_config_dir = os.environ.get("ALLEGRO_ZMQ_CONFIG_DIR")
                if allegro_zmq_config_dir is None:
                    raise FileNotFoundError(
                        f"Allegro ZMQ config not found at {config_path!r}. Set the "
                        "ALLEGRO_ZMQ_CONFIG_DIR environment variable to your "
                        "allegro_zmq_python/config directory."
                    )
                config_path = os.path.join(allegro_zmq_config_dir, config_filename)

            # Check if we should use config-specified gains or load from Allegro config
            assert "control_gains" in self.config.get("hardware", {}), (
                "Hardware control gains not specified in config"
            )
            # Use gains from mujoco_manip config if specified
            control_gains = self.config["hardware"]["control_gains"]
            joint_kp = control_gains.get("joint_kp")
            joint_kd = control_gains.get("joint_kd")

            # Create arrays with the same value for all 16 joints
            self.hardware_kp_gains = np.ones(16) * joint_kp
            self.hardware_kd_gains = np.ones(16) * joint_kd

            # Use absolute values for fingertip impedance
            # Use tangential stiffness as default for standard impedance control
            # When axis-dependent impedance is enabled, these will be overridden
            tangential_kp = control_gains.get("fingertip_impedance_tangential_kp")
            tangential_kd = control_gains.get("fingertip_impedance_tangential_kd")
            self.hardware_fingertip_kp_gains = np.ones(12) * tangential_kp
            self.hardware_fingertip_kd_gains = np.ones(12) * tangential_kd

            # Initialize null space gains from config with defaults
            null_space_kp = control_gains.get("null_space_kp", 2.0)
            null_space_kd = control_gains.get("null_space_kd", 0.1)
            self.hardware_null_space_kp_gains = np.ones(16) * null_space_kp
            self.hardware_null_space_kd_gains = np.ones(16) * null_space_kd

            print(
                f"Using control gains from config - Joint Kp: {joint_kp}, Joint Kd: {joint_kd}"
            )
            print(
                f"Fingertip impedance gains - Tangential Kp: {tangential_kp}, Tangential Kd: {tangential_kd}"
            )
            print(f"Null space gains - Kp: {null_space_kp}, Kd: {null_space_kd}")

            zmq_address = self.config["hardware"]["zmq_address"]
            self.hardware_client = AllegroHandClient(server_address=zmq_address)

            # Test connection with initial command
            current_joint_positions = self.data.qpos[self.finger_joint_q_indices].copy()
            test_command = AllegroCommand(
                motion_types=AllegroMotionType.JOINT_PD,
                q_desired=current_joint_positions,
                joint_kp_gains=self.hardware_kp_gains,
                joint_kd_gains=self.hardware_kd_gains,
            )
            state = self._send_command_with_timeout(test_command)

            if state is not None and state.is_successful():
                self.hardware_enabled = True
                self.hardware_connected = True
                print(f"Hardware interface initialized successfully: {zmq_address}")
                print(
                    f"Using joint gains - Kp: {self.hardware_kp_gains[:4]}..., Kd: {self.hardware_kd_gains[:4]}..."
                )
                print(
                    f"Using fingertip tangential gains (default) - Kp: {self.hardware_fingertip_kp_gains[0]}, Kd: {self.hardware_fingertip_kd_gains[0]}"
                )

                # Store initial measured positions
                self.latest_hardware_measured_positions = state.q_measured.copy()

                # Initialize hardware to current simulation state if requested
                print("Resetting hardware to simulation state")
                self.sync_hardware_with_simulation()
            else:
                if state is not None:
                    print(f"Warning: Failed to connect to hardware: {state.message}")
                else:
                    print("Warning: Hardware connection timed out")
                self.hardware_client = None

        except Exception as e:
            print(f"Warning: Failed to initialize hardware interface: {e}")
            self.hardware_client = None

    def _send_command_with_timeout(self, command):
        """Send command to hardware with timeout handling

        Args:
            command: AllegroCommand to send

        Returns:
            response object or None if timeout/error
        """
        if not self.hardware_client:
            return None

        import signal

        class TimeoutError(Exception):
            pass

        def timeout_handler(signum, frame):
            raise TimeoutError("Hardware command timeout")

        # Get timeout from config (convert from ms to seconds)
        timeout_seconds = self.config["hardware"]["hardware_timeout_ms"] / 1000.0

        try:
            # Set up timeout
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(timeout_seconds))

            # Send command
            response = self.hardware_client.send_command(command)

            # Clear timeout
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

            return response

        except TimeoutError:
            print(f"Warning: Hardware command timed out after {timeout_seconds}s")
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            return None
        except Exception as e:
            print(f"Warning: Hardware command failed: {e}")
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            return None

    def compute_axis_dependent_impedance_matrices_from_force_dirs(
        self,
        fingers_in_contact: np.ndarray,
        force_directions: Dict[int, np.ndarray],
        use_axis_dependent: bool = True,
        force_dirs_in_wrist_frame: bool = True,
    ) -> tuple:
        """Compute axis-dependent impedance matrices from pre-computed force directions.

        Args:
            fingers_in_contact: 4-element binary array indicating which fingers are in contact
            force_directions: Dictionary mapping finger_idx to 3D normalized force direction
            use_axis_dependent: Whether to use axis-dependent impedance control
            force_dirs_in_wrist_frame: If True, force directions are in wrist/hand frame (default for fingertip_p_desired_offset)

        Returns:
            tuple: (R_HI, axis_kp_gains, axis_kd_gains) or (None, None, None) if not using axis-dependent
        """
        if not use_axis_dependent or fingers_in_contact is None:
            return None, None, None

        # Initialize matrices and gains for 4 fingers
        R_HI = np.zeros((4, 3, 3))
        axis_kp_gains = np.zeros((4, 3))
        axis_kd_gains = np.zeros((4, 3))

        # Get gains from config
        control_gains = self.config.get("hardware", {}).get("control_gains", {})
        normal_kp = control_gains["fingertip_impedance_normal_kp"]
        normal_kd = control_gains["fingertip_impedance_normal_kd"]
        tangential_kp = control_gains["fingertip_impedance_tangential_kp"]
        tangential_kd = control_gains["fingertip_impedance_tangential_kd"]
        for finger_idx in range(4):
            if fingers_in_contact[finger_idx] and finger_idx in force_directions:
                # Force direction is already in wrist frame from fingertip_p_desired_offset
                force_direction_wrist = force_directions[finger_idx]

                # Normalize to get the axis direction
                force_magnitude = np.linalg.norm(force_direction_wrist)
                if force_magnitude < 1e-6:
                    # If force is too small, use default (identity)
                    R_HI[finger_idx] = np.eye(3)
                    axis_kp_gains[finger_idx] = [
                        tangential_kp,
                        tangential_kp,
                        tangential_kp,
                    ]
                    axis_kd_gains[finger_idx] = [
                        tangential_kd,
                        tangential_kd,
                        tangential_kd,
                    ]
                    continue

                axis0 = force_direction_wrist / force_magnitude

                # Build orthonormal basis in wrist frame
                # Find perpendicular axes
                if abs(axis0[0]) < 0.9:  # Not parallel to X in wrist frame
                    temp = np.array([1, 0, 0])
                else:  # Use Z axis if nearly parallel to X
                    temp = np.array([0, 0, 1])

                axis1 = temp - np.dot(temp, axis0) * axis0
                axis1 = axis1 / np.linalg.norm(axis1)
                axis2 = np.cross(axis0, axis1)
                axis2 = axis2 / np.linalg.norm(axis2)

                # The rotation matrix columns are the impedance axes in wrist frame
                R_HI[finger_idx] = np.column_stack([axis0, axis1, axis2])
                axis_kp_gains[finger_idx] = [normal_kp, tangential_kp, tangential_kp]
                axis_kd_gains[finger_idx] = [normal_kd, tangential_kd, tangential_kd]
            else:
                # Finger not in contact - stiff on all axes
                R_HI[finger_idx] = np.eye(3)
                axis_kp_gains[finger_idx] = [
                    tangential_kp,
                    tangential_kp,
                    tangential_kp,
                ]
                axis_kd_gains[finger_idx] = [
                    tangential_kd,
                    tangential_kd,
                    tangential_kd,
                ]

        return R_HI, axis_kp_gains, axis_kd_gains

    def compute_axis_dependent_impedance_matrices(
        self,
        fingers_in_contact: Optional[np.ndarray] = None,
        use_axis_dependent: bool = True,
        external_wrench: Optional[np.ndarray] = None,
        fingertip_p_desired_offset: Optional[np.ndarray] = None,
    ) -> tuple:
        """Compute axis-dependent impedance matrices based on contact normals.

        For fingers in contact, the contact normal direction becomes the compliant axis
        while perpendicular directions remain stiff.

        Args:
            fingers_in_contact: 4-element binary array indicating which fingers are in contact
            use_axis_dependent: Whether to use axis-dependent impedance control
            external_wrench: Optional 6D external wrench (not used for impedance axis)
            fingertip_p_desired_offset: Optional 12-element array (not used for impedance axis)

        Returns:
            tuple: (R_HI, axis_kp_gains, axis_kd_gains) or (None, None, None) if not using axis-dependent
        """
        if not use_axis_dependent or fingers_in_contact is None:
            return None, None, None

        # Get contact normals to use as impedance directions
        contact_normal_directions = {}

        # Get contact information for all fingers
        fingertip_contacts, _, _, _, _ = self.get_hand_object_mjcontacts(
            finger_names=list(FINGERS), use_fingertip_center=True
        )

        # Get hand root frame transform for converting to hand frame
        try:
            for root_name in ["hand-palm", "hand-base", "hand-root", "hand-wrist"]:
                try:
                    hand_root_quat = self.data.body(
                        root_name
                    ).xquat.copy()  # [w, x, y, z]
                    break
                except:
                    continue
            else:
                # Fallback: use first finger base as approximation
                hand_root_quat = math_utils.mat_to_quat(
                    self.data.geom_xmat[
                        self.finger_geom_ids[FINGERS.INDEX]["base"]
                    ].reshape(3, 3)
                )
        except Exception as e:
            print(f"Error getting hand root frame: {e}")
            return None, None, None

        # Convert hand root quaternion to rotation matrix
        hand_root_quat_tensor = torch.tensor(hand_root_quat, dtype=torch.float64)
        R_hand_in_world = quaternion_to_matrix(hand_root_quat_tensor).numpy()
        R_world_to_hand = R_hand_in_world.T

        # Extract contact normals for in-contact fingers
        for finger_idx in range(4):
            if fingers_in_contact[finger_idx]:
                finger = FINGERS(finger_idx)
                if finger in fingertip_contacts:
                    contact = fingertip_contacts[finger]
                    # Contact normal in world frame (pointing INTO object)
                    normal_world = contact.normal
                    # Convert to hand frame
                    normal_hand = R_world_to_hand @ normal_world
                    contact_normal_directions[finger_idx] = normal_hand

        # Use contact normals as the impedance directions
        return self.compute_axis_dependent_impedance_matrices_from_force_dirs(
            fingers_in_contact=fingers_in_contact,
            force_directions=contact_normal_directions,
            use_axis_dependent=use_axis_dependent,
            force_dirs_in_wrist_frame=True,
        )

    def send_joint_positions_to_hardware(
        self,
        joint_positions: np.ndarray,
        fingertip_p_desired_offset: Optional[np.ndarray] = None,
        fingers_in_contact: Optional[np.ndarray] = None,
        external_wrench: Optional[np.ndarray] = None,
        use_positioning_mode: bool = False,
        wrist_orientation: Optional[np.ndarray] = None,
    ) -> bool:
        """Send joint positions and optional fingertip offsets to hardware Allegro hand.

        Gravity Compensation:
            The wrist orientation is required for gravity compensation. When an arm is
            present (hardware or simulated), the arm's actual wrist pose is used automatically
            (hardware takes priority over simulation). When no arm is present, you must
            provide wrist_orientation explicitly.

        Args:
            joint_positions: 16-element array of joint positions (radians)
            fingertip_p_desired_offset: Optional 12-element array of fingertip position offsets in finger base frames
            fingers_in_contact: Optional 4-element binary array indicating which fingers are in contact
            external_wrench: Optional 6D external wrench for computing optimal contact forces
            use_positioning_mode: If True, use JOINT_PD mode with low gains for stable
                                  free-space positioning (e.g., moving to open palm pose).
                                  If False (default), use FINGERTIP_IMPEDANCE for approach/grasping.
            wrist_orientation: 3x3 rotation matrix or 4-element quaternion [w,x,y,z] for
                              gravity compensation. Required when no arm is present.
                              Ignored when arm is present (arm's actual pose is used instead).

        Returns:
            bool: True if command sent successfully, False otherwise

        Raises:
            ValueError: If no arm is present and wrist_orientation is not provided
        """
        if not self.hardware_enabled or not self.hardware_connected:
            return False

        if (
            self.hardware_kp_gains is None
            or self.hardware_kd_gains is None
            or self.hardware_fingertip_kp_gains is None
            or self.hardware_fingertip_kd_gains is None
            or self.hardware_null_space_kp_gains is None
            or self.hardware_null_space_kd_gains is None
        ):
            print("Error: Hardware control gains not initialized")
            return False
        try:
            # Determine control mode:
            # - use_positioning_mode=True: JOINT_PD with low gains for stable free-space motion
            #   (used for initial open palm positioning to avoid oscillation)
            # - use_positioning_mode=False (default): FINGERTIP_IMPEDANCE for approach/grasping

            if fingers_in_contact is None:
                raise ValueError("Fingers in contact must be provided")

            if use_positioning_mode:
                # Use JOINT_PD for stable free-space positioning (e.g., open palm)
                # This avoids oscillation issues that occur with impedance control
                # when making large movements
                motion_types = np.array([AllegroMotionType.JOINT_PD] * 4)
            else:
                # Use FINGERTIP_IMPEDANCE for approach and grasping
                # This provides compliant control during object interaction
                motion_types = np.array([AllegroMotionType.FINGERTIP_IMPEDANCE] * 4)

            # Get wrist/hand orientation for gravity compensation
            # When arm is present: use arm's actual pose (hardware prioritized over simulation)
            # When no arm: use explicitly provided wrist_orientation (required)
            orientation_matrix = None
            orientation_source = None

            # Check if arm is present (hardware or simulated)
            has_arm = self.arm_controller is not None or self.arm_type is not None

            if has_arm:
                # Get X_EH transform (needed for both hardware and simulation arm)
                from safepbds.utils.franka_config_loader import load_default_config

                franka_config = load_default_config()
                X_EH = franka_config.get_X_EH()

                # Try hardware arm first (prioritized)
                if self.arm_controller is not None:
                    X_WE = self.arm_controller.get_current_X_WE()
                    if X_WE is not None:
                        X_WH = X_WE @ X_EH
                        orientation_matrix = X_WH[:3, :3]
                        orientation_source = "arm_hardware"

                # Fall back to simulated arm
                if orientation_matrix is None and self.arm_type is not None:
                    ee_pose = (
                        self.get_ee_pose_WE()
                    )  # 7x1 array [x, y, z, qw, qx, qy, qz]
                    if ee_pose is not None:
                        ee_pose = ee_pose.flatten()  # Flatten to 1D
                        ee_quat = ee_pose[3:7]  # [qw, qx, qy, qz]
                        quat_scipy = np.array(
                            [ee_quat[1], ee_quat[2], ee_quat[3], ee_quat[0]]
                        )
                        R_WE = R.from_quat(quat_scipy).as_matrix()
                        X_WE = np.eye(4)
                        X_WE[:3, :3] = R_WE
                        X_WE[:3, 3] = ee_pose[:3]
                        X_WH = X_WE @ X_EH
                        orientation_matrix = X_WH[:3, :3]
                        orientation_source = "arm_simulation"

                if orientation_matrix is None:
                    raise RuntimeError(
                        "Arm is present but failed to get wrist pose from both hardware and simulation"
                    )
            else:
                # No arm - use explicitly provided wrist_orientation
                if wrist_orientation is None:
                    raise ValueError(
                        "wrist_orientation is required when no arm is present. "
                        "Provide a 3x3 rotation matrix or [w,x,y,z] quaternion."
                    )

                wrist_orientation = np.asarray(wrist_orientation)
                if wrist_orientation.shape == (3, 3):
                    orientation_matrix = wrist_orientation
                    orientation_source = "explicit_rotation_matrix"
                elif wrist_orientation.shape == (4,):
                    quat_scipy = np.array(
                        [
                            wrist_orientation[1],
                            wrist_orientation[2],
                            wrist_orientation[3],
                            wrist_orientation[0],
                        ]
                    )
                    orientation_matrix = R.from_quat(quat_scipy).as_matrix()
                    orientation_source = "explicit_quaternion"
                else:
                    raise ValueError(
                        f"Invalid wrist_orientation shape {wrist_orientation.shape}. "
                        "Expected (3, 3) rotation matrix or (4,) quaternion [w,x,y,z]."
                    )

            # Debug print orientation source (only once per source type)
            orientation_attr = f"_orientation_source_{orientation_source}"
            if not hasattr(self, orientation_attr):
                print(f"Gravity compensation using: {orientation_source}")
                setattr(self, orientation_attr, True)

            # Check if axis-dependent impedance should be used
            use_axis_dependent = self.config.get("hardware", {}).get(
                "use_axis_dependent_impedance", False
            )

            command_kwargs = {
                "motion_types": motion_types,
                "q_desired": joint_positions,
                "joint_kp_gains": self.hardware_kp_gains,
                "joint_kd_gains": self.hardware_kd_gains,
                "fingertip_kp_gains": self.hardware_fingertip_kp_gains,
                "fingertip_kd_gains": self.hardware_fingertip_kd_gains,
                "null_space_kd_gains": self.hardware_null_space_kd_gains,
                "null_space_kp_gains": self.hardware_null_space_kp_gains,
                # Add orientation matrix for gravity compensation
                "orientation_matrix": orientation_matrix,
            }
            # Add fingertip offsets if provided
            if fingertip_p_desired_offset is not None:
                command_kwargs["fingertip_p_desired_offset"] = (
                    fingertip_p_desired_offset
                )

            command = AllegroCommand(**command_kwargs)

            # Log mode switch (only once per mode to avoid spam)
            if use_positioning_mode:
                if (
                    not hasattr(self, "_logged_joint_pd_mode")
                    or not self._logged_joint_pd_mode
                ):
                    print("Using JOINT_PD mode for positioning")
                    self._logged_joint_pd_mode = True
                    self._logged_impedance_mode = False
            else:
                if (
                    not hasattr(self, "_logged_impedance_mode")
                    or not self._logged_impedance_mode
                ):
                    print("Using FINGERTIP_IMPEDANCE mode for grasping")
                    self._logged_impedance_mode = True
                    self._logged_joint_pd_mode = False

            # Set axis-dependent impedance if enabled and fingers are in contact
            # Skip this when in JOINT_PD mode (free-space positioning)
            if use_axis_dependent and not use_positioning_mode:
                # Pass fingertip offsets directly - they encode the force directions
                R_HI, axis_kp_gains, axis_kd_gains = (
                    self.compute_axis_dependent_impedance_matrices(
                        fingers_in_contact=fingers_in_contact,
                        use_axis_dependent=use_axis_dependent,
                        external_wrench=external_wrench,
                        fingertip_p_desired_offset=fingertip_p_desired_offset,
                    )
                )

                if R_HI is not None:
                    try:
                        # Set axis-dependent impedance parameters
                        command.set_axis_dependent_impedance(
                            R_HI, axis_kp_gains, axis_kd_gains
                        )

                        # Debug logging disabled to reduce spam
                        # if not hasattr(self, '_axis_impedance_logged'):
                        #     print("Axis-dependent impedance control enabled (force-direction based)")
                        #     for i in range(4):
                        #         if fingers_in_contact[i]:
                        #             print(f"  Finger {FINGERS(i).name}: IN CONTACT - Force dir: {axis_kp_gains[i][0]} N/m (compliant), Perpendicular: {axis_kp_gains[i][1]} N/m (stiff)")
                        #         else:
                        #             print(f"  Finger {FINGERS(i).name}: NOT IN CONTACT - All axes: {axis_kp_gains[i][0]} N/m (stiff)")
                        #     self._axis_impedance_logged = True

                    except Exception as e:
                        print(f"Warning: Failed to set axis-dependent impedance: {e}")
                        # Fall back to standard impedance control
                        command.clear_axis_dependent_impedance()

            # Send command and get response
            response = self._send_command_with_timeout(command)

            # Debug: Log first command sent
            if not hasattr(self, "_first_hardware_command_logged"):
                print(
                    f"Sending hardware command - Motion types: {motion_types}, Joint positions (first 4): {joint_positions[:4]}"
                )
                self._first_hardware_command_logged = True

            if response is not None and response.is_successful():
                # Store the latest measured positions from the response
                self.latest_hardware_measured_positions = response.q_measured.copy()
                # Store the full response for fingertip tracking
                self._last_hardware_response = response
                return True
            else:
                if response is not None:
                    print(f"Hardware command failed: {response.message}")
                    # Debug: Print first few joint positions for troubleshooting
                    print(
                        f"Command details - Motion type: {command.motion_types}, Positions: {joint_positions[:4]}..."
                    )
                else:
                    print("Hardware command timed out")
                return False

        except Exception as e:
            print(f"Error sending joint positions to hardware: {e}")
            self.hardware_connected = False
            return False

    def get_hardware_joint_positions(self) -> Optional[np.ndarray]:
        """Get latest measured joint positions from hardware

        Returns the joint positions from the last successful command response,
        avoiding extra ZMQ calls during data collection.

        Returns:
            np.ndarray: 16-element array of joint positions, or None if unavailable
        """
        if not self.hardware_enabled or not self.hardware_connected:
            return None

        return self.latest_hardware_measured_positions

    def sync_hardware_with_simulation(
        self, tol=1e-1, max_time=4.0, use_impedance=False
    ) -> bool:
        """Sync hardware state with current simulation state

        Args:
            tol: Position tolerance for convergence check
            max_time: Maximum time to wait for convergence
            use_impedance: If True, use FINGERTIP_IMPEDANCE mode with offsets.
                          If False (default), use JOINT_PD mode for stable positioning.

        Returns:
            bool: True if sync successful, False otherwise
        """
        if not self.hardware_enabled:
            return False

        target_joint_positions = self.data.qpos[self.finger_joint_q_indices].copy()
        command_interval = 0.1
        if not use_impedance:
            # Use JOINT_PD mode for free-space positioning (no contact)
            # This provides stable, oscillation-free motion for initialization
            for _ in range(int(max_time / command_interval)):
                self.send_joint_positions_to_hardware(
                    target_joint_positions,
                    fingers_in_contact=np.zeros(4),
                    use_positioning_mode=True,  # Explicitly request JOINT_PD mode
                )
                if np.allclose(
                    self.latest_hardware_measured_positions,
                    target_joint_positions,
                    atol=tol,
                ):
                    break
        else:
            # Use FINGERTIP_IMPEDANCE mode with contact (for grasping scenarios)
            for _ in range(int(max_time / command_interval)):
                fingertip_p_desired_offset = (
                    self._compute_fingertip_penetration_offsets(
                        np.ones(4), self.config["hardware"]["max_penetration_depth"]
                    )
                )
                self.send_joint_positions_to_hardware(
                    target_joint_positions,
                    fingertip_p_desired_offset,
                    fingers_in_contact=np.ones(4),
                    use_positioning_mode=False,  # Use FINGERTIP_IMPEDANCE mode
                )
                if np.allclose(
                    self.latest_hardware_measured_positions,
                    target_joint_positions,
                    atol=tol,
                ):
                    break
        return True

    def close(self):
        """Close the simulation environment and all resources"""
        if self.visualizer is not None:
            try:
                self.visualizer.close()
            except Exception as e:
                print(f"Error closing visualizer: {e}")
            finally:
                self.visualizer = None

        self.close_hardware_connection()

    def close_hardware_connection(self):
        """Close hardware connection"""
        if hasattr(self, "hardware_client") and self.hardware_client is not None:
            try:
                self.hardware_client.close()
            except Exception as e:
                print(f"Error closing hardware connection: {e}")
            finally:
                self.hardware_client = None
                self.hardware_connected = False
                self.hardware_enabled = False

    def _arm_command_sender_thread(self):
        """Background thread that sends arm commands at a fixed rate.

        This thread enforces a precise control rate by sleeping between sends,
        independent of Deoxys's internal rate limiting.
        """
        import time

        # Get control rate from arm controller
        if self.arm_controller is None:
            print("Error: arm_controller not set in sender thread")
            return

        control_freq = self.arm_controller.control_freq
        control_interval = 1.0 / control_freq

        print(
            f"[Arm Control Thread] Starting at {control_freq} Hz (interval={control_interval * 1000:.1f}ms)"
        )

        next_send_time = time.time()
        send_count = 0
        latest_arm_q = None

        while self.arm_thread_running:
            try:
                current_time = time.time()

                if not self.arm_command_queue.empty():
                    latest_arm_q = self.arm_command_queue.get_nowait()
                else:
                    time.sleep(control_interval)
                    continue
                # Check if it's time to send AND we have a new command
                if current_time >= next_send_time:
                    next_send_time += control_interval
                    if latest_arm_q is not None:
                        # Debug: check what we're sending
                        if not hasattr(self, "_thread_initial_q"):
                            self._thread_initial_q = latest_arm_q.copy()
                            print(f"[Thread] First send: {latest_arm_q}")

                        send_count += 1

                        self.send_arm_positions_to_hardware(
                            arm_joint_positions=latest_arm_q, use_impedance=True
                        )

                        # Schedule next send at precise interval

                        # If we've fallen behind, reset to current time
                        if next_send_time < current_time:
                            next_send_time = current_time + control_interval
                else:
                    # Sleep until next send time
                    sleep_time = next_send_time - current_time
                    if sleep_time > 0:
                        time.sleep(min(sleep_time, 0.001))

            except Exception as e:
                print(f"[Arm Control Thread] Error: {e}")
                import traceback

                traceback.print_exc()
                time.sleep(control_interval)

    def set_arm_controller(self, arm_controller, enable_hardware: bool = True):
        """
        Set the arm hardware controller (Franka via Deoxys).

        Args:
            arm_controller: FrankaController instance from franka_deoxys_utils
            enable_hardware: If True, enables arm hardware streaming
        """
        if self.arm_type is None:
            print("Warning: Cannot set arm controller - no arm in simulation")
            return

        self.arm_controller = arm_controller
        self.arm_hardware_enabled = enable_hardware

        if enable_hardware and arm_controller is not None:
            # Initialize command queue and start sender thread
            import queue
            import threading

            # Larger queue since sender thread drains it for latest setpoint
            # This allows simulation to queue multiple setpoints without blocking
            self.arm_command_queue = queue.Queue(maxsize=10)
            self.arm_thread_running = True
            self.arm_command_thread = threading.Thread(
                target=self._arm_command_sender_thread,
                daemon=True,
                name="ArmCommandSender",
            )
            self.arm_command_thread.start()

    def enable_arm_hardware_syncing(self):
        """
        Enable arm hardware syncing for this simulation instance.
        Requires that set_arm_controller was called previously with a valid controller.
        """
        if self.arm_controller is None:
            print("Warning: Cannot enable arm hardware syncing - no arm controller set")
            return False

        if self.arm_type is None:
            print("Warning: Cannot enable arm hardware syncing - no arm in simulation")
            return False

        if self.arm_hardware_enabled:
            print("Warning: Arm hardware syncing is already enabled")
            return True

        self.arm_hardware_enabled = True

        if not hasattr(self, "arm_command_queue") or self.arm_command_queue is None:
            import queue
            import threading

            self.arm_command_queue = queue.Queue(maxsize=10)
            self.arm_thread_running = True
            self.arm_command_thread = threading.Thread(
                target=self._arm_command_sender_thread,
                daemon=True,
                name="ArmCommandSender",
            )
            self.arm_command_thread.start()

        print("Arm hardware syncing enabled")
        return True

    def disable_arm_hardware_syncing(self):
        """
        Disable arm hardware syncing for this simulation instance.
        The arm controller is preserved so it can be re-enabled later.
        """
        if not self.arm_hardware_enabled:
            print("Warning: Arm hardware syncing is already disabled")
            return True

        self.arm_hardware_enabled = False
        print("Arm hardware syncing disabled")
        return True

    def enable_hand_hardware_syncing(self):
        """
        Enable hand hardware syncing for this simulation instance.
        Requires that hand hardware was initialized during construction.
        """
        if not hasattr(self, "hardware_client") or self.hardware_client is None:
            print(
                "Warning: Cannot enable hand hardware syncing - no hand hardware initialized"
            )
            return False

        # Restore hardware_connected if the ZMQ client still exists.
        # send_joint_positions_to_hardware sets hardware_connected=False on
        # any exception, but the client object is still alive and usable.
        if not self.hardware_connected:
            print("Restoring hardware_connected (client still exists)")
            self.hardware_connected = True

        if self.hardware_enabled and self.hardware_connected:
            print("Warning: Hand hardware syncing is already enabled")
            return True

        self.hardware_enabled = True
        print("Hand hardware syncing enabled")
        return True

    def disable_hand_hardware_syncing(self):
        """
        Disable hand hardware syncing for this simulation instance.
        The hand hardware connection is preserved so it can be re-enabled later.
        """
        if not self.hardware_enabled:
            print("Warning: Hand hardware syncing is already disabled")
            return True

        self.hardware_enabled = False
        print("Hand hardware syncing disabled")
        return True

    def send_arm_positions_to_hardware(
        self,
        arm_joint_positions: np.ndarray,
        use_impedance,
        kp: np.ndarray = None,
        kd: np.ndarray = None,
    ) -> bool:
        """
        Send desired arm joint positions to Franka hardware via Deoxys controller.

        This mirrors the simulation arm state to the real hardware, enabling
        hardware-in-the-loop control where PBDS runs in simulation and commands
        are streamed to real robot.

        Args:
            arm_joint_positions: 7-element array of desired arm joint positions (radians)
            use_impedance: If True, use impedance control mode (compliant)
                          If False, use position control mode (stiff tracking)
            kp: Optional 7-element array of position gains
            kd: Optional 7-element array of velocity gains

        Returns:
            bool: True if command sent successfully, False otherwise
        """
        if not self.arm_hardware_enabled:
            return False

        if self.arm_controller is None:
            return False

        if self.arm_type is None:
            return False

        try:
            # Validate input
            arm_joint_positions = np.asarray(arm_joint_positions).flatten()
            if len(arm_joint_positions) != 7:
                print(
                    f"ERROR: Expected 7 arm joint positions, got {len(arm_joint_positions)}"
                )
                return False

            # Send to Deoxys controller
            success = self.arm_controller.send_joint_positions(
                q_desired=arm_joint_positions,
                use_impedance=use_impedance,
                kp=kp,
                kd=kd,
            )

            return success

        except Exception as e:
            print(f"Error sending arm positions to hardware: {e}")
            return False

    def _compute_fingertip_penetration_offsets(
        self,
        fingers_in_contact: np.ndarray,
        max_penetration_depth: float,
        external_wrench: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Compute fingertip penetration offsets in finger base frames for in-contact fingers

        This function now uses optimal grasp forces based on the grasp configuration to determine
        both penetration depth and direction, following the logic from compute_contact_wrenches_from_p_W_and_normals.

        Args:
            fingers_in_contact: 4-element binary array indicating which fingers are in contact
            max_penetration_depth: Base penetration depth (meters) - used as scaling factor
            external_wrench: Optional 6-element array representing external wrench [fx, fy, fz, tx, ty, tz] on the object

        Returns:
            12-element array of fingertip position offsets in finger base frames, or None if no contacts
        """
        contact_fingertip_indices = np.where(fingers_in_contact == 1)[0]
        if len(contact_fingertip_indices) == 0:
            return None

        # Get contact information for all fingers
        fingertip_contacts, _, _, _, _ = self.get_hand_object_mjcontacts(
            finger_names=list(FINGERS), use_fingertip_center=True
        )

        # Extract contact points and normals for in-contact fingers
        contact_points = []
        contact_normals = []
        # Track which fingers actually have contact data
        actual_contact_finger_indices = []
        for finger_idx in contact_fingertip_indices:
            finger = FINGERS(finger_idx)
            if finger in fingertip_contacts:
                contact = fingertip_contacts[finger]
                contact_points.append(contact.pos)
                contact_normals.append(contact.normal)
                actual_contact_finger_indices.append(finger_idx)

        if len(contact_points) == 0:
            return None

        # Convert to numpy arrays
        p_Ws = np.array(contact_points)  # Contact positions in world frame
        # Contact normals in world frame (pointing INTO object)
        n_Ws = np.array(contact_normals)

        # Compute optimal grasp forces using the logic from compute_contact_wrenches_from_p_W_and_normals
        try:
            # Get grasp parameters from config or use defaults
            contact_model = self.config["grasp"]["contact_model"]
            num_friction_pyramid_sides = self.config["grasp"][
                "num_friction_pyramid_sides"
            ]
            mu = self.config["grasp"]["mu"]
            gamma = self.config["grasp"]["gamma"]
            min_normal_force = self.config["grasp"]["min_normal_force"]

            # Use provided external wrench or compensate for object gravity
            if external_wrench is not None:
                net_external_wrench = external_wrench.copy()
            else:
                net_external_wrench = np.zeros(6)
                # net_external_wrench[2] += 9.81 * self.model.body("object").mass
            # Compute optimal contact wrenches
            optimal_wrenches = compute_contact_wrenches_from_p_W_and_normals(
                p_Ws=p_Ws,
                n_Ws=n_Ws,
                contact_model=contact_model,
                num_friction_pyramid_sides=num_friction_pyramid_sides,
                mu=mu,
                gamma=gamma,
                min_normal_force=min_normal_force,
                net_external_wrench=net_external_wrench,
                solver_args={"eps": 1e-6},
                max_alpha=200.0,
            )

            # Extract force components from wrenches (first 3 components are forces)
            optimal_forces = optimal_wrenches[:, :3]  # Shape: (nc, 3)

            # Get impedance gain from config (N/m)
            # Forces are already optimal from the QP solver
            # Just need to scale them to get penetration offsets
            # F = kp * x  =>  x = F / kp
            # Use the optimal forces directly to compute penetration
            wrench_to_penetration_scale = self.config["hardware"]["control_gains"][
                "wrench_to_penetration_scale"
            ]
            penetration_vectors = optimal_forces * wrench_to_penetration_scale
        except Exception as e:
            print(
                f"Warning: Failed to compute optimal grasp forces, using contact normals: {e}"
            )
            # Fallback to original approach with contact normals
            penetration_vectors = np.array(
                [0.5 * max_penetration_depth * normal for normal in n_Ws]
            )

        # Get hand root frame transform (position and orientation)
        try:
            # Try common hand root body names
            for root_name in ["hand-palm", "hand-base", "hand-root", "hand-wrist"]:
                try:
                    self.data.body(root_name).id
                    self.data.body(root_name).xpos.copy()
                    hand_root_quat = self.data.body(
                        root_name
                    ).xquat.copy()  # [w, x, y, z]
                    break
                except:
                    continue
            else:
                # Fallback: use first finger base as approximation
                print(
                    "Warning: Could not find hand root body, using finger base as approximation"
                )
                self.data.geom_xpos[self.finger_geom_ids[FINGERS.INDEX]["base"]]
                hand_root_quat = math_utils.mat_to_quat(
                    self.data.geom_xmat[
                        self.finger_geom_ids[FINGERS.INDEX]["base"]
                    ].reshape(3, 3)
                )
        except Exception as e:
            print(f"Error getting hand root frame: {e}")
            return None

        # Initialize offset array: 12 elements (4 fingers x 3 coordinates)
        fingertip_offsets = np.zeros(12)

        # Convert hand root quaternion to rotation matrix
        hand_root_quat_tensor = torch.tensor(
            hand_root_quat, dtype=torch.float64
        )  # [w, x, y, z]
        # quaternion_to_matrix gives the rotation matrix of the hand frame relative to world
        # i.e., if a vector is v_hand in hand frame, then v_world = R @ v_hand
        R_hand_in_world = quaternion_to_matrix(hand_root_quat_tensor).numpy()
        # We want to transform from world to hand frame: v_hand = R^T @ v_world
        R_world_to_hand = R_hand_in_world.T

        # Compute penetration offsets for in-contact fingers using optimal forces
        # optimal_forces already contains the penetration vectors (in meters) from F = kp * x
        # Safety check: bound penetration depths to max_penetration_depth
        penetration_magnitudes = np.linalg.norm(penetration_vectors, axis=1)
        max_penetration = np.max(penetration_magnitudes)

        if max_penetration > max_penetration_depth:
            print(
                f"Warning: Computed penetration depth {max_penetration:.4f}m exceeds max_penetration_depth {max_penetration_depth:.4f}m. Scaling down."
            )
            scale_factor = max_penetration_depth / max_penetration
            penetration_vectors = penetration_vectors * scale_factor

        for i, finger_idx in enumerate(actual_contact_finger_indices):
            finger = FINGERS(finger_idx)
            # Already in meters
            penetration_vector_world = penetration_vectors[i]
            penetration_offset_hand = R_world_to_hand @ penetration_vector_world

            # Store in the offset array
            start_idx = finger_idx * 3
            fingertip_offsets[start_idx : start_idx + 3] = penetration_offset_hand

        # Check the offset magnitude and scale for safety

        return fingertip_offsets

    def __del__(self):
        """Destructor to ensure hardware connection is closed"""
        # Stop arm command thread
        if hasattr(self, "arm_thread_running"):
            self.arm_thread_running = False
        if hasattr(self, "arm_command_thread") and self.arm_command_thread is not None:
            if self.arm_command_thread.is_alive():
                self.arm_command_thread.join(timeout=1.0)

        self.close_hardware_connection()

    def is_outside_joint_limits(
        self, joint_q: torch.Tensor, margin: float = 0.0, index=None
    ) -> torch.Tensor:
        """
        Check if any joint is outside the joint limits
        :param margin: conservative margin to add to the joint limits
        """
        # Violations are positive if the joint is outside the limits
        ub_violation = -(self.joint_q_range_torch[:, 1].view(-1, 1) - margin - joint_q)
        lb_violation = -(
            joint_q - (self.joint_q_range_torch[:, 0].view(-1, 1) + margin)
        )
        is_outside = torch.any(torch.cat([ub_violation, lb_violation], dim=1) > 0)
        if index is not None:
            return (
                is_outside,
                torch.max(ub_violation[index] - margin, lb_violation[index] - margin),
            )
        return is_outside, ub_violation, lb_violation

    def step(
        self,
        control_hold: Optional[int] = None,
        data: Optional[mj.MjData] = None,
        fingers_in_contact: Optional[np.ndarray] = None,
        check_collision_penetration: bool = False,
        max_allowed_penetration: float = 0.001,
    ):
        """
        Run mj_step for control_hold steps and visualize the result

        Args:
            control_hold: Number of simulation steps to take
            data: MuJoCo data object to use
            fingers_in_contact: Optional 4-element binary array indicating which fingers are in contact
            check_collision_penetration: If True, check for excessive penetration and return False if detected
            max_allowed_penetration: Maximum allowed penetration depth in meters (negative values indicate penetration)

        Returns:
            bool: True if step completed successfully, False if excessive penetration detected (when check_collision_penetration=True)
        """
        if control_hold is None:
            control_hold = self.control_hold
        if data is None:
            data = self.data

        for _ in range(control_hold):
            mj.mj_step(self.model, data)

            # Check for excessive penetration if requested
            if check_collision_penetration:
                for contact in data.contact[: data.ncon]:
                    # Check if this contact involves a finger and the object
                    geom1_id, geom2_id = contact.geom[0], contact.geom[1]

                    # Check if one geom is object and other is finger
                    is_finger_object_contact = False
                    if geom1_id == self.object_geom_id:
                        # Check if geom2 is a finger
                        for finger in FINGERS:
                            if geom2_id in [
                                self.finger_geom_ids[finger].get(link)
                                for link in ["fingertip", "distal", "proximal", "palm"]
                                if self.finger_geom_ids[finger].get(link) is not None
                            ]:
                                is_finger_object_contact = True
                                break
                    elif geom2_id == self.object_geom_id:
                        # Check if geom1 is a finger
                        for finger in FINGERS:
                            if geom1_id in [
                                self.finger_geom_ids[finger].get(link)
                                for link in ["fingertip", "distal", "proximal", "palm"]
                                if self.finger_geom_ids[finger].get(link) is not None
                            ]:
                                is_finger_object_contact = True
                                break

                    # Check penetration depth for finger-object contacts
                    if (
                        is_finger_object_contact
                        and contact.dist < -max_allowed_penetration
                    ):
                        # Excessive penetration detected
                        geom1_name = (
                            self.model.geom(geom1_id).name
                            if geom1_id >= 0
                            else "unknown"
                        )
                        geom2_name = (
                            self.model.geom(geom2_id).name
                            if geom2_id >= 0
                            else "unknown"
                        )
                        print(
                            f"Collision detected: {geom1_name} <-> {geom2_name}, penetration depth: {-contact.dist:.6f}m > {max_allowed_penetration:.6f}m"
                        )
                        return False

        # Queue arm positions for non-blocking hardware streaming
        if (
            self.arm_hardware_enabled
            and self.arm_controller is not None
            and self.arm_type is not None
        ):
            if self.arm_command_queue is not None:
                try:
                    # Extract current arm joint positions from simulation
                    arm_q = data.qpos[self.arm_joint_q_indices].copy()
                    # Queue command for background thread to send (non-blocking)
                    # If queue is full, just skip - the sender thread will use the latest anyway
                    try:
                        self.arm_command_queue.put_nowait(arm_q)
                    except:
                        pass  # Queue full, skip this update
                except Exception:
                    pass

        if self.visualizer is not None:
            self.visualizer.visualize(data, arrows=self.visualization_arrows)
            # Clear any visualization assets
            self.visualization_arrows.clear()
        self._clear_cache()

        return True

    def forward(self, model=None, data=None, visualize: bool = False):
        """
        Run mj_forward and visualize the result
        """
        if model is None:
            model = self.model
        if data is None:
            data = self.data
        mj.mj_forward(model, data)
        if self.visualizer is not None and visualize:
            self.visualizer.visualize(self.data)

    def _compute_mesh_geometric_center(self):
        """
        Compute the geometric center of the object mesh and store the transform
        from the object body frame to the mesh geometric center.

        This analyzes the actual mesh vertices to find the true geometric center,
        rather than relying on the geom position which may not be accurate.
        """
        # Get the mesh ID for the object
        mesh_id = None
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            if body_id == self.object_body_id:
                geom = self.model.geom(geom_id)
                if geom.type == mj.mjtGeom.mjGEOM_MESH:
                    mesh_id = geom.dataid
                    break

        if mesh_id is None or mesh_id < 0:
            # No mesh found, use geom position as fallback
            print("WARNING: No mesh found for object, using geom position as center")
            self.mesh_center_offset_B = np.zeros(3)
            return

        # Extract mesh vertices
        vert_start = int(self.model.mesh_vertadr[mesh_id])
        vert_num = int(self.model.mesh_vertnum[mesh_id])
        vertices = self.model.mesh_vert[vert_start : vert_start + vert_num * 3].reshape(
            -1, 3
        )

        # Compute geometric center (mean of all vertices)
        mesh_center_local = vertices.mean(axis=0)

        # Store offset in body frame (this is the transform from body origin to geometric center)
        self.mesh_center_offset_B = mesh_center_local

        if self.arm_type is not None:
            print(
                f"Computed mesh geometric center offset in body frame: {self.mesh_center_offset_B}"
            )

    def get_object_mesh_geometric_center_pos_quat_WE(self) -> np.ndarray:
        """
        Get the position and orientation of the object's mesh geometric center.

        This uses the computed mesh geometric center offset to return the true
        geometric center position, transformed from the object body frame to world frame.

        NOTE: This is different from get_object_center_pos_quat_WE() which returns
        the object body pose. Use this specifically for grasp centering heuristics.

        Returns:
            np.ndarray: 7D array [x, y, z, qw, qx, qy, qz] of mesh geometric center
        """
        X_WO = np.zeros(7)

        # Get object body pose
        object_body_pos = self.data.body("object").xpos
        object_body_mat = self.data.body("object").xmat.reshape(3, 3)

        # Transform mesh center offset from body frame to world frame
        # p_WC = p_WB + R_WB @ p_BC
        mesh_center_W = object_body_pos + object_body_mat @ self.mesh_center_offset_B

        X_WO[:3] = mesh_center_W
        X_WO[3:] = math_utils.mat_to_quat(object_body_mat)
        return X_WO

    def get_object_center_pos_quat_WE(self) -> np.ndarray:
        """
        Get the position of the object collision geometry center.

        Returns the object collision geometry center pose from MuJoCo.
        This is needed for ray tracing operations to work correctly.
        For the mesh geometric center, use get_object_mesh_geometric_center_pos_quat_WE() instead.

        Returns:
            np.ndarray: 7D array [x, y, z, qw, qx, qy, qz] of object collision geom pose
        """
        X_WO = np.zeros(7)
        X_WO[:3] = self.data.geom("object-collision").xpos
        X_WO[3:] = math_utils.mat_to_quat(self.data.body("object").xmat.reshape(3, 3))
        return X_WO

    def get_object_center_velocity_WE(self) -> np.ndarray:
        """
        Get the angular velocity and velocity of the object at the COM
        Note that the order is [velocity, angular_velocity]
        """
        return self.data.body("object").cvel[[3, 4, 5, 0, 1, 2]]

    def get_object_jac_pos_quat_WE(self, wrt_quat: bool = False) -> np.ndarray:
        """
        Get the Jacobian of the object position and orientation
        """
        jac_X_WO = np.zeros((7, self.model.nv))
        mj.mj_jacBody(
            self.model,
            self.data,
            jac_X_WO[:3, :],
            jac_X_WO[3:6, :],
            self.object_body_id,
        )
        if wrt_quat:
            jac_X_WO[3:7, :] = (
                math_utils.compute_Jw_q(self.data.qpos[3:7]) @ jac_X_WO[3:6, :]
            )
            return jac_X_WO[:, self.finger_joint_qdot_indices]
        return jac_X_WO[:6, self.finger_joint_qdot_indices]

    def get_finger_link_geom_pos_quat_WF(
        self,
        fingers: List[FINGERS],
        link_names: List[str],
    ) -> np.ndarray:
        """
        Get the position and orientation of the hand fingertip
        """
        X_WF = np.zeros((len(fingers), len(link_names), 7))
        for i, name in enumerate(fingers):
            for j, link in enumerate(link_names):
                X_WF[i, j, :3] = self.data.geom_xpos[self.finger_geom_ids[name][link]]
                X_WF[i, j, 3:] = math_utils.mat_to_quat(
                    self.data.geom_xmat[self.finger_geom_ids[name][link]].reshape(3, 3)
                )
        return X_WF

    def get_finger_link_geom_vel_WF(
        self,
        fingers: List[FINGERS],
        link_names: List[str],
    ) -> np.ndarray:
        """
        Get the velocity of the hand fingertip
        """
        jac = self.get_finger_link_geom_jac_pos_quat_WF(
            fingers, link_names, wrt_quat=False
        )
        # The Jacobian returned by get_finger_link_geom_jac_pos_quat_WF is already
        # indexed to only the robot joints (arm+finger or just finger)
        # So we just need to extract the corresponding velocities
        if self.arm_type is not None:
            # When arm is present, velocities are concatenated [arm, finger]
            robot_qvel = np.concatenate(
                [
                    self.data.qvel[self.arm_joint_qdot_indices],
                    self.data.qvel[self.finger_joint_qdot_indices],
                ]
            )
        else:
            # Hand-only: just finger joint velocities
            robot_qvel = self.data.qvel[self.finger_joint_qdot_indices]

        V_WF = jac @ robot_qvel
        return V_WF

    def get_finger_link_geom_jac_pos_quat_WF(
        self,
        fingers: List[FINGERS],
        link_names: List[str],
        wrt_quat: bool = False,
    ) -> np.ndarray:
        """
        Get the Jacobian of the hand fingertip position and orientation.
        :return: jacp: len(fingertip_names) x len(link_names) x {6 or 7} x nv
        """
        jac_X_WF = np.zeros((len(fingers), len(link_names), 7, self.model.nv))
        for i, name in enumerate(fingers):
            for j, link in enumerate(link_names):
                mj.mj_jacGeom(
                    self.model,
                    self.data,
                    jac_X_WF[i, j, :3, :],
                    jac_X_WF[i, j, 3:6, :],
                    self.finger_geom_ids[name][link],
                )
                if wrt_quat:
                    # Get the quaternion for THIS specific finger link geom
                    link_quat = math_utils.mat_to_quat(
                        self.data.geom_xmat[self.finger_geom_ids[name][link]].reshape(
                            3, 3
                        )
                    )
                    jac_X_WF[i, j, 3:, :] = (
                        math_utils.compute_Jw_q(link_quat) @ jac_X_WF[i, j, 3:6, :]
                    )
        # When we have an arm, we need to include arm joints in the Jacobian
        # The fingertips are affected by both arm and hand joints
        if self.arm_type is not None:
            # Include both arm and finger joints
            robot_joint_qdot_indices = np.concatenate(
                [self.arm_joint_qdot_indices, self.finger_joint_qdot_indices]
            )
        else:
            # Hand-only: just finger joints
            robot_joint_qdot_indices = self.finger_joint_qdot_indices
        return (
            jac_X_WF[:, :, :, robot_joint_qdot_indices]
            if wrt_quat
            else jac_X_WF[:, :, :6, robot_joint_qdot_indices]
        )

    def get_internal_manifold_info(self) -> dict:
        """
        Get the internal manifold information for the system
        """
        internal_manifold_info = dict()
        # TODO: allow setting simulation state
        internal_manifold_info[MujocoManipManifoldType.SIGMA_SPACE] = {
            "parent_manifold": None,
            "f": lambda x: x.reshape(-1, 1),  # Get only the fingertip indices,
            "Jf": lambda x: np.eye(x.shape[0]),
        }

        # internal_manifold_info[MujocoManipManifoldType.FINGERTIPS_POS_ORN_SPACE] = {
        #     "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
        #     "f": lambda x: self.get_finger_link_geom_pos_quat_WF(
        #         list(LEAP_FINGER_NAMES), ["fingertip"]
        #     ).reshape(
        #         -1, 1
        #     ),  # 28x1 for 4*(3 pos+ 4 orn)
        #     "Jf": lambda x: self.get_finger_link_geom_jac_pos_quat_WF(
        #         list(LEAP_FINGER_NAMES), "fingertip", wrt_quat=True
        #     )[:, :, self.finger_joint_qdot_indices].reshape(
        #         -1, self.robot_nq  # Note that the robot_nq is the number of DOF = 16
        #     ),  # 24x16
        # }
        # internal_manifold_info[MujocoManipManifoldType.FINGER_LINKS_POS_ORN_SPACE] = {
        #     "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
        #     "f": lambda x: self.get_finger_link_geom_pos_quat_WF(
        #         list(LEAP_FINGER_NAMES), LEAP_FINGER_LINK_NAMES
        #     ).reshape(
        #         -1, 1
        #     ),  # 84x1 for 4*3 links*(3 pos+ 4 orn)
        #     "Jf": lambda x: self.get_finger_link_geom_jac_pos_quat_WF(
        #         list(LEAP_FINGER_NAMES), LEAP_FINGER_LINK_NAMES, wrt_quat=True
        #     ).reshape(
        #         -1, self.robot_nq  # Note that the robot_nq is the number of DOF = 16
        #     ),  # 84x16
        # }
        # internal_manifold_info[
        #     MujocoManipManifoldType.FINGER_LINKS_AND_OBJECT_POS_ORN_SPACE
        # ] = {
        #     "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
        #     "f": lambda x: np.vstack(
        #         [
        #             internal_manifold_info[
        #                 MujocoManipManifoldType.FINGER_LINKS_POS_ORN_SPACE
        #             ]["f"](x),
        #             self.get_object_pos_quat_WE().reshape(-1, 1),
        #         ]
        #     ),
        #     "Jf": lambda x: np.vstack(
        #         [
        #             internal_manifold_info[
        #                 MujocoManipManifoldType.FINGER_LINKS_POS_ORN_SPACE
        #             ]["Jf"](x),
        #             self.get_object_jac_pos_quat_WE(wrt_quat=True).reshape(
        #                 -1, self.robot_nq
        #             ),
        #         ]
        #     ),
        # }
        def _get_finger_object_contacts_jac(x):
            """Get Jacobian for 41-value contact array (28 fingertip + 12 link dist + 1 palm)"""
            # Get all Jacobians from finite differencing in a single pass
            # result = (fingertip_contacts, distal_contacts, palm_contact, proximal_contacts, medial_contacts, jac_all)
            result = (
                self.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                    return_array=True, use_fingertip_center=False
                )
            )
            jac_all = result[5]  # 41 x robot_nq
            return torch.from_numpy(jac_all).to(torch.float64)

        internal_manifold_info[MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE] = {
            "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
            # Return full 41-value array (28 fingertip + 12 link dist + 1 palm)
            "f": lambda x: torch.from_numpy(
                self.get_hand_object_mjcontacts(
                    return_array=True, use_fingertip_center=False
                )
            ).to(torch.float64),
            "Jf": _get_finger_object_contacts_jac,
        }
        # Similar helper functions for center contacts

        def _get_fingertip_center_contacts_only(x):
            """Get only fingertip center contact data (28 values) from the 41-value array"""
            full_array = self.get_hand_object_mjcontacts(
                return_array=True, use_fingertip_center=True
            )
            # The array is (41, 1) - first 28 are fingertip data (4 fingers × 7)
            assert full_array.shape[0] == 41
            result = full_array[:28].reshape(-1, 1)
            return torch.from_numpy(result).to(torch.float64)

        def _get_fingertip_center_jac_only(x):
            """Get only fingertip center Jacobian (28xdim(x)) from the full Jacobian
            :param x: 16D or 23D robot configuration
            """
            # result = (fingertip_contacts, distal_contacts, palm_contact, proximal_contacts, medial_contacts, jac_all)
            result = (
                self.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                    return_array=True, use_fingertip_center=True
                )
            )
            jac_all = result[5]  # 41 x robot_nq
            # Extract fingertip part (first 28 rows, which are 4 fingers × 7 values each)
            jac_result = jac_all[:28, :]  # 28 x robot_nq
            # Convert to torch tensor
            return torch.from_numpy(jac_result).to(torch.float64)

        internal_manifold_info[
            MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE
        ] = {
            "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
            "f": _get_fingertip_center_contacts_only,
            "Jf": _get_fingertip_center_jac_only,
        }
        # For arm+hand mode, use the larger margin to be conservative
        # Get joint limit margin from grasp config (used for CBF barrier function)
        joint_limit_margin = self.config["grasp"]["joint_limit_margin"]

        joint_limit_distance_scale = self.config["grasp"]["joint_limit_distance_scale"]

        internal_manifold_info[MujocoManipManifoldType.JOINT_LIMIT_DISTANCE_SPACE] = {
            "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
            "f": lambda x: self.get_dist_to_joint_limit(x, margin=joint_limit_margin),
            # Jacobian for joint limit distance
            # Lower bounds: h = -(lb_violation) * S = -((lower+margin) - q) * S = (q - (lower+margin)) * S
            #   so dh/dq = S
            # Upper bounds: h = -(ub_violation) * S = -((q - (upper-margin))) * S = ((upper-margin) - q) * S
            #   so dh/dq = -S
            # where S = joint_limit_distance_scale from config
            "Jf": lambda x: (
                torch.vstack([torch.eye(self.robot_nq), -torch.eye(self.robot_nq)])
                * joint_limit_distance_scale
            ),
        }
        internal_manifold_info[
            MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE
        ] = {
            "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
            "f": lambda x: self.get_finger_link_geom_pos_quat_WF(
                fingers=list(FINGERS),
                link_names=[
                    "fingertip"
                ],  # fingertip or fingertip-center makes no difference here
            ).reshape(-1, 1),  # 28x1 for 4*(3 pos+ 4 orn)
            "Jf": lambda x: self.get_finger_link_geom_jac_pos_quat_WF(
                fingers=list(FINGERS),
                link_names=["fingertip"],
                wrt_quat=True,
            ).reshape(-1, self.robot_nq),  # 28xrobot_nq
        }

        def _compute_fingertip_planes(
            fingertip_center_world_pose_flattened, excluded_finger: FINGERS
        ):
            """
            fingertip_center_world_pose: 4x7 tensor or 4x3 tensor, where each row is
            (3D pos, Optional[3D normal, 1D dist])
            The output is a 10x1 vector representing
            (3D center, 4D quaternion, 3D pos of excluded finger w.r.t. the plane)
            """
            return_tensor = isinstance(
                fingertip_center_world_pose_flattened, torch.Tensor
            )
            if not return_tensor:
                fingertip_center_world_pose = torch.from_numpy(
                    fingertip_center_world_pose_flattened.reshape(4, -1)
                )
            else:
                fingertip_center_world_pose = (
                    fingertip_center_world_pose_flattened.view(4, -1)
                )
            included_finger_idxs = np.delete(np.arange(4), excluded_finger.value)  # 3
            plane = math_utils.compute_three_point_plane(
                fingertip_center_world_pose[included_finger_idxs[0], :3],
                fingertip_center_world_pose[included_finger_idxs[1], :3],
                fingertip_center_world_pose[included_finger_idxs[2], :3],
                return_flattened=True,
            )
            # update the last three entries of the plane by going through the S3 chart
            plane_updated = torch.vstack(
                [
                    plane[:3, :],
                    math_utils.map_to_pole_chart_and_back(
                        plane[3:, :], is_north_pole=True
                    ),
                ]
            )
            # Compute the position of the excluded finger w.r.t. the plane
            # First compute the relative position of the fingertip center expressed in the world frame
            p_PF_W = (
                fingertip_center_world_pose[excluded_finger.value, :3]
                - plane_updated[:3, :].squeeze()
            )
            # Then compute the position of the fingertip center expressed in the plane frame
            R_WP = quaternion_to_matrix(plane_updated[3:, :].squeeze())
            p_PF_P = R_WP.T @ p_PF_W.view(-1, 1)
            plane_updated = torch.vstack([plane_updated, p_PF_P])
            if return_tensor:
                return plane_updated.view(-1, 1)
            else:
                return plane_updated.view(-1, 1).cpu().detach().numpy()

        def _compute_fingertip_plane_jacobian(
            fingertip_center_world_pose_flattened, excluded_finger: FINGERS
        ):
            """
            fingertip_center_world_pose: 7x1 tensor, where each row is (3D pos, 3D normal, 1D dist)
            The output is 10x28, but the columns corresponding to 3D normal and 1D dist are all zero
            """
            assert isinstance(fingertip_center_world_pose_flattened, np.ndarray)
            fingertip_p_WFs_flattened = (
                torch.from_numpy(fingertip_center_world_pose_flattened).view(4, -1)[
                    :, :3
                ]
            ).reshape(-1, 1)
            jac_p_WFs = torch.autograd.functional.jacobian(
                lambda x: _compute_fingertip_planes(x, excluded_finger),
                fingertip_p_WFs_flattened,
                vectorize=True,
            ).squeeze()  # 10x12
            jac = np.zeros((10, 28))
            for i in range(4):
                jac[:, i * 7 : i * 7 + 3] = jac_p_WFs[:, i * 3 : (i + 1) * 3]
            return jac

        for excluded_finger in FINGERS:
            space = MujocoManipManifoldType(
                f"fingertip_planes_exclude_{excluded_finger.name}_space"
            )
            internal_manifold_info[space] = {
                "parent_manifold": MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
                "f": lambda x, exc_finger=excluded_finger: _compute_fingertip_planes(
                    x, exc_finger
                ),
                "Jf": lambda x, exc_finger=excluded_finger: (
                    _compute_fingertip_plane_jacobian(
                        x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x,
                        exc_finger,
                    )
                ),
            }

        # Add arm-specific manifolds if arm is present
        if self.arm_type is not None:
            # ARM_JOINT_SPACE: Extracts arm joint positions from full robot state
            internal_manifold_info[MujocoManipManifoldType.ARM_JOINT_SPACE] = {
                "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
                "f": lambda x: (
                    x[: self.arm_nq].reshape(-1, 1)
                    if self.arm_type
                    else np.zeros((0, 1))
                ),
                "Jf": lambda x: (
                    np.hstack(
                        [
                            np.eye(self.arm_nq),
                            np.zeros((self.arm_nq, self.robot_nq - self.arm_nq)),
                        ]
                    )
                    if self.arm_type
                    else np.zeros((0, self.robot_nq))
                ),
            }

            # END_EFFECTOR_POSE_SPACE: End-effector pose in world frame
            internal_manifold_info[MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE] = {
                "parent_manifold": MujocoManipManifoldType.SIGMA_SPACE,
                "f": lambda x: (
                    self.get_ee_pose_WE() if self.arm_type else np.zeros((0, 1))
                ),
                "Jf": lambda x: (
                    self._get_ee_pose_jacobian()
                    if self.arm_type
                    else np.zeros((0, self.robot_nq))
                ),
            }

        return internal_manifold_info

    def get_dist_to_joint_limit(self, q_pos, margin=0.0):
        is_outside, ub_violation, lb_violation = self.is_outside_joint_limits(
            torch.tensor(q_pos).view(-1, 1), margin=margin
        )
        # CBF expects h(x) > 0 in safe region
        # ub_violation/lb_violation are positive when violating, negative when safe
        # So -violation gives us positive values when safe
        return -torch.vstack([lb_violation, ub_violation]) * 100.0

    def get_current_sigma(self, use_hardware: bool = None) -> np.ndarray:
        """Get current joint positions

        Args:
            use_hardware: If True, read from hardware instead of simulation.
                         If None, use the config setting "use_hardware_observation"

        Returns:
            torch.Tensor: 16x1 (hand-only) or 23x1 (arm+hand) tensor of joint positions
        """
        # If use_hardware is not specified, check the config

        if use_hardware and self.hardware_enabled and self.hardware_connected:
            hardware_positions = self.get_hardware_joint_positions()
            if hardware_positions is not None:
                return torch.from_numpy(hardware_positions).view(-1, 1)

        if self.arm_type is not None:
            # Arm+hand mode: concatenate arm and hand joints
            arm_q = self.data.qpos[self.arm_joint_q_indices]
            hand_q = self.data.qpos[self.finger_joint_q_indices]
            return torch.from_numpy(np.concatenate([arm_q, hand_q])).view(-1, 1)
        else:
            # Hand-only mode
            return torch.from_numpy(self.data.qpos[self.finger_joint_q_indices]).view(
                -1, 1
            )

    def get_current_dot_sigma(self) -> np.ndarray:
        """Get current joint velocities

        Returns:
            torch.Tensor: 16x1 (hand-only) or 23x1 (arm+hand) tensor of joint velocities
        """
        if self.arm_type is not None:
            # Arm+hand mode: concatenate arm and hand velocities
            arm_qdot = self.data.qvel[self.arm_joint_qdot_indices]
            hand_qdot = self.data.qvel[self.finger_joint_qdot_indices]
            return torch.from_numpy(np.concatenate([arm_qdot, hand_qdot])).view(-1, 1)
        else:
            # Hand-only mode
            return torch.from_numpy(
                self.data.qvel[self.finger_joint_qdot_indices]
            ).view(-1, 1)

    # New arm-specific methods
    def get_arm_qpos(self) -> Optional[torch.Tensor]:
        """Get arm joint positions

        Returns:
            torch.Tensor: 7x1 tensor of arm joint positions (Franka), or None if no arm
        """
        if self.arm_type is None:
            return None
        return torch.from_numpy(self.data.qpos[self.arm_joint_q_indices]).view(-1, 1)

    def get_arm_qvel(self) -> Optional[torch.Tensor]:
        """Get arm joint velocities

        Returns:
            torch.Tensor: 7x1 tensor of arm joint velocities (Franka), or None if no arm
        """
        if self.arm_type is None:
            return None
        return torch.from_numpy(self.data.qvel[self.arm_joint_qdot_indices]).view(-1, 1)

    def get_ee_pose_WE(self) -> Optional[np.ndarray]:
        """Get end-effector pose in world frame

        Returns:
            np.ndarray: 7x1 array [x, y, z, qw, qx, qy, qz] or None if no arm
        """
        if self.arm_type is None:
            return None

        # Get the body ID for the end-effector (link7 in Panda)
        ee_body_name = "robot-link7" if self.arm_type == "franka" else None
        if ee_body_name is None:
            return None

        ee_body_id = self.model.body(ee_body_name).id

        # Get position and orientation
        pos = self.data.xpos[ee_body_id]
        quat = self.data.xquat[ee_body_id]  # MuJoCo uses [qw, qx, qy, qz]

        return np.concatenate([pos, quat]).reshape(-1, 1)

    def get_ee_jac_WE(self) -> Optional[np.ndarray]:
        """Get end-effector Jacobian in world frame

        Returns:
            np.ndarray: 6x7 Jacobian matrix (linear and angular velocity) or None if no arm
        """
        if self.arm_type is None:
            return None

        # Get the body ID for the end-effector
        ee_body_name = "robot-link7" if self.arm_type == "franka" else None
        if ee_body_name is None:
            return None

        ee_body_id = self.model.body(ee_body_name).id

        # Allocate space for Jacobians
        jacp = np.zeros((3, self.model.nv))  # Position Jacobian
        jacr = np.zeros((3, self.model.nv))  # Rotation Jacobian

        # Compute Jacobian
        mj.mj_jac(
            self.model, self.data, jacp, jacr, self.data.xpos[ee_body_id], ee_body_id
        )

        # Extract only the arm joint columns
        jac = np.vstack(
            [jacp[:, self.arm_joint_qdot_indices], jacr[:, self.arm_joint_qdot_indices]]
        )

        return jac

    def _get_ee_pose_jacobian(self) -> Optional[np.ndarray]:
        """Get end-effector pose Jacobian for manifold computation

        Returns:
            np.ndarray: 7x23 Jacobian matrix (pos + quat w.r.t. full robot state)
        """
        if self.arm_type is None:
            return None

        # Get the 6DOF Jacobian (linear and angular velocity)
        ee_jac_6dof = self.get_ee_jac_WE()  # 6x7 (w.r.t. arm joints only)

        # Create full Jacobian w.r.t. all robot joints
        full_jac = np.zeros((7, self.robot_nq))

        # Position part is straightforward
        full_jac[:3, :7] = ee_jac_6dof[:3, :]  # Linear velocity

        # For quaternion part, we need to convert angular velocity to quaternion derivative
        # For now, we'll use the angular velocity part with an additional row of zeros
        # This is a simplified approach - a full implementation would compute quaternion derivative
        full_jac[3:6, :7] = ee_jac_6dof[3:, :]  # Angular velocity
        # The last row (qw component) derivative is more complex and would need proper computation

        return full_jac

    # def get_sigma(self, as_tensor: bool = False) -> Union[np.ndarray, torch.Tensor]:
    #     """
    #     Get the generalized coordinates representing a state in TwoArmManipManifoldType.SIGMA_SPACE
    #     This is the joint angles of the robots.
    #     self.sim.data.qpos is of size robot0(7)+robot1(7)+object(7) = 21
    #     or 25 if the robots have grippers(+2 each)
    #     """
    #     raise NotImplementedError("Not implemented")
    #     if as_tensor:
    #         return torch.tensor(self.sim.data.qpos[:-7]).view(
    #             -1, 1
    #         )  # Exclude object quat for now
    #     return self.sim.data.qpos[:-7].reshape(-1, 1)

    # def get_sigma_dot(self, as_tensor: bool = False) -> Union[np.ndarray, torch.Tensor]:
    #     """
    #     Get the generalized velocities representing a state in the tangent space of TwoArmManipManifoldType.SIGMA_SPACE
    #     This is the joint velocities of the robots.
    #     self.sim.data.qvel is of size robot0(7)+robot1(7)+object(6) = 20
    #     or 24 if the robots have grippers(+2 each)
    #     """
    #     raise NotImplementedError("Not implemented")
    #     if as_tensor:
    #         return torch.tensor(self.sim.data.qvel[:-6]).view(-1, 1)
    #     return self.sim.data.qvel[:-6].reshape(-1, 1)
    def compute_lstar_from_object_contact(
        self,
        object_contacts: torch.Tensor,
        contact_fingertip_indices: List[int],
        contact_model: str,
        num_friction_pyramid_sides: int,
        mu: float,
        gamma: float = 0.1,
        epsilon: float = 1e-4,
        solver_args: dict = {"eps": 1e-6},
    ):
        """
        Compute the L* value given the torch tensor describing the object contact.
        If the fingertips are not on the object, this function
        will query the nearest point on the object to the fingertip position and use that as the normal direction.
        :param object_contact: shape (4, 7) representing 4 fingers x (3D pos, 3D normal, 1D dist)
        :param contact_fingertip_indices: indices of the fingertips to use for the computation
        """
        # At least 3 fingertips are needed
        selected_contacts = object_contacts[contact_fingertip_indices]
        return compute_lstar_from_p_W_and_normals(
            p_Ws=selected_contacts[:, :3],
            n_Ws=selected_contacts[:, 3:6],
            contact_model=contact_model,
            num_friction_pyramid_sides=num_friction_pyramid_sides,
            mu=mu,
            gamma=gamma,
            epsilon=epsilon,
            solver_args=solver_args,
        )

    def get_hand_object_mjcontacts(
        self,
        finger_names: List[FINGERS] = list(FINGERS),
        robot_joints_q: Optional[np.ndarray] = None,
        return_array: bool = False,
        use_fingertip_center: bool = True,
    ):
        """
        Get the MjContact objects between the fingertips and the object
        Note that "contact" is always detected as long as the distance between
        the fingertips and the object is less than the contact margin.
        The normal direction is always pointing INTO the object.
        :param use_fingertip_center: if True, use the fingertip center geom for contact detection.
                                    Otherwise use the fingertip mesh geom.
        :return: a tuple of dictionaries (fingertip_contacts, distal_contacts, palm_contact,
                 proximal_contacts, medial_contacts) or a 41x1 array.
        If returning an array, the structure is:
        - Indices 0-27: 4 fingertips × 7 (pos[3] + normal[3] + dist[1]) = 28 values
          Each fingertip contact is stacked as [3D contact_point, 3D contact_normal, 1D contact_dist]
          Order: INDEX (0-6), MIDDLE (7-13), RING (14-20), THUMB (21-27)
        - Indices 28-39: 4 fingers × 3 link distances (distal, medial, proximal) = 12 values
          Order per finger: distal, medial, proximal
          INDEX (28-30), MIDDLE (31-33), RING (34-36), THUMB (37-39)
        - Index 40: palm distance = 1 value

        """

        def get_fingertip_center_geom_ids(name):
            return self.finger_geom_ids[name]["fingertip-center"]

        def get_fingertip_geom_ids(name):
            return self.finger_geom_ids[name]["fingertip"]

        def get_distal_geom_ids(name):
            return self.finger_geom_ids[name]["distal"]

        def get_medial_geom_ids(name):
            return self.finger_geom_ids[name].get("medial")

        def get_proximal_geom_ids(name):
            return self.finger_geom_ids[name].get("proximal")

        self.contact_query_data.qpos[:] = self.data.qpos[:]
        if robot_joints_q is None:
            if self.arm_type is not None:
                robot_joints_q = np.concatenate(
                    [
                        self.data.qpos[self.arm_joint_q_indices],
                        self.data.qpos[self.finger_joint_q_indices],
                    ]
                ).copy()
            else:
                robot_joints_q = self.data.qpos[self.finger_joint_q_indices].copy()
        else:
            if self.arm_type is not None:
                self.contact_query_data.qpos[self.arm_joint_q_indices] = robot_joints_q[
                    :7
                ]
                self.contact_query_data.qpos[self.finger_joint_q_indices] = (
                    robot_joints_q[7:]
                )
            else:
                self.contact_query_data.qpos[self.finger_joint_q_indices] = (
                    robot_joints_q
                )

        # Use optimized hash for faster cache keys
        qpos_hash = self._fast_array_hash(robot_joints_q)
        if qpos_hash not in self.fingertips_object_mjcontact_cache:
            self.forward(data=self.contact_query_data)
            fingertip_contacts = dict()
            fingertip_center_contacts = dict()
            distal_contacts = dict()
            medial_contacts = dict()
            proximal_contacts = dict()
            palm_contact = None

            # Use mj_geomDistance for all distance computations
            # This provides consistent behavior regardless of collision state
            fromto = np.zeros(6)

            def compute_contact_from_geom_distance(geom_id):
                """Compute ObjectContact using mj_geomDistance."""
                dist = mj.mj_geomDistance(
                    self.model,
                    self.contact_query_data,
                    geom_id,
                    self.object_geom_id,
                    1.0,  # distmax
                    fromto,
                )
                link_pos = fromto[:3]  # Point on link
                obj_pos = fromto[3:6]  # Point on object
                normal = obj_pos - link_pos
                norm = np.linalg.norm(normal)
                if norm > 1e-8:
                    normal = normal / norm
                return ObjectContact(
                    pos=link_pos.copy(),
                    normal=normal.copy(),
                    dist=dist,
                )

            # Compute fingertip contacts using mj_geomDistance
            for name in FINGERS:
                fingertip_geom_id = get_fingertip_geom_ids(name)
                if fingertip_geom_id is not None:
                    fingertip_contacts[name] = compute_contact_from_geom_distance(
                        fingertip_geom_id
                    )

            # Compute fingertip center contacts using mj_geomDistance
            for name in FINGERS:
                fingertip_center_geom_id = get_fingertip_center_geom_ids(name)
                if fingertip_center_geom_id is not None:
                    fingertip_center_contacts[name] = (
                        compute_contact_from_geom_distance(fingertip_center_geom_id)
                    )

            # Compute distal contacts using mj_geomDistance
            for name in FINGERS:
                distal_geom_id = get_distal_geom_ids(name)
                if distal_geom_id is not None:
                    distal_contacts[name] = compute_contact_from_geom_distance(
                        distal_geom_id
                    )

            # Compute medial contacts using mj_geomDistance
            for name in FINGERS:
                medial_geom_id = get_medial_geom_ids(name)
                if medial_geom_id is not None:
                    medial_contacts[name] = compute_contact_from_geom_distance(
                        medial_geom_id
                    )

            # Compute proximal contacts using mj_geomDistance
            for name in FINGERS:
                proximal_geom_id = get_proximal_geom_ids(name)
                if proximal_geom_id is not None:
                    proximal_contacts[name] = compute_contact_from_geom_distance(
                        proximal_geom_id
                    )

            # Compute palm contact using mj_geomDistance
            if self.palm_geom_id is not None:
                palm_contact = compute_contact_from_geom_distance(self.palm_geom_id)

            self.fingertips_object_mjcontact_cache[qpos_hash] = (
                {False: fingertip_contacts, True: fingertip_center_contacts},
                distal_contacts,
                palm_contact,
                proximal_contacts,
                medial_contacts,
            )

            # Efficient cache size management
            self._manage_contact_cache_size()

        # Extract only requested fingers
        (
            cached_fingertip_contacts,
            cached_distal_contacts,
            cached_palm_contact,
            cached_proximal_contacts,
            cached_medial_contacts,
        ) = self.fingertips_object_mjcontact_cache[qpos_hash]
        cached_fingertip_subdict = {
            k: cached_fingertip_contacts[use_fingertip_center][k]
            for k in finger_names
            if k in cached_fingertip_contacts[use_fingertip_center]
        }
        cached_distal_subdict = {
            k: cached_distal_contacts[k]
            for k in finger_names
            if k in cached_distal_contacts
        }
        cached_medial_subdict = {
            k: cached_medial_contacts[k]
            for k in finger_names
            if k in cached_medial_contacts
        }
        cached_proximal_subdict = {
            k: cached_proximal_contacts[k]
            for k in finger_names
            if k in cached_proximal_contacts
        }

        if return_array:
            # 41 values total:
            # - Indices 0-27: 4 fingertips × 7 (pos[3] + normal[3] + dist[1]) = 28 values
            # - Indices 28-39: 4 fingers × 3 link distances (distal, medial, proximal) = 12 values
            # - Index 40: palm distance = 1 value
            ans_array = np.zeros(41)

            # Fingertip data (28 values: 4 fingers × 7)
            for name in finger_names:
                fingertip_base_idx = name.value * 7
                if name in cached_fingertip_subdict:
                    ans_array[fingertip_base_idx : fingertip_base_idx + 3] = (
                        cached_fingertip_subdict[name].pos
                    )
                    ans_array[fingertip_base_idx + 3 : fingertip_base_idx + 6] = (
                        cached_fingertip_subdict[name].normal
                    )
                    ans_array[fingertip_base_idx + 6] = cached_fingertip_subdict[
                        name
                    ].dist

            # Link distances (12 values: 4 fingers × 3 links)
            # Order per finger: distal, medial, proximal
            for name in finger_names:
                link_base_idx = 28 + name.value * 3
                if name in cached_distal_subdict:
                    ans_array[link_base_idx] = cached_distal_subdict[name].dist
                if name in cached_medial_subdict:
                    ans_array[link_base_idx + 1] = cached_medial_subdict[name].dist
                if name in cached_proximal_subdict:
                    ans_array[link_base_idx + 2] = cached_proximal_subdict[name].dist

            # Palm distance at index 40
            if cached_palm_contact is not None:
                ans_array[40] = cached_palm_contact.dist

            return ans_array.reshape(-1, 1)
        return (
            cached_fingertip_subdict,
            cached_distal_subdict,
            cached_palm_contact,
            cached_proximal_subdict,
            cached_medial_subdict,
        )

    def get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
        self,
        epsilon: float = 1e-4,  # np.sqrt(np.finfo(float).eps),
        finger_names: list = list(FINGERS),
        robot_joints_q: Optional[np.ndarray] = None,
        return_array: bool = False,
        fingertip_contacts: Optional[dict] = None,
        distal_contacts: Optional[dict] = None,
        use_fingertip_center: bool = False,
    ):
        """
        Get the Jacobian of the object contact normal wrt robot joint angles
        using finite differencing.
        If return_array is True, returns:
            - fingertip_contacts, distal_contacts, palm_contact, proximal_contacts, medial_contacts
            - jac_all: 41 x robot_nq Jacobian matrix
        When arm is present, computes full Jacobian wrt both arm and hand joints.

        The Jacobian structure (41 x robot_nq):
        - Rows 0-27: Fingertip Jacobians (4 fingers × 7 values each)
          - Rows 0-6: INDEX fingertip (pos[3], normal[3], dist[1])
          - Rows 7-13: MIDDLE fingertip
          - Rows 14-20: RING fingertip
          - Rows 21-27: THUMB fingertip
        - Rows 28-39: Link distance Jacobians (4 fingers × 3 links)
          - Row 28-30: INDEX (distal, medial, proximal)
          - Row 31-33: MIDDLE (distal, medial, proximal)
          - Row 34-36: RING (distal, medial, proximal)
          - Row 37-39: THUMB (distal, medial, proximal)
        - Row 40: Palm distance Jacobian
        """
        # Get full robot configuration (arm + hand if present, otherwise just hand)
        if self.arm_type is not None:
            # Arm+hand mode: need both arm and hand joints
            if robot_joints_q is None:
                robot_joints_q = np.concatenate(
                    [
                        self.data.qpos[self.arm_joint_q_indices],
                        self.data.qpos[self.finger_joint_q_indices],
                    ]
                ).copy()
        else:
            # Hand-only mode
            if robot_joints_q is None:
                robot_joints_q = self.data.qpos[self.finger_joint_q_indices].copy()

        # Get all contacts for reference
        (
            fingertip_contacts,
            distal_contacts,
            palm_contact,
            proximal_contacts,
            medial_contacts,
        ) = self.get_hand_object_mjcontacts(
            finger_names=finger_names,
            robot_joints_q=robot_joints_q,
            use_fingertip_center=use_fingertip_center,
        )

        # Define function that returns ALL 41 values for finite differencing
        # This computes all Jacobians in a single pass (more efficient)
        def get_all_contact_values(robot_q):
            """Get all 41 contact values: 28 fingertip + 12 link distances + 1 palm."""
            contacts = self.get_hand_object_mjcontacts(
                finger_names=finger_names,
                robot_joints_q=robot_q,
                use_fingertip_center=use_fingertip_center,
            )
            # contacts = (fingertip, distal, palm, proximal, medial)
            ft_contacts = contacts[0]
            ds_contacts = contacts[1]
            palm_cont = contacts[2]
            proximal_conts = contacts[3]
            medial_conts = contacts[4]

            # Build 41-value array
            result = np.zeros(41)

            # Fingertip data (28 values: 4 fingers × 7)
            for name in finger_names:
                fingertip_base_idx = name.value * 7
                if name in ft_contacts:
                    ft = ft_contacts[name]
                    result[fingertip_base_idx : fingertip_base_idx + 3] = ft.pos
                    result[fingertip_base_idx + 3 : fingertip_base_idx + 6] = ft.normal
                    result[fingertip_base_idx + 6] = ft.dist

            # Link distances (12 values: 4 fingers × 3 links)
            # Order per finger: distal, medial, proximal
            for name in finger_names:
                link_base_idx = 28 + name.value * 3
                if name in ds_contacts:
                    result[link_base_idx] = ds_contacts[name].dist
                if name in medial_conts:
                    result[link_base_idx + 1] = medial_conts[name].dist
                if name in proximal_conts:
                    result[link_base_idx + 2] = proximal_conts[name].dist

            # Palm distance (index 40)
            if palm_cont is not None:
                result[40] = palm_cont.dist

            return result

        # Single finite difference call for all 41 values
        jac_all = scipy.optimize.approx_fprime(
            robot_joints_q,
            get_all_contact_values,
            epsilon=epsilon,
        )  # 41 x robot_nq

        # Store Jacobians in contact objects for backward compatibility
        for name in finger_names:
            fingertip_base_idx = name.value * 7
            link_base_idx = 28 + name.value * 3
            if name in fingertip_contacts:
                fingertip_contacts[name].Jpos = jac_all[
                    fingertip_base_idx : fingertip_base_idx + 3
                ]
                fingertip_contacts[name].Jnormal = jac_all[
                    fingertip_base_idx + 3 : fingertip_base_idx + 6
                ]
                fingertip_contacts[name].Jdist = jac_all[
                    fingertip_base_idx + 6
                ].reshape(1, -1)
            if name in distal_contacts:
                distal_contacts[name].Jdist = jac_all[link_base_idx].reshape(1, -1)
            if name in medial_contacts:
                medial_contacts[name].Jdist = jac_all[link_base_idx + 1].reshape(1, -1)
            if name in proximal_contacts:
                proximal_contacts[name].Jdist = jac_all[link_base_idx + 2].reshape(
                    1, -1
                )

        if return_array:
            return (
                fingertip_contacts,
                distal_contacts,
                palm_contact,
                proximal_contacts,
                medial_contacts,
                jac_all,
            )
        return (
            fingertip_contacts,
            distal_contacts,
            palm_contact,
            proximal_contacts,
            medial_contacts,
        )

    def get_object_contact_autograd(self, hand_q: torch.Tensor, epsilon: float = 1e-4):
        """
        Get the contact points and normals using autograd:
        """
        return GetObjectContact.apply(hand_q.squeeze(), self, epsilon)

    def get_robot_mass_matrix(self, model=None, data=None) -> np.ndarray:
        """
        Get the mass matrix of the robot.
        For a LEAP hand, this is 16x16
        """
        if model is None:
            model = self.model
        if data is None:
            data = self.data
        mass_matrix = np.ndarray(
            shape=(self.model.nv, self.model.nv),  # 16 dof
            dtype=np.float64,
            order="C",
        )
        mujoco.mj_fullM(model, mass_matrix, data.qM)
        return mass_matrix[self.finger_joint_qdot_indices, :][
            :, self.finger_joint_qdot_indices
        ]

    def get_tau_from_ddot_sigma(
        self, ddot_sigma: torch.Tensor, model=None, data=None
    ) -> torch.Tensor:
        """
        Get the joint torques from the desired joint accelerations
        """
        if model is None:
            model = self.model
        if data is None:
            data = self.data
        M = self.get_robot_mass_matrix(model=model, data=data)
        JTF = np.zeros((model.nv))
        mujoco.mj_mulJacTVec(model, data, JTF, data.efc_force)
        all_tau_open_loop = (
            M @ ddot_sigma + (self.data.qfrc_bias - JTF)[self.finger_joint_qdot_indices]
        )
        return all_tau_open_loop

    def set_control_callback(
        self,
        control_callback,
        **kwargs,
    ):
        # FIXME: better implementation of action_dict
        # Callback should take in sigma and dot_sigma
        mj.set_mjcb_control(
            lambda model, data, kwargs=kwargs: control_callback(model, data, **kwargs)
        )
        return

    def get_object_surface_ray_intersections(
        self, center_W, directions_W, model=None, data=None, check_body_id=False
    ):
        """
        Get the intersection points between rays and the object surface.
        The ray originates from center_W (inside the object) and points in direction_W.
        This calls mj_multiray under the hood.
        https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-multiray
        """
        if model is None:
            model = self.model
        if data is None:
            data = self.data
        directions_W = directions_W.reshape(-1, 3)
        nray = directions_W.shape[0]
        distances = np.zeros((nray, 1))
        geom_ids = np.zeros((nray, 1), dtype=np.int32)
        mj.mj_multiRay(
            model,
            data,
            center_W.reshape(3, 1),
            directions_W.reshape(-1, 1),
            geomgroup=None,
            flg_static=0,  # Static geoms exclude
            bodyexclude=-1,  # Don't exclude anything
            geomid=geom_ids,
            dist=distances,
            normal=None,  # Required (nullable) arg in MuJoCo >= 3.x; normals unused here
            nray=nray,
            cutoff=1.0,
        )
        if check_body_id:
            # mj_multiRay returns the geom each ray hit; map those to their parent
            # body and verify every ray hit the object body. The object has more
            # than one geom, so comparing geom ids to the body id directly is wrong.
            np.testing.assert_array_equal(
                self.model.geom_bodyid[geom_ids.flatten()], self.object_body_id
            )
        # Compute the intersection points
        return center_W.reshape(3) + directions_W.reshape(-1, 3) * distances


class GetObjectContact(torch.autograd.Function):
    """
    Given the 16 hand joint angles hand_q, compute the contact points, normals, and distance to object
    Right now, this only uses the fingertip link
    :return: 4x7 tensor, where each row is (3D pos, 3D normal, 1D dist)
    """

    @staticmethod
    def forward(ctx, hand_q: torch.Tensor, env: MujocoManip, epsilon: float):
        ctx.env = env
        ctx.epsilon = epsilon
        ctx.save_for_backward(hand_q)
        current_qpos = ctx.env.data.qpos.copy()
        ctx.env.data.qpos[ctx.env.finger_joint_q_indices] = (
            hand_q.detach().cpu().numpy()
        )
        # FIXME: is this necessary?
        ctx.env.forward()
        # result = (fingertip_contacts, distal_contacts, palm_contact, proximal_contacts, medial_contacts, jac_all)
        result = ctx.env.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
            epsilon=ctx.epsilon,
            finger_names=list(FINGERS),
            return_array=True,
        )
        fingertip_contacts = result[0]
        jac_all = result[5]  # 41 x robot_nq
        # Extract fingertip Jacobians (first 28 rows, 4x7 per finger)
        ctx.jac_fingertips = jac_all[:28].reshape(4, 7, -1)
        fingertip_positions = torch.zeros((len(FINGERS), 3), dtype=hand_q.dtype)
        fingertip_normals = torch.zeros((len(FINGERS), 3), dtype=hand_q.dtype)
        fingertip_dists = torch.zeros((len(FINGERS), 1), dtype=hand_q.dtype)
        for finger_name in FINGERS:
            finger_idx = finger_name.value
            fingertip_positions[finger_idx, :] = torch.tensor(
                fingertip_contacts[finger_name].pos,
                dtype=hand_q.dtype,
                device=hand_q.device,
                requires_grad=False,
            )
            fingertip_normals[finger_idx, :] = torch.tensor(
                fingertip_contacts[finger_name].normal,
                dtype=hand_q.dtype,
                device=hand_q.device,
                requires_grad=False,
            )
            fingertip_dists[finger_idx, :] = torch.tensor(
                fingertip_contacts[finger_name].dist,
                dtype=hand_q.dtype,
                device=hand_q.device,
                requires_grad=False,
            )
        ctx.env.data.qpos = current_qpos
        ctx.env.forward()  # Restore full sim state after restoring qpos
        return torch.cat(
            (
                fingertip_positions,
                fingertip_normals,
                fingertip_dists,
            ),
            dim=1,
        )

    @staticmethod
    def backward(ctx, grad_output):
        # Grad output is 4x7, so the jacobian is 4x7x16
        hand_q = ctx.saved_tensors[0]
        contact_jacobians = ctx.jac_fingertips
        grad_input = torch.tensor(
            np.einsum("ij,ijk->k", grad_output, contact_jacobians),
            dtype=hand_q.dtype,
            device=hand_q.device,
            requires_grad=False,
        )
        return grad_input.view(hand_q.shape), None, None


if __name__ == "__main__":
    config = json_utils.load_json_config(
        os.path.join(CURRENT_DIR, "configs/mujoco_manip_005_tomato_soup_can.json")
    )
    sim = MujocoManip(
        config=config,
    )
    i = 0
    while True:
        time_start = time.time()
        # sim.data.ctrl[:] = np.random.rand(16)
        contacts, _, _, _, _ = sim.get_hand_object_mjcontacts(
            finger_names=list(FINGERS)
        )
        contacts_torch = torch.zeros((len(contacts.keys()), 7), dtype=torch.float64)
        for fingertip_name in FINGERS:
            idx = fingertip_name.value
            if fingertip_name in contacts:
                contact = contacts[fingertip_name]
                contacts_torch[idx] = torch.tensor(
                    contact.to_array(), dtype=torch.float64
                )
        contact_fingertip_indices = np.arange(4)
        lstar = sim.compute_lstar_from_object_contact(
            contacts_torch,
            contact_fingertip_indices,
            contact_model="hard",
            mu=config["grasp"]["mu"],
        )
        sim.step()
        time_end = time.time()
        if time_end - time_start < sim.dt * config["sim"]["control_hold"]:
            time.sleep(sim.dt * config["sim"]["control_hold"] - (time_end - time_start))
        i += 1
