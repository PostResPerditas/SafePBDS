import os
import pickle
import time
import warnings
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import mujoco.rollout
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass

from safepbds.utils import math_utils

# from moviepy.editor import VideoFileClip, clips_array

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, module="moviepy")


class VisualizerArrow:
    position: np.ndarray
    direction: np.ndarray
    length: float = 0.3
    rgba: np.ndarray = np.array([0, 1, 0, 1])


class MuJoCoViewer:
    def __init__(self, model: Any, data: Any, viewer_config: dict):
        import mujoco.viewer

        self.model = model
        self.viewer = mujoco.viewer.launch_passive(model, data)
        self.viewer_config = viewer_config

        # Fix potential frustum_near issues by ensuring proper camera initialization
        # Set camera distance first to ensure proper clipping plane calculation
        assert "cam" in viewer_config
        # Set distance first to establish proper scale
        self.viewer.cam.distance = viewer_config["cam"]["distance"]
        self.viewer.cam.azimuth = viewer_config["cam"]["azimuth"]
        self.viewer.cam.elevation = viewer_config["cam"]["elevation"]
        self.viewer.cam.lookat = viewer_config["cam"]["lookat"]

    def visualize(
        self,
        data: Any,
        vis_flags: List[str] = [],
        arrows: List[VisualizerArrow] = [],
    ):
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
            if "com" in vis_flags:
                self.visualize_com(data)
            if "support_poly" in vis_flags:
                self.visualize_support_poly(data)
            # if "path_frame" in vis_flags:
            #     self.visualize_path_frame(data)
            if arrows:
                self.visualize_arrows(arrows)

        self.viewer.sync()

    def visualize_com(self, data: Any):
        i = self.viewer.user_scn.ngeom
        com_pos = np.array(data.body(0).subtree_com, dtype=np.float32)
        mujoco.mjv_initGeom(
            self.viewer.user_scn.geoms[i],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.01, 0.01, 0.01]),  # Adjust size of the sphere
            pos=com_pos,
            mat=np.eye(3).flatten(),
            rgba=[1, 0, 0, 1],
        )
        self.viewer.user_scn.ngeom = i + 1

    def visualize_support_poly(self, data: Any):
        i = self.viewer.user_scn.ngeom

        for foot_name in self.foot_names:
            foot_geom_pos = np.array(data.geom(foot_name).xpos)
            foot_geom_mat = np.array(data.geom(foot_name).xmat).reshape(3, 3)

            # Transform local bounding box corners to world coordinates
            world_bbox_corners = (
                foot_geom_mat @ self.local_bbox_corners.T
            ).T + foot_geom_pos

            for j in range(len(world_bbox_corners)):
                p1 = world_bbox_corners[j]
                p2 = world_bbox_corners[(j + 1) % len(world_bbox_corners)]
                p1[2] = 0.0
                p2[2] = 0.0

                # Create a line geometry
                mujoco.mjv_initGeom(
                    self.viewer.user_scn.geoms[i],
                    type=mujoco.mjtGeom.mjGEOM_LINE,
                    size=np.zeros(3),
                    pos=np.zeros(3),
                    mat=np.eye(3).flatten(),
                    rgba=[0, 0, 1, 1],
                )
                mujoco.mjv_connector(
                    self.viewer.user_scn.geoms[i],
                    mujoco.mjtGeom.mjGEOM_LINE,
                    2,
                    p1,
                    p2,
                )
                i += 1

        self.viewer.user_scn.ngeom = i

    def visualize_arrows(
        self,
        arrows: List[VisualizerArrow],
    ):
        i = self.viewer.user_scn.ngeom
        for arrow in arrows:
            mat = math_utils.complete_basis(arrow.direction)
            # The arrow points in the Z axis of the frame defined by mat
            mat = mat[:, [1, 2, 0]]
            mujoco.mjv_initGeom(
                self.viewer.user_scn.geoms[i],
                type=mujoco.mjtGeom.mjGEOM_ARROW,
                size=[0.005, 0.005, arrow.length],
                pos=arrow.position,
                mat=mat.flatten(),
                rgba=arrow.rgba,
            )
            i += 1
        self.viewer.user_scn.ngeom = i

    def close(self):
        self.viewer.close()


@dataclass
class ObjectContact:
    # Contact position in world frame on the object
    pos: np.ndarray
    # Contact normal in world frame on the object surface
    normal: np.ndarray
    # Distance between the object and the contact object. Positive if
    # there is no phyiscal interaction
    dist: float
    # Jacobian of the contact position wrt the hand joint angles
    Jpos: Optional[np.ndarray] = None
    # Jacobian of the contact normal wrt the hand joint angles
    Jnormal: Optional[np.ndarray] = None
    # Jacobian of the contact distance wrt the hand joint angles
    Jdist: Optional[np.ndarray] = None

    def to_array(self):
        return np.hstack([self.pos, self.normal, self.dist])


def parse_mjcontact(
    contact: mujoco.MjContact, flip_normal: bool = False
) -> ObjectContact:
    """
    Parse the contact data into an ObjectContact object
    Assumes that the object is geom[0]
    The normal direction convention is pointing INTO the object
    """
    pos = contact.pos
    return ObjectContact(
        pos=pos.copy(),
        normal=-contact.frame[:3].copy() if flip_normal else contact.frame[:3].copy(),
        dist=contact.dist,
    )


def is_identical_mjdata(
    data1,
    data2,
    rtol=1e-6,
    atol=1e-8,
    verbose_level=0,
    # Solver-internal scratch arrays that are not part of the meaningful
    # simulation state. "island"/"efc"/"bvh"/"qH" cover the classic fields;
    # the remaining entries cover the sparse-solver internals introduced in
    # newer MuJoCo (>=3.3) -- iM/iLD/iefc_*/idof/map_*dof* -- which otherwise
    # spuriously differ between a stepped MjData and a copy of it.
    ignore_strs=(
        "island",
        "efc",
        "bvh",
        "qH",
        "iM",
        "iLD",
        "iefc",
        "idof",
        "map_dof2idof",
        "map_idof2dof",
        # Island-tree mapping scratch (e.g. map_itree2tree): uninitialized when
        # islands have not been computed, so it carries garbage that spuriously
        # differs between an MjData and a copy of it.
        "itree",
    ),
):
    mismatches = []

    for attr in dir(data1):
        # Skip private/internal attributes
        if attr.startswith("_") or callable(getattr(data1, attr)):
            continue

        val1 = getattr(data1, attr)
        val2 = getattr(data2, attr)

        # Skip non-array attributes (e.g. integers, strings, etc.)
        if any(ignore_str in attr for ignore_str in ignore_strs):
            continue
        if not isinstance(val1, np.ndarray) or not isinstance(val2, np.ndarray):
            continue

        if val1.shape != val2.shape:
            mismatches.append((attr, f"Shape mismatch: {val1.shape} vs {val2.shape}"))
            continue

        if not np.allclose(val1, val2, rtol=rtol, atol=atol):
            diff_indices = np.where(~np.isclose(val1, val2, rtol=rtol, atol=atol))
            mismatches.append((attr, f"{len(diff_indices[0])} mismatched elements"))
            if verbose_level > 1:
                print(f"\nMismatch in '{attr}':")
                print(f"data1: {val1[diff_indices]}")
                print(f"data2: {val2[diff_indices]}")

    if verbose_level > 0:
        if not mismatches:
            print("All attributes match.")
        else:
            print(f"\nTotal mismatched attributes: {len(mismatches)}")
            for name, issue in mismatches:
                print(f"- {name}: {issue}")
    return not mismatches


def copy_mjdata(dst, src):
    dst.time = src.time
    mujoco.mju_copy(dst.qpos, src.qpos)
    mujoco.mju_copy(dst.qvel, src.qvel)
    mujoco.mju_copy(dst.act, src.act)
    # mujoco.mju_copy(dst.mocap_pos, src.mocap_pos)
    # mujoco.mju_copy(dst.mocap_quat, src.mocap_quat)
    mujoco.mju_copy(dst.userdata, src.userdata)
    # copy warm-start acceleration
    mujoco.mju_copy(dst.qacc_warmstart, src.qacc_warmstart)
