"""
Configuration loader for Franka Deoxys utilities.
Loads parameters from JSON configuration file.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class FrankaConfig:
    """Class to load and manage Franka robot configuration."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration loader.

        Args:
            config_path: Path to JSON config file. If None, uses default path.
        """
        if config_path is None:
            # Default path relative to this file
            config_path = (
                Path(__file__).parent / "configs" / "franka_deoxys_config.json"
            )
        else:
            config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r") as f:
            self.config = json.load(f)

        logger.info(f"Loaded Franka configuration from {config_path}")

    def get_robot_interface_config(self) -> Dict[str, Any]:
        """Get robot interface configuration."""
        return self.config["robot_interface"]

    def get_default_X_WO(self) -> tuple:
        """
        Get default object pose in world frame when perception is not available.

        Returns:
            Tuple of (position, quaternion) as numpy arrays
        """
        # Use the world_frame X_WO which has the correct table height
        pose_config = self.config["world_frame"]["X_WO"]
        p_WO = np.array(pose_config["p_WO"])
        q_WO = np.array(pose_config["q_WO"])
        return p_WO, q_WO

    def get_bin_position(self) -> np.ndarray:
        """Get bin position for dropping objects."""
        return np.array(self.config["poses"]["p_W_bin"]["position"])

    def get_reset_joint_positions(self) -> list:
        """Get joint positions for reset configuration."""
        return self.config["poses"]["reset_joint_positions"]["values"]

    def get_X_EH(self) -> np.ndarray:
        """
        Get 4x4 transformation matrix from Franka end-effector to Allegro hand base (X_EH).

        Returns:
            4x4 transformation matrix X_EH
        """
        transform = self.config["transforms"]["X_EH"]
        X_EH = np.eye(4)
        X_EH[:3, 3] = transform["p_EH"]
        X_EH[:3, :3] = np.array(transform["R_EH"])
        # print("X_EH:\n", X_EH)
        return X_EH

    def get_X_HE(self) -> np.ndarray:
        """
        Get 4x4 transformation matrix from Allegro hand base to Franka end-effector (X_HE).

        This is computed as the inverse of X_EH.

        Returns:
            4x4 transformation matrix X_HE = inv(X_EH)
        """
        X_EH = self.get_X_EH()
        X_HE = np.linalg.inv(X_EH)
        # print("X_HE:\n", X_HE)
        return X_HE

    def get_X_EG(self) -> np.ndarray:
        """
        Get 4x4 transformation matrix from Franka end-effector to gripper site (X_EG).

        Returns:
            4x4 transformation matrix X_EG
        """
        transform = self.config["transforms"]["X_EG"]
        X_EG = np.eye(4)
        X_EG[:3, 3] = transform["p_EG"]
        X_EG[:3, :3] = np.array(transform["R_EG"])
        return X_EG

    def get_X_GE(self) -> np.ndarray:
        """
        Get 4x4 transformation matrix from gripper site to Franka end-effector (X_GE).

        This is computed as the inverse of X_EG.

        Returns:
            4x4 transformation matrix X_GE = inv(X_EG)
        """
        X_EG = self.get_X_EG()
        X_GE = np.linalg.inv(X_EG)
        return X_GE

    def get_motion_parameters(self) -> Dict[str, Any]:
        """Get motion control parameters."""
        params = self.config["motion_parameters"]
        return {
            "lift_height": params["lift_height"]["value"],
            "drop_height": params["drop_height"]["value"],
            "main_motion_steps": params["motion_steps"]["main_motion_steps"],
            "settling_steps": params["motion_steps"]["settling_steps"],
            "gripper_steps": params["motion_steps"]["gripper_steps"],
        }

    def get_gripper_parameters(self) -> Dict[str, Any]:
        """Get gripper control parameters."""
        params = self.config["gripper_parameters"]
        return {
            "default_grasp_force": params["default_grasp_force"]["value"],
            "gripper_open_width": params["gripper_open_width"]["value"],
            "gripper_close_action": params["gripper_close_action"]["value"],
        }

    def get_control_gains(self) -> Dict[str, Any]:
        """Get control gains for OSC controller."""
        params = self.config["control_parameters"]
        return {
            "position_gain": params["position_gain"]["value"],
            "orientation_gain": params["orientation_gain"]["value"],
            "position_clip_min": params["position_clip_range"]["min"],
            "position_clip_max": params["position_clip_range"]["max"],
            "orientation_clip_min": params["orientation_clip_range"]["min"],
            "orientation_clip_max": params["orientation_clip_range"]["max"],
        }

    def get_workspace_limits(self) -> Dict[str, tuple]:
        """
        Get workspace limits for validation.

        Returns:
            Dictionary with x_range, y_range, z_range as (min, max) tuples
        """
        limits = self.config["workspace_limits"]
        return {
            "x_range": (limits["x_range"]["min"], limits["x_range"]["max"]),
            "y_range": (limits["y_range"]["min"], limits["y_range"]["max"]),
            "z_range": (limits["z_range"]["min"], limits["z_range"]["max"]),
        }

    def validate_position(self, position: np.ndarray) -> bool:
        """
        Check if a position is within workspace limits.

        Args:
            position: 3D position to validate

        Returns:
            True if position is within limits
        """
        limits = self.get_workspace_limits()

        x_valid = limits["x_range"][0] <= position[0] <= limits["x_range"][1]
        y_valid = limits["y_range"][0] <= position[1] <= limits["y_range"][1]
        z_valid = limits["z_range"][0] <= position[2] <= limits["z_range"][1]

        if not (x_valid and y_valid and z_valid):
            logger.warning(f"Position {position} is outside workspace limits")
            return False

        return True

    def allegro_wrist_to_franka_ee(
        self, allegro_pose: np.ndarray, apply_world_transform: bool = True
    ) -> np.ndarray:
        """
        Convert Allegro wrist pose to Franka end-effector pose.

        Following dex_grasp convention: X_BE = X_BP @ X_PH @ inv(X_EH)
        where:
        - B: Franka base frame
        - P: Point cloud/object center frame (SafePBDS world in our case)
        - H: Allegro hand/wrist frame
        - E: Franka end-effector frame

        Args:
            allegro_pose: Pose in Allegro wrist frame [x, y, z, qw, qx, qy, qz]
            apply_world_transform: If True, apply transform from SafePBDS world to Franka base frame

        Returns:
            Pose in Franka end-effector frame [x, y, z, qw, qx, qy, qz]
        """
        # Convert pose to 4x4 matrix
        from scipy.spatial.transform import Rotation as R

        # X_PH: Transform from SafePBDS world (P) to Hand/wrist (H)
        X_PH = np.eye(4)
        X_PH[:3, 3] = allegro_pose[:3]

        # Convert quaternion wxyz to rotation matrix
        quat_wxyz = allegro_pose[3:7]
        quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
        X_PH[:3, :3] = R.from_quat(quat_xyzw).as_matrix()

        # X_BP: Transform from Franka base (B) to SafePBDS world/object (P)
        X_BP = np.eye(4)
        if apply_world_transform:
            world_transform = self.config["world_frame"]["X_WO"]
            X_BP[:3, 3] = world_transform["p_WO"]
            # Identity rotation (both frames aligned)

        # Get X_EH transform (Franka end-effector to Allegro hand)
        X_EH = self.get_X_EH()

        # Compute X_BE = X_BP @ X_PH @ inv(X_EH)
        X_BE = X_BP @ X_PH @ np.linalg.inv(X_EH)

        # Extract position
        franka_pos = X_BE[:3, 3]

        # Extract rotation and convert to quaternion
        rot = R.from_matrix(X_BE[:3, :3])
        quat_xyzw = rot.as_quat()
        # Convert to wxyz format
        franka_quat_wxyz = np.array(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
        )

        return np.concatenate([franka_pos, franka_quat_wxyz])

    def franka_ee_to_allegro_wrist(self, franka_pose: np.ndarray) -> np.ndarray:
        """
        Convert Franka end-effector pose to Allegro wrist pose.

        Args:
            franka_pose: Pose in Franka end-effector frame [x, y, z, qw, qx, qy, qz]

        Returns:
            Pose in Allegro wrist frame [x, y, z, qw, qx, qy, qz]
        """
        # Convert pose to 4x4 matrix
        from scipy.spatial.transform import Rotation as R

        X_WE = np.eye(4)
        X_WE[:3, 3] = franka_pose[:3]

        # Convert quaternion wxyz to rotation matrix
        quat_wxyz = franka_pose[3:7]
        quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
        X_WE[:3, :3] = R.from_quat(quat_xyzw).as_matrix()

        # Get transform (Franka to Allegro)
        X_EH = self.get_X_EH()

        # Compute Allegro pose in world frame
        X_WH = X_WE @ X_EH

        # Extract position
        allegro_pos = X_WH[:3, 3]

        # Extract rotation and convert to quaternion
        rot = R.from_matrix(X_WH[:3, :3])
        quat_xyzw = rot.as_quat()
        # Convert to wxyz format
        allegro_quat_wxyz = np.array(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
        )

        return np.concatenate([allegro_pos, allegro_quat_wxyz])

    def save(self, path: Optional[str] = None):
        """
        Save current configuration to file.

        Args:
            path: Path to save configuration. If None, overwrites original file.
        """
        if path is None:
            path = Path(__file__).parent / "configs" / "franka_deoxys_config.json"
        else:
            path = Path(path)

        with open(path, "w") as f:
            json.dump(self.config, f, indent=2)

        logger.info(f"Saved configuration to {path}")


# Convenience function for loading default config
def load_default_config() -> FrankaConfig:
    """Load the default Franka configuration."""
    return FrankaConfig()
