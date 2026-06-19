"""
Perception utilities for object pose estimation via Redis.

This module provides functionality to retrieve object poses from external
perception systems (e.g., FoundationPose, MegaPose) via Redis pub/sub interface.
"""

import json
import os
import time

import numpy as np


def get_object_pose_from_perception(
    redis_host="127.0.0.1", redis_port=6379, timeout=5.0
):
    """
    Retrieve object pose from FoundationPose tracking via Redis.

    Args:
        redis_host: Redis server host address
        redis_port: Redis server port
        timeout: Maximum time to wait for pose data (seconds)

    Returns:
        tuple: (position, quaternion) where
            position is [x, y, z] in world frame
            quaternion is [qw, qx, qy, qz] in world frame
        Returns (None, None) if unable to get pose
    """
    try:
        from scipy.spatial.transform import Rotation

        import sys

        # tml_vision_utils install location. Set TML_VISION_UTILS_PATH to add it
        # to sys.path; if unset, tml_vision_utils must already be importable.
        tml_vision_utils_path = os.environ.get("TML_VISION_UTILS_PATH")
        if tml_vision_utils_path and tml_vision_utils_path not in sys.path:
            sys.path.insert(0, tml_vision_utils_path)

        from tml_vision_utils.networking.pose_redis_interface import PoseRedisInterface
    except ImportError as e:
        print(f"ERROR: Failed to import required modules for perception: {e}")
        print("Make sure tml_vision_utils is accessible.")
        print("Required packages: redis, scipy")
        return None, None

    print(f"Connecting to Redis at {redis_host}:{redis_port}")
    print("Waiting for object pose from FoundationPose tracking...")

    try:
        pose_interface = PoseRedisInterface(
            redis_host=redis_host, redis_port=redis_port
        )

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                pose_dict = pose_interface.get_pose()

                pose_array = np.array(pose_dict["pose"])
                timestamp = pose_dict["timestamp"]

                position = pose_array[:3]
                quaternion_xyzw = pose_array[3:]

                quaternion_wxyz = np.array(
                    [
                        quaternion_xyzw[3],
                        quaternion_xyzw[0],
                        quaternion_xyzw[1],
                        quaternion_xyzw[2],
                    ]
                )

                rotation = Rotation.from_quat(quaternion_xyzw)
                euler_deg = rotation.as_euler("xyz", degrees=True)

                print("Received object pose from perception:")
                print(
                    f"  Position: [{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}]"
                )
                print(
                    f"  Quaternion (w,x,y,z): [{quaternion_wxyz[0]:.4f}, {quaternion_wxyz[1]:.4f}, {quaternion_wxyz[2]:.4f}, {quaternion_wxyz[3]:.4f}]"
                )
                print(
                    f"  Euler angles (deg): [{euler_deg[0]:.1f}, {euler_deg[1]:.1f}, {euler_deg[2]:.1f}]"
                )
                print(f"  Timestamp: {timestamp:.3f}")

                pose_interface.close()
                return position, quaternion_wxyz

            except AssertionError:
                print(
                    f"\rWaiting for pose data... ({time.time() - start_time:.1f}s / {timeout}s)",
                    end="",
                    flush=True,
                )
                time.sleep(0.1)
            except (KeyError, json.JSONDecodeError) as e:
                print(f"\nError parsing pose data: {e}")
                time.sleep(0.1)

        print(f"\nTimeout: No pose data received after {timeout} seconds")
        print("Make sure the FoundationPose tracking publisher is running:")
        print("  run_foundationpose_tracking_pub_node.py")
        pose_interface.close()
        return None, None

    except Exception as e:
        print(f"ERROR: Failed to connect to Redis or retrieve pose: {e}")
        return None, None
