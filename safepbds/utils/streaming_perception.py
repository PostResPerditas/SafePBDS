"""
Streaming perception module for continuous object pose updates.
"""

import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class PoseUpdate:
    """Container for pose updates with timestamp."""

    position: np.ndarray  # [x, y, z]
    quaternion: np.ndarray  # [qw, qx, qy, qz]
    timestamp: float
    confidence: float = 1.0


class StreamingPerceptionManager:
    """
    Manager for streaming object pose updates from perception system.

    This class runs a background thread that continuously fetches object poses
    from the perception system and makes them available to the main simulation.
    """

    def __init__(
        self,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        update_rate_hz: float = 30.0,
        enable_streaming: bool = True,
        pose_smoothing: bool = True,
        smoothing_factor: float = 0.3,
    ):
        """
        Initialize the streaming perception manager.

        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            update_rate_hz: Target update rate for fetching poses
            enable_streaming: If False, operates in single-shot mode
            pose_smoothing: Apply exponential smoothing to poses
            smoothing_factor: Smoothing factor (0=no smoothing, 1=no update)
        """
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.update_rate_hz = update_rate_hz
        self.enable_streaming = enable_streaming
        self.pose_smoothing = pose_smoothing
        self.smoothing_factor = smoothing_factor

        # Thread management
        self._stop_event = threading.Event()
        self._thread = None
        self._pose_queue = queue.Queue(maxsize=10)

        # Current pose state
        self._current_pose_lock = threading.Lock()
        self._current_pose: Optional[PoseUpdate] = None
        self._smoothed_pose: Optional[PoseUpdate] = None

        # Callbacks for pose updates
        self._pose_callbacks = []

    def start(self):
        """Start the streaming perception thread."""
        if not self.enable_streaming:
            # In single-shot mode, just fetch once
            self._fetch_single_pose()
            return

        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._streaming_loop, daemon=True)
            self._thread.start()
            print(f"Started perception streaming at {self.update_rate_hz}Hz")

    def stop(self):
        """Stop the streaming perception thread."""
        if self._thread and self._thread.is_alive():
            self._stop_event.set()
            self._thread.join(timeout=2.0)
            print("Stopped perception streaming")

    def get_latest_pose(self, timeout: float = 0.01) -> Optional[PoseUpdate]:
        """
        Get the latest object pose.

        Args:
            timeout: Max time to wait for pose if none available

        Returns:
            Latest PoseUpdate or None if not available
        """
        with self._current_pose_lock:
            if self.pose_smoothing and self._smoothed_pose:
                return self._smoothed_pose
            return self._current_pose

    def wait_for_initial_pose(self, timeout: float = 5.0) -> Optional[PoseUpdate]:
        """
        Wait for the first pose to be available after starting streaming.

        Args:
            timeout: Maximum time to wait for initial pose in seconds

        Returns:
            First PoseUpdate or None if timeout expires
        """
        print("Waiting for initial perception data...")
        start_time = time.time()

        while time.time() - start_time < timeout:
            pose = self.get_latest_pose()
            if pose is not None:
                print(
                    f"Initial pose received: pos={pose.position}, quat={pose.quaternion}"
                )
                return pose
            time.sleep(0.05)  # Poll at 20Hz

        print(f"Warning: No initial pose received within {timeout}s timeout")
        return None

    def register_callback(self, callback: Callable[[PoseUpdate], None]):
        """Register a callback for pose updates."""
        self._pose_callbacks.append(callback)

    def _streaming_loop(self):
        """Background thread for continuous pose fetching."""
        try:
            import sys

            # tml_vision_utils install location. Set TML_VISION_UTILS_PATH to add
            # it to sys.path; if unset, tml_vision_utils must already be importable.
            tml_vision_utils_path = os.environ.get("TML_VISION_UTILS_PATH")
            if tml_vision_utils_path and tml_vision_utils_path not in sys.path:
                sys.path.insert(0, tml_vision_utils_path)
            from tml_vision_utils.networking.pose_redis_interface import (
                PoseRedisInterface,
            )
        except ImportError as e:
            print(
                f"ERROR: Failed to import required modules for streaming perception: {e}"
            )
            return

        update_period = 1.0 / self.update_rate_hz

        # Create persistent Redis connection for streaming
        try:
            pose_interface = PoseRedisInterface(
                redis_host=self.redis_host, redis_port=self.redis_port
            )
        except Exception as e:
            print(f"ERROR: Failed to connect to Redis for streaming perception: {e}")
            return

        while not self._stop_event.is_set():
            try:
                # Fetch new pose from persistent Redis connection
                pose_dict = pose_interface.get_pose()

                pose_array = np.array(pose_dict["pose"])
                timestamp = pose_dict["timestamp"]

                position = pose_array[:3]
                quaternion_xyzw = pose_array[3:]

                # Convert to [w, x, y, z] format
                quaternion_wxyz = np.array(
                    [
                        quaternion_xyzw[3],
                        quaternion_xyzw[0],
                        quaternion_xyzw[1],
                        quaternion_xyzw[2],
                    ]
                )

                pose_update = PoseUpdate(
                    position=position, quaternion=quaternion_wxyz, timestamp=timestamp
                )

                # Update current pose
                with self._current_pose_lock:
                    self._current_pose = pose_update

                    # Apply smoothing if enabled
                    if self.pose_smoothing:
                        self._apply_smoothing(pose_update)

                # Trigger callbacks
                for callback in self._pose_callbacks:
                    try:
                        callback(pose_update)
                    except Exception as e:
                        print(f"Callback error: {e}")

                # Rate limiting
                time.sleep(update_period)

            except AssertionError:
                # No pose data available yet, wait and retry
                time.sleep(update_period)
            except Exception:
                # Silently continue on errors to avoid spamming console
                time.sleep(update_period)

        # Clean up Redis connection when stopping
        try:
            pose_interface.close()
        except:
            pass

    def _apply_smoothing(self, new_pose: PoseUpdate):
        """Apply exponential smoothing to pose updates."""
        if self._smoothed_pose is None:
            self._smoothed_pose = new_pose
            return

        # Smooth position
        smoothed_pos = (
            self.smoothing_factor * self._smoothed_pose.position
            + (1 - self.smoothing_factor) * new_pose.position
        )

        # Smooth quaternion using SLERP
        from scipy.spatial.transform import Rotation, Slerp

        # Convert quaternions to scipy format [x, y, z, w]
        q1_xyzw = np.array(
            [
                self._smoothed_pose.quaternion[1],
                self._smoothed_pose.quaternion[2],
                self._smoothed_pose.quaternion[3],
                self._smoothed_pose.quaternion[0],
            ]
        )
        q2_xyzw = np.array(
            [
                new_pose.quaternion[1],
                new_pose.quaternion[2],
                new_pose.quaternion[3],
                new_pose.quaternion[0],
            ]
        )

        # Create rotations
        rot1 = Rotation.from_quat(q1_xyzw)
        rot2 = Rotation.from_quat(q2_xyzw)

        # SLERP interpolation
        times = [0, 1]
        rotations = Rotation.concatenate([rot1, rot2])
        slerp = Slerp(times, rotations)
        smoothed_rot = slerp(1 - self.smoothing_factor)

        # Convert back to [w, x, y, z] format
        smoothed_quat_xyzw = smoothed_rot.as_quat()
        smoothed_quat = np.array(
            [
                smoothed_quat_xyzw[3],
                smoothed_quat_xyzw[0],
                smoothed_quat_xyzw[1],
                smoothed_quat_xyzw[2],
            ]
        )

        self._smoothed_pose = PoseUpdate(
            position=smoothed_pos,
            quaternion=smoothed_quat,
            timestamp=new_pose.timestamp,
            confidence=new_pose.confidence,
        )

    def _fetch_single_pose(self):
        """Fetch a single pose (for non-streaming mode)."""
        from safepbds.utils.perception_utils import get_object_pose_from_perception

        position, quaternion = get_object_pose_from_perception(
            self.redis_host, self.redis_port, timeout=5.0
        )

        if position is not None and quaternion is not None:
            with self._current_pose_lock:
                self._current_pose = PoseUpdate(
                    position=position, quaternion=quaternion, timestamp=time.time()
                )
