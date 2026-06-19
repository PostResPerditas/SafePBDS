"""
Franka robot control utilities using Deoxys framework.

Frame Conventions:
- W: World frame (SafePBDS coordinate system)
- H: Hand/wrist frame (Allegro hand base frame)
- E: End-effector frame (Franka flange frame)
- B: Base frame (Franka base frame)
- P: Point cloud/object frame (used in transform chains)

Transform Nomenclature:
- X_AB: Transform from frame A to frame B
- p_AB: Position vector from frame A to frame B
- q_AB: Quaternion rotation from frame A to frame B
- R_AB: Rotation matrix from frame A to frame B

Key Transforms:
- X_WH: World to hand/wrist transform (target for grasping)
- X_WE: World to end-effector transform (direct robot control)
- X_EH: End-effector to hand transform (fixed mounting transform)
- X_BE: Base to end-effector transform (robot kinematics)
- X_BW: Base to world transform (world frame offset)

Transform Chain for Hand Control:
X_BE = X_BW @ X_WH @ inv(X_EH)

Quaternion Convention:
- SafePBDS uses [w, x, y, z] format
- Deoxys uses [x, y, z, w] format
- Conversions are handled internally
"""

import numpy as np
import time
import threading
from typing import Tuple
import logging
from scipy.spatial.transform import Rotation as R

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from deoxys.franka_interface import FrankaInterface
    from deoxys.utils.config_utils import get_default_controller_config
    from deoxys import config_root

    DEOXYS_AVAILABLE = True
except ImportError:
    logger.warning("Deoxys not available. Robot control functions will be mocked.")
    DEOXYS_AVAILABLE = False

# Import MuJoCo for IK computation
import os

MUJOCO_AVAILABLE = False
mujoco = None
try:
    # Set MUJOCO_GL to avoid GLFW issues in headless mode
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    import mujoco

    MUJOCO_AVAILABLE = True
except Exception as e:
    logger.warning(f"MuJoCo not available for IK computation: {e}")
    MUJOCO_AVAILABLE = False
    mujoco = None


# Franka Panda joint limits (radians) from panda.xml
FRANKA_JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],  # joint1
        [-1.7628, 1.7628],  # joint2
        [-2.8973, 2.8973],  # joint3
        [-3.0718, -0.0698],  # joint4
        [-2.8973, 2.8973],  # joint5
        [-0.0175, 3.7525],  # joint6
        [-2.8973, 2.8973],  # joint7
    ]
)


def check_joint_limits(q: np.ndarray, margin: float = 0.01) -> bool:
    """
    Check if joint configuration is within safe limits.

    Args:
        q: 7-DOF joint configuration (radians)
        margin: Safety margin from limits (radians, default: 0.01 rad ~ 0.57 degrees)

    Returns:
        True if all joints are within safe limits, False otherwise
    """
    q = np.asarray(q).flatten()
    if len(q) != 7:
        logger.error(f"Expected 7 joint positions, got {len(q)}")
        return False

    lower_limits = FRANKA_JOINT_LIMITS[:, 0] + margin
    upper_limits = FRANKA_JOINT_LIMITS[:, 1] - margin

    # Check if all joints are within limits
    within_limits = np.all((q >= lower_limits) & (q <= upper_limits))

    if not within_limits:
        # Log which joints are violating limits
        violations = []
        for i in range(7):
            if q[i] < lower_limits[i]:
                violations.append(
                    f"joint{i + 1}: {q[i]:.4f} < {lower_limits[i]:.4f} (lower limit)"
                )
            elif q[i] > upper_limits[i]:
                violations.append(
                    f"joint{i + 1}: {q[i]:.4f} > {upper_limits[i]:.4f} (upper limit)"
                )

        if violations:
            logger.warning(f"Joint limit violations: {', '.join(violations)}")

    return within_limits


class FrankaController:
    """
    Controller class for Franka robot using Deoxys framework.
    """

    def __init__(
        self,
        interface_cfg: str = "charmander.yml",
        controller_type: str = "OSC_POSE",
        use_visualizer: bool = False,
        mock_mode: bool = False,
    ):
        """
        Initialize Franka controller.

        Args:
            interface_cfg: Path to interface config file (relative to deoxys config_root)
            controller_type: Type of controller (OSC_POSE, OSC_POSITION, JOINT_POSITION, etc.)
            use_visualizer: Whether to use PyBullet visualizer
            mock_mode: If True, runs in simulation mode without real hardware connection
        """
        self.robot_interface = None
        self.controller_type = controller_type
        self.interface_cfg = interface_cfg
        self.mock_mode = mock_mode

        self.reset_joint_positions = [
            0.09162008114028396,
            -0.19826458111314524,
            -0.01990020486871322,
            -2.4732269941140346,
            -0.01307073642274261,
            2.30396583422025,
            0.785,
        ]

        # Read control frequency from interface config
        self.control_freq = self._read_policy_rate_from_config()

        # Rate limiting for non-blocking joint position commands
        self._last_send_time = 0.0
        self._min_send_interval = 1.0 / self.control_freq  # Minimum time between sends

        # Keepalive thread state
        self._keepalive_running = False
        self._keepalive_thread = None
        self._keepalive_lock = threading.Lock()
        self._keepalive_q = None
        self._keepalive_use_impedance = True
        self._keepalive_has_explicit_target = False

        if DEOXYS_AVAILABLE:
            self._initialize_robot(use_visualizer)
        elif not mock_mode:
            logger.warning(
                "Deoxys not available and mock_mode=False. Controller will have limited functionality."
            )

    def _read_policy_rate_from_config(self) -> float:
        """
        Read POLICY_RATE from the interface config file.

        Returns:
            Policy rate in Hz from config file, or default value if not found
        """
        try:
            if DEOXYS_AVAILABLE:
                import yaml

                config_path = f"{config_root}/{self.interface_cfg}"
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                    policy_rate = config.get("CONTROL", {}).get("POLICY_RATE")
                    if policy_rate is not None:
                        logger.info(
                            f"Read POLICY_RATE={policy_rate} Hz from {self.interface_cfg}"
                        )
                        return float(policy_rate)
        except Exception as e:
            logger.warning(f"Could not read POLICY_RATE from {self.interface_cfg}: {e}")

        # Default fallback
        default_rate = 20.0
        logger.warning(f"Using default control_freq={default_rate} Hz")
        return default_rate

    def _initialize_robot(self, use_visualizer: bool = False):
        """Initialize connection to the physical robot."""
        try:
            if self.mock_mode:
                logger.info("Initializing Franka robot interface in MOCK MODE...")
                self.robot_interface = FrankaInterface(
                    config_root + "/charmander.yml",
                    control_freq=self.control_freq,
                    has_gripper=False,  # No gripper, dexterous hand is mounted
                    use_visualizer=use_visualizer,
                    mock_mode=True,
                )
                logger.info(
                    "Mock robot interface initialized successfully (no gripper)"
                )
            else:
                logger.info(
                    f"Initializing Franka robot interface from {self.interface_cfg}..."
                )
                config_path = f"{config_root}/{self.interface_cfg}"
                self.robot_interface = FrankaInterface(
                    config_path,
                    control_freq=self.control_freq,
                    has_gripper=False,  # No gripper, dexterous hand is mounted
                    use_visualizer=use_visualizer,
                    mock_mode=False,
                )
                logger.info("Robot interface initialized successfully (no gripper)")

            while not self.robot_interface.received_states:
                logger.info("Waiting for robot state...")
                time.sleep(0.5)

            logger.info("Robot state received")

            if self.robot_interface.last_eef_pose is not None:
                pos = self.robot_interface.last_eef_pose[:3, 3]
                logger.info(f"Current robot position: {pos}")

        except Exception as e:
            logger.error(f"Failed to initialize robot: {e}")
            self.robot_interface = None

    def move_to_X_WH(
        self,
        X_WH: np.ndarray,
        num_steps: int = 80,
        visualize_ik: bool = False,
        position_tolerance: float = 0.01,  # Position tolerance in meters
        required_settling_steps: int = 3,  # Number of steps within tolerance for convergence
    ) -> Tuple[bool, np.ndarray]:
        """
        Move robot end-effector to achieve target hand wrist pose in world frame.

        Frame conventions:
        - W: World frame (SafePBDS coordinate system)
        - H: Hand/wrist frame (Allegro hand base frame)
        - E: End-effector frame (Franka flange frame)
        - B: Base frame (Franka base frame)

        Transform chain: X_WE = X_WH @ inv(X_EH)
        where X_EH is the fixed transform from end-effector to hand

        Args:
            X_WH: Target hand wrist pose as 4x4 transformation matrix
            num_steps: Number of control steps for main motion
            visualize_ik: If True, visualize IK solving process in MuJoCo viewer
            position_tolerance: Position tolerance in meters for convergence (default: 0.01)
            required_settling_steps: Number of consecutive steps within tolerance for convergence (default: 5)

        Returns:
            Tuple of (success flag, achieved hand pose as 4x4 matrix)
        """
        # Load configuration
        from safepbds.utils.franka_config_loader import load_default_config

        config = load_default_config()

        # Get X_EH transform (end-effector to hand)
        X_EH = config.get_X_EH()

        # print(f"X_EH (end-effector to hand transform):\n{X_EH}", flush=True)
        # print(f"X_HE (hand to end-effector transform):\n{np.linalg.inv(X_EH)}", flush=True)
        # print(f"Commanded X_WH:\n{X_WH}", flush=True)

        # Compute X_WE = X_WH @ inv(X_EH)
        X_WE = X_WH @ np.linalg.inv(X_EH)
        # print(f"Computed X_WE (target end-effector pose):\n{X_WE}", flush=True)

        # Delegate to move_to_X_WE
        success, X_WE_achieved = self.move_to_X_WE(
            X_WE,
            num_steps=num_steps,
            visualize_ik=visualize_ik,
            position_tolerance=position_tolerance,
            required_settling_steps=required_settling_steps,
        )
        X_WH_achieved = X_WE_achieved @ X_EH
        # Convert achieved end-effector pose back to hand pose
        return success, X_WH_achieved

    def move_to_X_WE(
        self,
        target_X_WE: np.ndarray,
        num_steps: int = 80,
        visualize_ik: bool = False,
        position_tolerance: float = 0.01,  # Position tolerance in meters
        required_settling_steps: int = 5,  # Number of steps within tolerance for convergence
    ) -> Tuple[bool, np.ndarray]:
        """
        Move robot end-effector directly to target pose in world frame.

        This function directly controls the end-effector position without
        any hand frame transformations.

        Frame conventions:
        - W: World frame (SafePBDS coordinate system)
        - E: End-effector frame (Franka flange frame)
        - B: Base frame (Franka base frame)

        Note: In SafePBDS, W and B are the same frame.

        Args:
            X_WE: Target end-effector pose as 4x4 transformation matrix
            num_steps: Number of control steps for main motion
            visualize_ik: If True, visualize IK solving process in MuJoCo viewer
            position_tolerance: Position tolerance in meters for convergence (default: 0.01)
            required_settling_steps: Number of consecutive steps within tolerance for convergence (default: 5)

        Returns:
            Tuple of (success flag, achieved pose as 4x4 matrix)
        """
        if not DEOXYS_AVAILABLE or self.robot_interface is None:
            logger.warning("Robot not available, simulating motion...")
            time.sleep(2.0)
            return True, target_X_WE

        try:
            # Wait for robot state
            timeout_counter = 0
            while self.robot_interface.state_buffer_size == 0:
                if timeout_counter > 10:
                    # print("ERROR: Timeout waiting for robot state", flush=True)
                    pass
                    return False, target_X_WE
                logger.warning("Robot state not received")
                time.sleep(0.5)
                timeout_counter += 1

            # Compute IK for final target using current joint positions
            q_current = np.array(self.robot_interface.last_q)
            q_target = self._compute_ik_for_X_WE(
                target_X_WE, q_current, visualize=visualize_ik
            )

            # Get JOINT_POSITION controller config
            controller_cfg = get_default_controller_config("JOINT_POSITION")

            # Send target commands continuously until convergence
            converged = False
            settling_steps = 0
            max_iterations = num_steps
            1.0 / self.control_freq

            for _ in range(max_iterations):
                # Send joint position command
                action = q_target.tolist() + [-1.0]
                self.robot_interface.control(
                    controller_type="JOINT_POSITION",
                    action=action,
                    controller_cfg=controller_cfg,
                )

                # Check convergence
                q_current = np.array(self.robot_interface.last_q)
                joint_error = np.linalg.norm(q_current - q_target)

                if joint_error < position_tolerance:
                    settling_steps += 1
                    if settling_steps >= required_settling_steps:
                        converged = True
                        break
                else:
                    settling_steps = 0

            # Get achieved end-effector pose
            X_WE_achieved = self.robot_interface.last_eef_pose.copy()

            # For success check, we rely on joint convergence (already checked above)
            # rather than pose error, because the IK solver may find a solution that
            # achieves the target joints but has small pose deviations due to numerical precision.
            # We still compute pose errors for informational purposes.

            # Extract target position and rotation for error reporting
            target_p_WE = target_X_WE[:3, 3]
            target_R_WE = target_X_WE[:3, :3]

            # Compute pose errors for informational/debug purposes
            p_WE_error = X_WE_achieved[:3, 3] - target_p_WE

            R_WE_target = R.from_matrix(target_R_WE)
            R_WE_achieved = R.from_matrix(X_WE_achieved[:3, :3])
            rot_error = (
                R_WE_achieved.inv() * R_WE_target
            ).magnitude()  # angle in radians

            # print(f"Position error: {p_WE_error}", flush=True)
            # print(f"Position error (mm): [{p_WE_error[0]*1000:.2f}, {p_WE_error[1]*1000:.2f}, {p_WE_error[2]*1000:.2f}]", flush=True)
            # print(f"Position error norm: {np.linalg.norm(p_WE_error)*1000:.2f}mm", flush=True)
            # print(f"Rotation error: {np.degrees(rot_error):.2f} degrees", flush=True)
            # print(f"Converged: {converged}", flush=True)

            # Success if both position and rotation are within tolerance
            rotation_tolerance_deg = 5.0  # 5 degrees
            success = (np.linalg.norm(p_WE_error) < position_tolerance) and (
                np.degrees(rot_error) < rotation_tolerance_deg
            )
            # print(
            #     f"Success: {success} (pos_norm < {position_tolerance_m*1000}mm AND rot_error < {rotation_tolerance_deg}deg)",
            #     flush=True,
            # )

            if not success:
                # Print detailed failure information when motion fails
                print("\n[Franka Controller] Motion failed to converge", flush=True)
                print(f"  Position error: {p_WE_error * 1000}", flush=True)
                print(
                    f"  Position error norm: {np.linalg.norm(p_WE_error) * 1000:.2f}mm",
                    flush=True,
                )
                print(
                    f"  Rotation error: {np.degrees(rot_error):.2f} degrees", flush=True
                )
                print(f"  Converged: {converged}", flush=True)

                if np.linalg.norm(p_WE_error) >= position_tolerance:
                    logger.warning(
                        f"Failed to reach target position within tolerance: {np.linalg.norm(p_WE_error) * 1000:.2f}mm > {position_tolerance * 1000}mm"
                    )
                    print(
                        f"  Position tolerance exceeded: {np.linalg.norm(p_WE_error) * 1000:.2f}mm > {position_tolerance * 1000}mm",
                        flush=True,
                    )
                if np.degrees(rot_error) >= rotation_tolerance_deg:
                    logger.warning(
                        f"Failed to reach target orientation within tolerance: {np.degrees(rot_error):.2f}deg > {rotation_tolerance_deg}deg"
                    )
                    print(
                        f"  Rotation tolerance exceeded: {np.degrees(rot_error):.2f}deg > {rotation_tolerance_deg}deg",
                        flush=True,
                    )

            # print(f"Returning achieved_X_WE:\n{X_WE_achieved}", flush=True)
            return success, X_WE_achieved

        except RuntimeError as e:
            # Handle IK failures (e.g., joint limit violations)
            error_msg = str(e)
            if "joint limits" in error_msg.lower():
                print(
                    "\n[Franka Controller] IK solution violates joint limits - rejecting wrist pose",
                    flush=True,
                )
                logger.warning(f"Wrist pose rejected due to joint limit violation: {e}")
            else:
                logger.error(f"Runtime error during motion: {e}")
                import traceback
                import sys

                traceback.print_exc(file=sys.stdout)
            return False, target_X_WE
        except Exception as e:
            logger.error(f"Failed to move to end-effector pose: {e}")
            import traceback
            import sys

            traceback.print_exc(file=sys.stdout)
            # print(f"EXCEPTION in move_to_X_WE: {e}", file=sys.stdout)
            return False, target_X_WE

    def move_to_X_WE_cartesian(
        self,
        target_X_WE: np.ndarray,
        num_steps: int = 80,
        position_tolerance: float = 0.01,
        rotation_tolerance_deg: float = 5.0,
        required_settling_steps: int = 3,
        kp_pos: float = 3.0,
        kp_rot: float = 1.5,
    ) -> Tuple[bool, np.ndarray]:
        """
        Move end-effector to target pose using OSC_POSE (Cartesian control).

        Uses operational space control with delta commands, bypassing IK entirely.
        This avoids joint limit violations that can occur with the IK-based approach.

        Args:
            target_X_WE: Target end-effector pose as 4x4 transformation matrix
            num_steps: Maximum number of control steps
            position_tolerance: Position tolerance in meters for convergence
            rotation_tolerance_deg: Rotation tolerance in degrees for convergence
            required_settling_steps: Consecutive steps within tolerance for convergence
            kp_pos: Proportional gain for position error
            kp_rot: Proportional gain for rotation error

        Returns:
            Tuple of (success flag, achieved pose as 4x4 matrix)
        """
        if not DEOXYS_AVAILABLE or self.robot_interface is None:
            logger.warning("Robot not available, simulating motion...")
            time.sleep(2.0)
            return True, target_X_WE

        try:
            # Wait for robot state
            timeout_counter = 0
            while self.robot_interface.state_buffer_size == 0:
                if timeout_counter > 10:
                    return False, target_X_WE
                logger.warning("Robot state not received")
                time.sleep(0.5)
                timeout_counter += 1

            controller_cfg = get_default_controller_config("OSC_POSE")

            target_pos = target_X_WE[:3, 3]
            target_rot = R.from_matrix(target_X_WE[:3, :3])

            settling_steps = 0

            for step in range(num_steps):
                X_WE_current = self.robot_interface.last_eef_pose
                if X_WE_current is None:
                    continue

                current_pos = X_WE_current[:3, 3]
                current_rot = R.from_matrix(X_WE_current[:3, :3])

                # Position delta
                pos_error = target_pos - current_pos
                pos_error_norm = np.linalg.norm(pos_error)

                # Rotation delta as axis-angle in world frame
                rot_error = (target_rot * current_rot.inv()).as_rotvec()
                rot_error_mag = np.linalg.norm(rot_error)

                # Check convergence
                if (
                    pos_error_norm < position_tolerance
                    and np.degrees(rot_error_mag) < rotation_tolerance_deg
                ):
                    settling_steps += 1
                    if settling_steps >= required_settling_steps:
                        break
                else:
                    settling_steps = 0

                # Compute action: [dx, dy, dz, dax, day, daz, gripper]
                action = np.zeros(7)
                action[:3] = np.clip(pos_error * kp_pos, -1.0, 1.0)
                action[3:6] = np.clip(rot_error * kp_rot, -0.5, 0.5)
                action[6] = -1.0  # No gripper action

                self.robot_interface.control(
                    controller_type="OSC_POSE",
                    action=action.tolist(),
                    controller_cfg=controller_cfg,
                )

            # Get achieved pose
            X_WE_achieved = self.robot_interface.last_eef_pose.copy()
            p_error = np.linalg.norm(X_WE_achieved[:3, 3] - target_pos)
            r_error_deg = np.degrees(
                (R.from_matrix(X_WE_achieved[:3, :3]).inv() * target_rot).magnitude()
            )

            success = (
                p_error < position_tolerance and r_error_deg < rotation_tolerance_deg
            )

            if not success:
                print(
                    "\n[Franka Controller] Cartesian motion did not fully converge",
                    flush=True,
                )
                print(
                    f"  Position error: {p_error * 1000:.2f}mm, Rotation error: {r_error_deg:.2f}deg",
                    flush=True,
                )

            return success, X_WE_achieved

        except Exception as e:
            logger.error(f"Failed Cartesian move: {e}")
            import traceback
            import sys

            traceback.print_exc(file=sys.stdout)
            return False, target_X_WE

    def move_to_X_WH_cartesian(
        self,
        X_WH: np.ndarray,
        num_steps: int = 80,
        position_tolerance: float = 0.01,
        rotation_tolerance_deg: float = 5.0,
        required_settling_steps: int = 3,
    ) -> Tuple[bool, np.ndarray]:
        """
        Move to target hand wrist pose using Cartesian control (OSC_POSE).

        Converts X_WH to X_WE and delegates to move_to_X_WE_cartesian.

        Args:
            X_WH: Target hand wrist pose as 4x4 transformation matrix
            num_steps: Maximum number of control steps
            position_tolerance: Position tolerance in meters
            rotation_tolerance_deg: Rotation tolerance in degrees
            required_settling_steps: Consecutive steps within tolerance

        Returns:
            Tuple of (success flag, achieved hand pose as 4x4 matrix)
        """
        from safepbds.utils.franka_config_loader import load_default_config

        config = load_default_config()
        X_EH = config.get_X_EH()

        # X_WE = X_WH @ inv(X_EH)
        X_WE = X_WH @ np.linalg.inv(X_EH)

        success, X_WE_achieved = self.move_to_X_WE_cartesian(
            X_WE,
            num_steps=num_steps,
            position_tolerance=position_tolerance,
            rotation_tolerance_deg=rotation_tolerance_deg,
            required_settling_steps=required_settling_steps,
        )

        # Convert achieved pose back to hand frame
        X_WH_achieved = X_WE_achieved @ X_EH

        return success, X_WH_achieved

    def _compute_ik_for_X_WE(
        self,
        X_WE_target: np.ndarray,
        q_current: np.ndarray,
        visualize: bool = False,
    ) -> np.ndarray:
        """
        Compute inverse kinematics for a target pose using the robot interface's MuJoCo model.

        Args:
            X_WE_target: 4x4 transformation matrix from world to end-effector
            q_current: Current 7-DOF joint configuration
            visualize: If True, opens MuJoCo viewer to visualize IK solving process

        Returns:
            7-DOF joint configuration to reach target pose
        """
        global mujoco
        if not MUJOCO_AVAILABLE or mujoco is None:
            logger.error("MuJoCo is not available. Cannot compute IK.")
            raise RuntimeError(
                "MuJoCo is required for IK computation but is not available. "
                "Please ensure MuJoCo is properly installed."
            )

        # Load model from Deoxys (this might have inconsistent kinematics)
        from deoxys import ROOT_PATH

        model = mujoco.MjModel.from_xml_path(
            os.path.join(ROOT_PATH, "./assets/franka_emika_panda/scene.xml")
        )
        data = mujoco.MjData(model)

        # Site G is the gripper site, which is NOT exposed to the other API
        # and only used for IK calculation

        # Convert X_WE_target (world to end-effector) to X_WG_target (world to gripper site)
        # using the known transform X_EG
        from safepbds.utils.franka_config_loader import load_default_config

        config = load_default_config()
        X_EG = config.get_X_EG()

        # X_WG = X_WE @ X_EG
        X_WG_target = X_WE_target @ X_EG

        # Extract target position and rotation for gripper site
        p_WG_target = X_WG_target[:3, 3]
        R_WG_target = X_WG_target[:3, :3]

        # Initialize with current joint positions
        if len(q_current) == 7:
            data.qpos[:7] = q_current
            if model.nq > 7:
                data.qpos[7:] = [0.04] * (model.nq - 7)  # Gripper joints

        # Get grip_site ID (the gripper site used for IK)
        grip_site_id = model.site("grip_site").id

        # Convert target rotation to quaternion
        q_WG_target = np.zeros(4)
        mujoco.mju_mat2Quat(q_WG_target, R_WG_target.reshape(9, 1))

        # Create viewer if visualization is requested
        viewer = None
        if visualize:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(model, data)
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -20
            viewer.cam.distance = 2.0
            viewer.cam.lookat[:] = [0.5, 0.0, 0.5]

            # Add target frame visualization
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
            # print(f"Visualizing IK solve for target pose:", flush=True)
            # print(f"  Target position (gripper site): {p_WG_target}", flush=True)
            # print(f"  Target position (end-effector): {X_WE_target[:3, 3]}", flush=True)

        # IK parameters
        max_steps = 100
        rot_weight = 10.0  # Increased from 1.0 to prioritize orientation accuracy
        regularization_threshold = 0.1
        regularization_strength = 3e-2
        max_update_norm = 2.0
        progress_thresh = 20.0

        # Jacobian and error arrays
        jac = np.empty((6, model.nv), dtype=data.qpos.dtype)
        err = np.empty(6, dtype=data.qpos.dtype)
        jac_pos, jac_rot = jac[:3], jac[3:]
        err_pos, err_rot = err[:3], err[3:]

        site_xquat = np.empty(4, dtype=data.qpos.dtype)
        neg_site_xquat = np.empty(4, dtype=data.qpos.dtype)
        error_rot_quat = np.empty(4, dtype=data.qpos.dtype)

        mujoco.mj_fwdPosition(model, data)

        for steps in range(max_steps):
            site_xpos = data.site(grip_site_id).xpos
            site_xmat = data.site(grip_site_id).xmat

            # Compute errors
            err_pos[:] = p_WG_target - site_xpos
            err_norm = np.linalg.norm(err_pos)

            mujoco.mju_mat2Quat(site_xquat, site_xmat)
            mujoco.mju_negQuat(neg_site_xquat, site_xquat)
            mujoco.mju_mulQuat(error_rot_quat, q_WG_target, neg_site_xquat)
            mujoco.mju_quat2Vel(err_rot, error_rot_quat, 1)
            err_norm += np.linalg.norm(err_rot) * rot_weight

            if err_norm < 1e-10:
                break

            # Compute Jacobian
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, grip_site_id)

            # Solve for joint update
            reg_strength = (
                regularization_strength if err_norm > regularization_threshold else 0.0
            )
            hess_approx = jac.T.dot(jac)
            joint_delta = jac.T.dot(err)

            if reg_strength > 0:
                hess_approx += np.eye(hess_approx.shape[0]) * reg_strength
                update_joints = np.linalg.solve(hess_approx, joint_delta)
            else:
                update_joints = np.linalg.lstsq(hess_approx, joint_delta, rcond=-1)[0]

            update_norm = np.linalg.norm(update_joints)
            progress_criterion = err_norm / update_norm
            if progress_criterion > progress_thresh:
                break
            if update_norm > max_update_norm:
                update_joints *= max_update_norm / update_norm

            mujoco.mj_integratePos(model, data.qpos, update_joints, 1)
            mujoco.mj_fwdPosition(model, data)

            # Update viewer if visualization is enabled
            if viewer is not None:
                viewer.sync()
                time.sleep(0.01)

        # Debug: Check final IK solution
        # First get the achieved gripper site pose
        p_WG_achieved = data.site(grip_site_id).xpos
        R_WG_achieved = data.site(grip_site_id).xmat.reshape(3, 3)

        # Convert achieved gripper site pose to end-effector frame for comparison
        X_WG_achieved = np.eye(4)
        X_WG_achieved[:3, 3] = p_WG_achieved
        X_WG_achieved[:3, :3] = R_WG_achieved

        # X_WE = X_WG @ inv(X_EG)
        X_WE_achieved = X_WG_achieved @ np.linalg.inv(X_EG)

        # Compute errors in end-effector frame (E)
        np.linalg.norm(X_WE_achieved[:3, 3] - X_WE_target[:3, 3])

        R_WE_achieved = R.from_matrix(X_WE_achieved[:3, :3])
        R_WE_target = R.from_matrix(X_WE_target[:3, :3])
        (R_WE_achieved.inv() * R_WE_target).magnitude()

        # Print IK quality if solution is poor (disabled - too verbose)
        # if p_error_final > 0.005 or np.degrees(R_error_final) > 2.0:
        #     print(
        #         f"\n[IK Solver] Warning: IK solution has significant error", flush=True
        #     )
        #     print(f"  Position error: {p_error_final*1000:.4f}mm", flush=True)
        #     print(
        #         f"  Rotation error: {np.degrees(R_error_final):.4f} degrees", flush=True
        #     )
        #     print(f"  IK iterations: {steps+1}/{max_steps}", flush=True)
        #     if steps + 1 >= max_steps:
        #         print(
        #             f"  IK reached maximum iterations - solution may not be accurate",
        #             flush=True,
        #         )

        # Keep viewer open for inspection if visualization is enabled
        if viewer is not None:
            # print("\nIK complete. Viewer will stay open for 3 seconds...", flush=True)
            pass
            for _ in range(30):
                viewer.sync()
                time.sleep(0.1)
            viewer.close()

        # Check joint limits before returning IK solution
        q_solution = data.qpos[:7].copy()
        if not check_joint_limits(q_solution):
            raise RuntimeError(
                "IK solution violates joint limits. This wrist pose is infeasible and should be rejected."
            )

        return q_solution

    def get_current_X_WE(self) -> np.ndarray:
        """
        Get current end-effector pose.

        Returns:
            4x4 transformation matrix from world to end-effector frame
        """
        if not DEOXYS_AVAILABLE or self.robot_interface is None:
            logger.warning("Robot not available, returning mock pose")
            # Build 4x4 matrix from position and quaternion
            X_WE = np.eye(4)
            X_WE[:3, 3] = self.p_WE_home.copy()
            X_WE[:3, :3] = R.from_quat(self.q_WE_home[[1, 2, 3, 0]]).as_matrix()
            return X_WE

        try:
            X_WE_current = self.robot_interface.last_eef_pose
            if X_WE_current is None:
                return None

            # last_eef_pose is already a 4x4 transformation matrix
            return X_WE_current.copy()
        except Exception as e:
            logger.error(f"Failed to get current pose: {e}")
            return None

    def reset(self) -> bool:
        """
        Reset robot to home joint positions.

        Returns:
            Success flag
        """
        logger.info("Resetting robot to home position...")
        if not DEOXYS_AVAILABLE or self.robot_interface is None:
            logger.warning("Robot not available, simulating reset...")
            time.sleep(2.0)
            return True

        try:
            controller_cfg = get_default_controller_config(
                controller_type="JOINT_POSITION"
            )
            # Custom reset without gripper since dexterous hand is mounted
            # We need to manually control without gripper action
            import time as time_module

            start_time = time_module.time()
            success = False
            timeout = (
                15.0  # Increased timeout to 15 seconds for arm to travel back to home
            )

            logger.info(f"Reset target: {self.reset_joint_positions}")

            while time_module.time() - start_time < timeout:
                # In mock mode, received_states may not be set, so skip that check
                if self.mock_mode or (
                    self.robot_interface.received_states
                    and self.robot_interface.check_nonzero_configuration()
                ):
                    # Send joint position commands without gripper
                    # Deoxys expects 8 elements (7 joints + 1 gripper), append 0 for gripper
                    action = np.concatenate([self.reset_joint_positions, [0.0]])
                    self.robot_interface.control(
                        controller_type="JOINT_POSITION",
                        action=action,
                        controller_cfg=controller_cfg,
                    )
                    # Check tracking error - wait until joint positions converge
                    q_current = self.robot_interface.last_q
                    if q_current is not None:
                        joint_error = np.linalg.norm(
                            np.array(q_current) - np.array(self.reset_joint_positions)
                        )
                        logger.info(
                            f"[Reset] t={time_module.time() - start_time:.1f}s, error={joint_error:.4f} rad"
                        )
                        if joint_error < 0.01:  # Within 0.01 radians
                            success = True
                            logger.info(
                                f"Reached home position in {time_module.time() - start_time:.2f}s (error: {joint_error:.4f} rad)"
                            )
                            break
                    else:
                        logger.warning(
                            f"[Reset] q_current is None at t={time_module.time() - start_time:.1f}s"
                        )
                else:
                    logger.warning(
                        f"[Reset] Waiting for robot states... mock={self.mock_mode}, received={self.robot_interface.received_states if hasattr(self.robot_interface, 'received_states') else 'N/A'}"
                    )
                time_module.sleep(1.0 / self.control_freq)  # Sleep at control frequency

            if success:
                # Continue sending the final target for a settling period
                # to ensure the robot has fully decelerated before the
                # JOINT_POSITION callback returns MotionFinished. This
                # prevents "Motion finished but robot still moving" errors.
                settling_commands = int(0.5 * self.control_freq)  # 0.5 seconds
                logger.info(f"Sending {settling_commands} settling commands...")
                for _ in range(settling_commands):
                    action = np.concatenate([self.reset_joint_positions, [0.0]])
                    self.robot_interface.control(
                        controller_type="JOINT_POSITION",
                        action=action,
                        controller_cfg=controller_cfg,
                    )
                logger.info("Successfully reached home position (with settling)")
            else:
                logger.warning(
                    f"Failed to reach home position within {timeout}s timeout"
                )

            return success
        except Exception as e:
            logger.error(f"Failed to reset robot: {e}")
            import traceback

            traceback.print_exc()
            return False

    def send_joint_positions(
        self,
        q_desired: np.ndarray,
        use_impedance: bool = False,
        kp: np.ndarray = None,
        kd: np.ndarray = None,
        blocking: bool = False,
    ) -> bool:
        """
        Send desired joint positions to the robot for real-time tracking.

        This method is designed for high-frequency command updates during
        PBDS control where the simulation computes desired joint positions
        that need to be mirrored to hardware.

        Args:
            q_desired: 7-element array of desired joint positions (radians)
            use_impedance: If True, use JOINT_IMPEDANCE controller (allows compliance)
                          If False, use JOINT_POSITION controller (stiffer tracking)
            kp: Joint position gains (7-element array). If None, uses defaults.
            kd: Joint velocity gains (7-element array). If None, uses defaults.
            blocking: If True, sends command immediately regardless of rate limit.
                     If False (default), applies rate limiting - skips send if
                     called too frequently (returns True without sending).

        Returns:
            Success flag (True even if skipped due to rate limiting)
        """
        if not DEOXYS_AVAILABLE or self.robot_interface is None:
            return False

        # Validate input
        q_desired = np.asarray(q_desired).flatten()
        if len(q_desired) != 7:
            logger.error(f"Expected 7 joint positions, got {len(q_desired)}")
            return False

        # If keepalive thread is running, just update target — thread handles sending
        if self._keepalive_running:
            self.update_keepalive_target(q_desired)
            return True

        # Rate limiting for non-blocking mode
        if not blocking:
            current_time = time.time()
            if current_time - self._last_send_time < self._min_send_interval:
                # Too soon, skip this send (non-blocking behavior)
                return True
            self._last_send_time = current_time

        # Actually send the command
        return self._send_joint_positions_impl(q_desired, use_impedance, kp, kd)

    def _send_joint_positions_impl(
        self,
        q_desired: np.ndarray,
        use_impedance: bool = False,
        kp: np.ndarray = None,
        kd: np.ndarray = None,
    ) -> bool:
        """
        Internal blocking implementation of send_joint_positions.

        Args:
            q_desired: 7-element array of desired joint positions (radians)
            use_impedance: If True, use JOINT_IMPEDANCE controller
            kp: Joint position gains (7-element array). If None, uses defaults.
            kd: Joint velocity gains (7-element array). If None, uses defaults.

        Returns:
            Success flag
        """
        try:
            # Start timing
            start_time = time.time()

            if use_impedance:
                # Use JOINT_IMPEDANCE for compliant control
                # Cache controller config to avoid repeated YAML loading
                if not hasattr(self, "_impedance_controller_cfg"):
                    self._impedance_controller_cfg = get_default_controller_config(
                        "JOINT_IMPEDANCE"
                    )
                    # Set up for real-time control
                    self._impedance_controller_cfg.traj_interpolator_cfg[
                        "traj_interpolator_type"
                    ] = "MIN_JERK_JOINT_POSITION"
                    # time_fraction controls what fraction of the inter-command
                    # interval the min-jerk trajectory uses. At 1.0, the
                    # trajectory fills the full interval for continuous motion.
                    # Lower values (e.g. 0.4) cause stop-and-go because the
                    # arm reaches the target in 40% of the interval and holds.
                    self._impedance_controller_cfg.traj_interpolator_cfg[
                        "time_fraction"
                    ] = 1.0

                controller_cfg = self._impedance_controller_cfg

                # Override gains if provided (on the cached config copy)
                if kp is not None:
                    controller_cfg = controller_cfg.copy()
                    controller_cfg.joint_kp = kp.tolist()
                if kd is not None:
                    if controller_cfg is self._impedance_controller_cfg:
                        controller_cfg = controller_cfg.copy()
                    controller_cfg.joint_kd = kd.tolist()

                # Action format: 7 joint positions + 1 gripper action
                action = q_desired.tolist() + [-1.0]  # -1.0 means no gripper action

                self.robot_interface.control(
                    controller_type="JOINT_IMPEDANCE",
                    action=action,
                    controller_cfg=controller_cfg,
                )
            else:
                # Use JOINT_POSITION for position tracking
                # Note that JOINT_POSITION doesn't actulaly use the interpolator config:
                # https://github.com/UT-Austin-RPL/deoxys_control/blob/97396fd91324e9e961f061544e80a208889526ff/deoxys/deoxys/franka_interface/franka_interface.py#L400-L402

                # Cache controller config to avoid repeated YAML loading
                if not hasattr(self, "_position_controller_cfg"):
                    self._position_controller_cfg = get_default_controller_config(
                        "JOINT_POSITION"
                    )
                    # Set up for real-time control
                    self._position_controller_cfg.traj_interpolator_cfg[
                        "time_fraction"
                    ] = 0.4

                controller_cfg = self._position_controller_cfg

                # Action format: 7 joint positions + 1 gripper action
                action = q_desired.tolist() + [-1.0]  # -1.0 means no gripper action

                self.robot_interface.control(
                    controller_type="JOINT_POSITION",
                    action=action,
                    controller_cfg=controller_cfg,
                )

            # Timing measurement
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000

            # Track timing stats
            if not hasattr(self, "_send_times"):
                self._send_times = []
                self._send_count = 0

            self._send_times.append(duration_ms)
            if len(self._send_times) > 200:
                self._send_times = self._send_times[-100:]
            self._send_count += 1

            # Print stats every 100 commands
            if self._send_count % 100 == 0:
                avg_time = np.mean(self._send_times)
                max_time = np.max(self._send_times)
                min_time = np.min(self._send_times)
                print(
                    f"[send_joint_positions] Last 100 commands: "
                    f"avg={avg_time:.1f}ms, min={min_time:.1f}ms, max={max_time:.1f}ms"
                )

            return True

        except Exception as e:
            logger.error(f"Failed to send joint positions: {e}")
            return False

    def start_keepalive(self, use_impedance=True):
        """Start background thread that continuously resends the last commanded
        position at control_freq Hz, preventing the NUC watchdog from firing.

        Args:
            use_impedance: If True, use JOINT_IMPEDANCE; if False, use JOINT_POSITION.
        """
        if self._keepalive_running:
            return

        self._keepalive_use_impedance = use_impedance
        self._keepalive_has_explicit_target = False

        # Don't seed with a cached position — the keepalive loop will read
        # robot_interface.last_q on each iteration until an explicit target
        # is provided via send_joint_positions(). This prevents stale
        # position jumps after error recovery or controller type switches.
        self._keepalive_q = None

        self._keepalive_running = True
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True, name="FrankaKeepalive"
        )
        self._keepalive_thread.start()
        logger.info(
            f"Keepalive thread started at {self.control_freq} Hz "
            f"(use_impedance={use_impedance})"
        )

    def stop_keepalive(self):
        """Stop the keepalive thread."""
        if not self._keepalive_running:
            return
        self._keepalive_running = False
        if self._keepalive_thread is not None:
            self._keepalive_thread.join(timeout=2.0)
            self._keepalive_thread = None

        logger.info("Keepalive thread stopped")

    def update_keepalive_target(self, q_desired):
        """Update the position the keepalive thread resends.

        Args:
            q_desired: 7-element array of desired joint positions.
        """
        with self._keepalive_lock:
            self._keepalive_q = np.asarray(q_desired).flatten().copy()
            self._keepalive_has_explicit_target = True

    def _keepalive_loop(self):
        """Background loop that resends the last commanded position at a fixed rate.

        When no explicit target has been set (before any send_joint_positions call),
        reads robot_interface.last_q to hold the actual current position. This
        prevents stale-position jumps after error recovery or controller switches.

        Includes linear ramping: when the target changes by more than
        max_step_size per joint, the sent position ramps toward the target
        over multiple iterations to avoid velocity violations on the NUC.
        """
        interval = 1.0 / self.control_freq
        # Max joint velocity for ramping (Franka limits are ~2.1-2.6 rad/s
        # depending on joint). Use 2.0 rad/s to allow full-speed streaming
        # while still protecting against huge jumps on startup.
        max_velocity = 2.0  # rad/s
        max_step_size = max_velocity * interval  # rad per keepalive step

        last_sent_q = None  # Track what was actually sent to the NUC

        # Lightweight gap detector: only logs iterations where the total
        # period (including GIL wait after sleep) exceeds 2x the interval
        _prev_loop_start = None

        while self._keepalive_running:
            loop_start = time.time()
            if _prev_loop_start is not None:
                _period_ms = (loop_start - _prev_loop_start) * 1000
                if _period_ms > interval * 2000:  # > 2x expected period
                    print(
                        f"[keepalive] gap detected: {_period_ms:.0f}ms "
                        f"(expected {interval * 1000:.0f}ms)"
                    )
            _prev_loop_start = loop_start

            try:
                with self._keepalive_lock:
                    has_explicit = self._keepalive_has_explicit_target
                    target_q = (
                        self._keepalive_q.copy()
                        if self._keepalive_q is not None
                        else None
                    )

                # If no explicit target yet, read live robot position
                if not has_explicit:
                    try:
                        if (
                            self.robot_interface is not None
                            and self.robot_interface.received_states
                            and self.robot_interface.state_buffer_size > 0
                        ):
                            target_q = np.array(self.robot_interface.last_q)
                    except Exception:
                        pass

                # Apply ramping: clamp per-joint step size
                if target_q is not None:
                    if last_sent_q is None:
                        # Seed the ramp origin without sending a command so the
                        # first actual send goes through the ramping path. This
                        # avoids an abrupt jump when the keepalive starts after
                        # the arm has been idle (e.g. during the opening phase).
                        last_sent_q = target_q.copy()
                        continue
                    else:
                        delta = target_q - last_sent_q
                        clamped_delta = np.clip(delta, -max_step_size, max_step_size)
                        q_to_send = last_sent_q + clamped_delta
                else:
                    q_to_send = None

                if q_to_send is not None:
                    self._send_joint_positions_impl(
                        q_to_send, use_impedance=self._keepalive_use_impedance
                    )
                    last_sent_q = q_to_send.copy()

            except Exception as e:
                logger.error(f"Keepalive thread error: {e}")

            # Sleep only for the remaining interval (accounts for time
            # spent in _send_joint_positions_impl, which includes its own
            # rate-limiting sleep inside robot_interface.control())
            elapsed = time.time() - loop_start
            sleep_time = max(0.0, interval - elapsed)
            time.sleep(sleep_time)

    def close_interface(self):
        """Close the robot interface."""
        self.stop_keepalive()
        if self.robot_interface is not None:
            self.robot_interface.close()
            logger.info("Robot interface closed")


# Global controller instance
_controller = None


def get_controller(
    interface_cfg: str = "charmander.yml",
    controller_type: str = "OSC_POSE",
    use_visualizer: bool = False,
    mock_mode: bool = False,
) -> FrankaController:
    """
    Get or create the global Franka controller instance.

    Args:
        interface_cfg: Path to interface config file (relative to deoxys config_root)
        controller_type: Type of controller to use
        use_visualizer: Whether to use PyBullet visualizer
        mock_mode: If True, runs in simulation mode without real hardware

    Returns:
        FrankaController instance
    """
    global _controller
    if _controller is None:
        _controller = FrankaController(
            interface_cfg=interface_cfg,
            controller_type=controller_type,
            use_visualizer=use_visualizer,
            mock_mode=mock_mode,
        )
    return _controller
