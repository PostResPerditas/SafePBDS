"""
Grid Playback Script

This script plays back grid planning results in MuJoCo simulation.
It supports simulation-only mode, node-only visualization, and hardware mode for the Allegro hand.

Node-Only Visualization Mode:
- Use --vis-nodes-only flag to visualize only the states at each node
- Each node state is held for 2 seconds for observation
- No path simulation or finger movement transitions are performed
- Useful for quickly inspecting the discrete states in the planning path
- Cannot be combined with hardware mode

Recorded State Playback Mode:
- Use --playback-recorded-states flag to playback exact states from planning
- Directly sets qpos/qvel from stored debug trajectories without running PBDS
- Requires grid to be generated with debug trajectories (default in new grids)
- Useful for debugging differences between planning and playback
- Use --timestep-delay to control playback speed (default: 0.02s for 50Hz)
- Supports hardware mode: sends joint angles and computes grasp impedance control
- Cannot be combined with node-only mode

CBF Evaluation Mode:
- Use --evaluate-cbf flag to analyze CBF (Control Barrier Function) satisfaction
- Extracts h0 values from stored debug trajectories at every timestep
- Plots h0 values grouped by CBF type (joint limit, force closure, etc.)
- h0 > 0 means the safety constraint is satisfied; h0 < 0 is a violation
- Does NOT require simulation - works purely from stored planning data
- Requires grid to be generated with debug trajectories (default in new grids)
- Use --plot-dir and --plot-dpi to control output location and resolution

Hardware Mode:
- Use --hardware flag to enable commanding the physical Allegro hand
- Joint positions from simulation are sent to hardware in real-time
- Requires Allegro ZMQ server to be running
- Use --zmq-address to specify server address (default: tcp://localhost:5556)
- Automatically generates joint tracking error plots when hardware mode is enabled
- Use --plot-dpi to specify plot resolution (default: 300 DPI)
- Use --plot-dir to specify output directory for plots

Usage:
    # Simulation only (best path by rotation)
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can

    # Visualize deepest node instead of best path
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --vis-deepest

    # Visualize only node states (no simulation)
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --vis-nodes-only

    # Playback exact recorded states from planning (no PBDS re-simulation)
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --playback-recorded-states

    # Playback recorded states with custom timestep delay
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --playback-recorded-states --timestep-delay 0.01

    # Playback recorded states with hardware control
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --playback-recorded-states --hardware

    # Evaluate CBF satisfaction from stored debug trajectories (no simulation needed)
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --evaluate-cbf

    # Evaluate CBF with custom plot output
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --evaluate-cbf --plot-dir cbf_plots --plot-dpi 600

    # Combine node-only mode with deepest path selection
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --vis-nodes-only --vis-deepest

    # With hardware (default plots)
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --hardware

    # With hardware and custom plot settings
    python playback_grid.py --grid_path /path/to/grid.pkl --object 002_master_chef_can --hardware --plot-dpi 600 --plot-dir my_tracking_plots
"""

import safepbds.planning.object_surface_gaiting_grid_planner as object_surface_gaiting_grid_planner
import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
from safepbds.systems.mujoco_manip import FINGERS
from safepbds.utils.math_utils import quat_geodesic_distance
from safepbds.utils.logging_utils import (
    JointTrackingDataCollector,
    create_joint_tracking_plots,
)
from scipy.spatial.transform import Rotation as R
import numpy as np
import dill
import json
import os
import time
import matplotlib.pyplot as plt
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class FingertipTrackingData:
    """Store fingertip tracking data for analysis"""

    timestep: int
    time: float
    # Desired positions from simulation (4 fingers x 3 coords)
    desired_fingertip_positions: np.ndarray  # Shape: (4, 3)
    # Actual positions from hardware (4 fingers x 3 coords)
    actual_fingertip_positions: np.ndarray  # Shape: (4, 3)
    # Commanded offsets sent to hardware (4 fingers x 3 coords)
    commanded_offsets: np.ndarray  # Shape: (4, 3)
    # Contact state for each finger
    fingers_in_contact: np.ndarray  # Shape: (4,)
    # Joint positions
    desired_joint_positions: np.ndarray  # Shape: (16,)
    measured_joint_positions: np.ndarray  # Shape: (16,)
    # Object pose (optional)
    object_position: Optional[np.ndarray] = None  # Shape: (3,)
    object_quaternion: Optional[np.ndarray] = None  # Shape: (4,)
    # Control mode for each finger (0: JOINT_PD, 1: FINGERTIP_IMPEDANCE)
    motion_types: Optional[np.ndarray] = None  # Shape: (4,)


class FingertipTracker:
    """Track and analyze fingertip position errors during hardware execution"""

    def __init__(self):
        self.tracking_data: List[FingertipTrackingData] = []
        self.start_time = None
        # Finger names for display
        self.finger_names = ["Index", "Middle", "Ring", "Thumb"]

    def start_tracking(self):
        """Start tracking session"""
        self.start_time = time.time()
        self.tracking_data = []
        print("Started fingertip position tracking")

    def record_sample(
        self,
        timestep: int,
        desired_positions: np.ndarray,
        actual_positions: np.ndarray,
        commanded_offsets: np.ndarray,
        fingers_in_contact: np.ndarray,
        desired_joints: np.ndarray,
        measured_joints: np.ndarray,
        object_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        motion_types: Optional[np.ndarray] = None,
    ):
        """Record a tracking sample"""
        if self.start_time is None:
            self.start_time = time.time()

        current_time = time.time() - self.start_time

        sample = FingertipTrackingData(
            timestep=timestep,
            time=current_time,
            desired_fingertip_positions=desired_positions.copy(),
            actual_fingertip_positions=actual_positions.copy(),
            commanded_offsets=(
                commanded_offsets.copy()
                if commanded_offsets is not None
                else np.zeros((4, 3))
            ),
            fingers_in_contact=fingers_in_contact.copy(),
            desired_joint_positions=desired_joints.copy(),
            measured_joint_positions=measured_joints.copy(),
            object_position=object_pose[0].copy() if object_pose else None,
            object_quaternion=object_pose[1].copy() if object_pose else None,
            motion_types=motion_types.copy() if motion_types is not None else None,
        )

        self.tracking_data.append(sample)

        # Print real-time tracking info every 10 samples
        # if len(self.tracking_data) % 10 == 0:
        #     self._print_tracking_status()

    def _print_tracking_status(self):
        """Print current tracking status"""
        if not self.tracking_data:
            return

        latest = self.tracking_data[-1]
        errors = latest.actual_fingertip_positions - latest.desired_fingertip_positions
        error_magnitudes = np.linalg.norm(errors, axis=1)

        # Check if errors are reasonable (< 0.1m = 100mm), otherwise there might be a frame mismatch
        if np.max(error_magnitudes) > 0.1:
            print(
                "\nWARNING: Large tracking errors detected (>100mm) - possible frame mismatch or unit issue"
            )
            print(
                f"  Desired positions (first finger): {latest.desired_fingertip_positions[0]}"
            )
            print(
                f"  Actual positions (first finger): {latest.actual_fingertip_positions[0]}"
            )

        print(f"\nTimestep {latest.timestep} (t={latest.time:.2f}s):")
        for i, (err_mag, name) in enumerate(zip(error_magnitudes, self.finger_names)):
            print(f"  {name}: {err_mag * 1000:.1f} mm")
        max_idx = np.argmax(error_magnitudes)
        print(
            f"  Max error: {np.max(error_magnitudes) * 1000:.1f} mm ({self.finger_names[max_idx]})"
        )
        contact_fingers = [
            self.finger_names[i] for i in np.where(latest.fingers_in_contact > 0.5)[0]
        ]
        print(f"  In contact: {contact_fingers}")

    def analyze_tracking(self) -> dict:
        """Analyze tracking data and return statistics"""
        if not self.tracking_data:
            return {}

        # Convert to arrays for easier analysis
        n_samples = len(self.tracking_data)
        times = np.array([d.time for d in self.tracking_data])

        # Fingertip position errors (n_samples x 4 x 3)
        desired_positions = np.array(
            [d.desired_fingertip_positions for d in self.tracking_data]
        )
        actual_positions = np.array(
            [d.actual_fingertip_positions for d in self.tracking_data]
        )
        position_errors = actual_positions - desired_positions

        # Error magnitudes per finger (n_samples x 4)
        error_magnitudes = np.linalg.norm(position_errors, axis=2)

        # Joint errors
        desired_joints = np.array(
            [d.desired_joint_positions for d in self.tracking_data]
        )
        measured_joints = np.array(
            [d.measured_joint_positions for d in self.tracking_data]
        )
        joint_errors = measured_joints - desired_joints

        # Contact states
        contact_states = np.array([d.fingers_in_contact for d in self.tracking_data])

        # Compute statistics
        stats = {
            "n_samples": n_samples,
            "duration": times[-1] if len(times) > 0 else 0,
            "fingertip_errors": {
                "mean_per_finger": np.mean(error_magnitudes, axis=0),
                "std_per_finger": np.std(error_magnitudes, axis=0),
                "max_per_finger": np.max(error_magnitudes, axis=0),
                "rms_per_finger": np.sqrt(np.mean(error_magnitudes**2, axis=0)),
                "overall_mean": np.mean(error_magnitudes),
                "overall_max": np.max(error_magnitudes),
                "overall_rms": np.sqrt(np.mean(error_magnitudes**2)),
            },
            "joint_errors": {
                "mean_per_joint": np.mean(np.abs(joint_errors), axis=0),
                "max_per_joint": np.max(np.abs(joint_errors), axis=0),
                "overall_mean": np.mean(np.abs(joint_errors)),
                "overall_max": np.max(np.abs(joint_errors)),
            },
            "contact_analysis": {
                "contact_frequency": np.mean(contact_states, axis=0),
                "mean_error_in_contact": {},
                "mean_error_no_contact": {},
            },
        }

        # Analyze errors by contact state
        for finger in range(4):
            in_contact_mask = contact_states[:, finger] > 0.5
            if np.any(in_contact_mask):
                stats["contact_analysis"]["mean_error_in_contact"][finger] = np.mean(
                    error_magnitudes[in_contact_mask, finger]
                )
            if np.any(~in_contact_mask):
                stats["contact_analysis"]["mean_error_no_contact"][finger] = np.mean(
                    error_magnitudes[~in_contact_mask, finger]
                )

        return stats

    def create_plots(self, save_dir: str = None, dpi: int = 300):
        """Create analysis plots"""
        if not self.tracking_data:
            print("No tracking data to plot")
            return

        # Prepare data
        times = np.array([d.time for d in self.tracking_data])
        desired_positions = np.array(
            [d.desired_fingertip_positions for d in self.tracking_data]
        )
        actual_positions = np.array(
            [d.actual_fingertip_positions for d in self.tracking_data]
        )
        position_errors = actual_positions - desired_positions
        error_magnitudes = np.linalg.norm(position_errors, axis=2)
        contact_states = np.array([d.fingers_in_contact for d in self.tracking_data])

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))

        # Plot 1: Error by X, Y, Z components for each finger (with signs)
        ax1 = plt.subplot(3, 2, 1)
        axis_labels = ["X", "Y", "Z"]
        line_styles = ["-", "--", ":"]
        colors = ["r", "g", "b", "orange"]

        # Plot each finger's X, Y, Z errors separately with signs
        for finger in range(4):
            for axis in range(3):
                ax1.plot(
                    times,
                    position_errors[:, finger, axis] * 1000,
                    label=f"{self.finger_names[finger]}-{axis_labels[axis]}",
                    color=colors[finger],
                    linestyle=line_styles[axis],
                    linewidth=1.5,
                    alpha=0.8,
                )

        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Position Error (mm)")
        ax1.set_title("Fingertip Position Errors by Component (with sign)")
        ax1.legend(ncol=3, fontsize=8, loc="upper right")
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color="k", linestyle="-", linewidth=0.5)

        # Plot 2: Mean signed errors by axis across all fingers
        ax2 = plt.subplot(3, 2, 2)
        axis_labels = ["X", "Y", "Z"]
        colors = ["r", "g", "b"]

        for axis in range(3):
            # Mean signed error (preserves bias)
            axis_errors_signed = np.mean(position_errors[:, :, axis], axis=1)
            ax2.plot(
                times,
                axis_errors_signed * 1000,
                label=f"{axis_labels[axis]}-axis (signed mean)",
                color=colors[axis],
                linewidth=2,
            )

        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Mean Signed Error (mm)")
        ax2.set_title("Mean Position Errors by Axis (with bias)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color="k", linestyle="-", linewidth=0.5)

        # Plot 3: Per-finger X,Y,Z errors (separate subplots)
        ax3 = plt.subplot(3, 2, 3)
        # Focus on one finger at a time with all three components
        selected_finger = 3  # THUMB typically has largest errors

        for axis in range(3):
            ax3.plot(
                times,
                position_errors[:, selected_finger, axis] * 1000,
                label=f"{axis_labels[axis]}-axis",
                color=colors[axis],
                linewidth=2,
            )

        # Add contact state as background shading
        contact_mask = contact_states[:, selected_finger] > 0.5
        if np.any(contact_mask):
            ax3.fill_between(
                times,
                -50,
                50,
                where=contact_mask,
                alpha=0.2,
                color="gray",
                label="In Contact",
            )

        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Position Error (mm)")
        ax3.set_title(
            f"{self.finger_names[selected_finger]} Finger - Signed XYZ Errors"
        )
        ax3.legend(loc="upper right", fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.axhline(y=0, color="k", linestyle="-", linewidth=0.5)

        # Plot 4: Signed error histogram for each axis
        ax4 = plt.subplot(3, 2, 4)

        # Plot histogram for each axis
        for axis in range(3):
            axis_errors_all = position_errors[:, :, axis].flatten() * 1000
            ax4.hist(
                axis_errors_all,
                bins=30,
                alpha=0.5,
                label=f"{axis_labels[axis]}-axis",
                color=colors[axis],
                edgecolor="black",
                linewidth=0.5,
            )

            # Add mean line for each axis
            mean_val = np.mean(axis_errors_all)
            ax4.axvline(
                mean_val, color=colors[axis], linestyle="--", linewidth=2, alpha=0.8
            )

        ax4.set_xlabel("Signed Position Error (mm)")
        ax4.set_ylabel("Frequency")
        ax4.set_title("Signed Error Distribution by Axis")
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.axvline(x=0, color="k", linestyle="-", linewidth=0.5)

        # Plot 5: Per-finger statistics
        ax5 = plt.subplot(3, 2, 5)
        stats = self.analyze_tracking()
        fingers = np.arange(4)
        width = 0.35

        mean_errors = stats["fingertip_errors"]["mean_per_finger"] * 1000
        max_errors = stats["fingertip_errors"]["max_per_finger"] * 1000

        ax5.bar(
            fingers - width / 2,
            mean_errors,
            width,
            label="Mean",
            color="blue",
            alpha=0.7,
        )
        ax5.bar(
            fingers + width / 2, max_errors, width, label="Max", color="red", alpha=0.7
        )
        ax5.set_xlabel("Finger")
        ax5.set_ylabel("Position Error (mm)")
        ax5.set_title("Per-Finger Error Statistics")
        ax5.set_xticks(fingers)
        ax5.set_xticklabels(self.finger_names)
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # Plot 6: Tracking summary text
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis("off")
        summary_text = "Tracking Summary\n" + "=" * 30 + "\n"
        summary_text += f"Duration: {stats['duration']:.2f} s\n"
        summary_text += f"Samples: {stats['n_samples']}\n\n"
        summary_text += "Overall Fingertip Errors:\n"
        summary_text += (
            f"  Mean: {stats['fingertip_errors']['overall_mean'] * 1000:.2f} mm\n"
        )
        summary_text += (
            f"  Max:  {stats['fingertip_errors']['overall_max'] * 1000:.2f} mm\n"
        )
        summary_text += (
            f"  RMS:  {stats['fingertip_errors']['overall_rms'] * 1000:.2f} mm\n\n"
        )
        summary_text += "Joint Errors:\n"
        summary_text += f"  Mean: {stats['joint_errors']['overall_mean']:.3f} rad\n"
        summary_text += f"  Max:  {stats['joint_errors']['overall_max']:.3f} rad\n"

        ax6.text(
            0.1,
            0.9,
            summary_text,
            transform=ax6.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
        )

        plt.suptitle(
            "Fingertip Position Tracking Analysis", fontsize=14, fontweight="bold"
        )
        plt.tight_layout()

        # Save or show
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(save_dir, f"fingertip_tracking_{timestamp}.png")
            plt.savefig(filename, dpi=dpi, bbox_inches="tight")
            print(f"Saved tracking plot to {filename}")

            # Also save the raw data
            data_file = os.path.join(save_dir, f"fingertip_tracking_{timestamp}.npz")
            np.savez(
                data_file,
                times=times,
                desired_positions=desired_positions,
                actual_positions=actual_positions,
                position_errors=position_errors,
                error_magnitudes=error_magnitudes,
                contact_states=contact_states,
                stats=stats,
            )
            print(f"Saved tracking data to {data_file}")
        else:
            plt.show()

        return fig


def parse_hand_from_grid_path(grid_path):
    """
    Parse hand side (left/right) from grid file path.
    Looks for 'left' or 'right' in the filename.

    Args:
        grid_path: Path to grid file

    Returns:
        str: 'left' or 'right' if found in path, 'right' as default
    """
    if grid_path is None:
        return "right"

    # Extract filename from path and convert to lowercase
    filename = os.path.basename(grid_path).lower()

    # Check for hand side indicators
    if "left" in filename:
        return "left"
    elif "right" in filename:
        return "right"

    # Default to right hand if not specified
    return "right"


def load_grid_results(grid_path):
    """
    Load grid search results from a pickle file.

    Args:
        grid_path: Path to the saved grid search results

    Returns:
        dict: Loaded grid search data with best_path, num_nodes, etc.
    """
    with open(grid_path, "rb") as f:
        return dill.load(f)


def find_deepest_path_with_most_rotation(grid_data):
    """
    Find the path to the deepest node with the most rotation in the desired direction.

    Args:
        grid_data: Loaded grid search data containing all_nodes

    Returns:
        list: Path from root to the deepest node with most rotation
    """
    if "all_nodes" not in grid_data:
        print("Warning: 'all_nodes' not found in grid data, using best_path instead")
        return grid_data["best_path"]

    all_nodes = grid_data["all_nodes"]
    if not all_nodes:
        print("Warning: No nodes found, using best_path")
        return grid_data["best_path"]

    # Find the maximum depth
    max_depth = 0
    for node in all_nodes:
        if hasattr(node, "depth"):
            max_depth = max(max_depth, node.depth)

    print(f"Maximum depth in tree: {max_depth}")

    # Find all nodes at maximum depth
    deepest_nodes = []
    for node in all_nodes:
        if hasattr(node, "depth") and node.depth == max_depth:
            deepest_nodes.append(node)

    print(f"Found {len(deepest_nodes)} nodes at depth {max_depth}")

    if not deepest_nodes:
        print("Warning: No nodes found at max depth, using best_path")
        return grid_data["best_path"]

    # If only one deepest node, use it
    if len(deepest_nodes) == 1:
        selected_node = deepest_nodes[0]
    else:
        # Multiple nodes at max depth - select the one with most rotation
        # Get the rotation direction from planner config
        target_direction = grid_data["planner_config"]["target_rotation_direction"]
        print(f"Target rotation direction: {target_direction}")

        # Calculate rotation for each deepest node
        best_node = None
        best_rotation = (
            -float("inf") if target_direction == "counterclockwise" else float("inf")
        )

        # Get root state for comparison
        root_state = all_nodes[0].state if all_nodes else None

        for node in deepest_nodes:
            # Calculate rotation from root to this node
            z_rotation = object_surface_gaiting_grid_planner.detect_rotation_direction(
                root_state, node.state
            )

            if z_rotation is not None:
                # Select based on rotation direction
                if target_direction == "clockwise":
                    # For clockwise, we want the most negative rotation
                    if z_rotation < best_rotation:
                        best_rotation = z_rotation
                        best_node = node
                else:  # counterclockwise
                    # For counterclockwise, we want the most positive rotation
                    if z_rotation > best_rotation:
                        best_rotation = z_rotation
                        best_node = node

        if best_node is None:
            selected_node = deepest_nodes[0]
            print("Could not determine rotation, using first deepest node")
        else:
            selected_node = best_node
            print(
                f"Selected deepest node with {np.rad2deg(best_rotation):.1f}° rotation"
            )

    # Reconstruct path from root to selected node
    path = []
    current = selected_node
    while current is not None:
        node_info = {
            "state": current.state,
            "depth": current.depth,
            "finger_moved": current.finger_moved.name if current.finger_moved else None,
            "action": current.action,
            "next_removable_finger": (
                current.next_removable_finger.name
                if current.next_removable_finger
                else None
            ),
        }
        path.append(node_info)
        current = current.parent

    path.reverse()  # Path should go from root to leaf

    print(f"Reconstructed path with {len(path)} nodes")
    return path


def reconstruct_actions_from_grid_path(best_path, all_nodes=None):
    """
    Extract actions and create local controllers from grid search path.

    Args:
        best_path: List of dictionaries containing path information
        all_nodes: Optional list of GridNode objects to extract debug trajectories from

    Returns:
        tuple: (actions, local_controllers, nominal_states, next_removable_fingers, debug_trajectories)
    """
    actions = []
    local_controllers = []
    nominal_states = []
    next_removable_fingers = []
    debug_trajectories = []

    # Add all states to nominal_states
    for node in best_path:
        state = node["state"]
        # Ensure state has correct shape (n, 1)
        if state.ndim == 1:
            state = state.reshape(-1, 1)
        nominal_states.append(state)

    # Extract actions and create controllers for transitions
    for i in range(1, len(best_path)):
        node = best_path[i]

        # Action is the p_P_step_direction
        action = node["action"]
        actions.append(action)

        # Extract debug trajectory if available
        debug_trajectory = None

        # First try to get from the dictionary node (for backward compatibility)
        if "debug_trajectory" in node:
            debug_trajectory = node["debug_trajectory"]
        # If not found and all_nodes is provided, try to match with GridNode
        elif all_nodes is not None:
            # Match by state to find corresponding GridNode
            node_state = node["state"]
            for grid_node in all_nodes:
                if hasattr(grid_node, "state") and np.allclose(
                    grid_node.state, node_state
                ):
                    if hasattr(grid_node, "debug_trajectory"):
                        debug_trajectory = grid_node.debug_trajectory
                    break

        debug_trajectories.append(debug_trajectory)

        # Extract next_removable_finger if available
        next_removable_finger_name = node.get("next_removable_finger")
        if next_removable_finger_name:
            # Find the corresponding FINGERS enum
            next_removable_finger = None
            for f in FINGERS:
                if f.name == next_removable_finger_name:
                    next_removable_finger = f
                    break
            next_removable_fingers.append(next_removable_finger)

        # Create a local controller that returns the finger moved
        finger_name = node["finger_moved"]
        if finger_name:
            # Find the corresponding FINGERS enum
            finger = None
            for f in FINGERS:
                if f.name == finger_name:
                    finger = f
                    break

            # Create a simple controller function
            def make_controller(finger_moved):
                def controller():
                    return (action, finger_moved)

                return controller

            local_controllers.append(make_controller(finger))
        else:
            # Should not happen for non-root nodes
            raise ValueError(f"No finger information for node at depth {node['depth']}")
    assert (
        len(actions)
        == len(local_controllers)
        == len(nominal_states) - 1
        == len(next_removable_fingers)
    )
    return (
        actions,
        local_controllers,
        nominal_states,
        next_removable_fingers,
        debug_trajectories,
    )


def _extract_cbf_weight(actions_dict, cbf_key):
    """
    Extract the weight for a CBF key from the actions w_dict.

    Returns the weight as a float, or None if not found.
    """
    w_dict = actions_dict.get("w_dict", {})
    if cbf_key in w_dict:
        w = w_dict[cbf_key]
        if hasattr(w, "flatten"):
            return float(w.flatten()[0])
        return float(w)
    return None


def evaluate_cbf_from_debug_trajectories(debug_trajectories, plot_dir=None, dpi=300):
    """
    Evaluate CBF satisfaction from stored debug trajectories by extracting h0 values
    from the observation data at each timestep.

    Only CBFs that are active (w_dict weight > 0) are included. Inactive CBFs are
    masked with NaN so they do not clutter the plots.

    Each observation key containing 'CBF' stores (x, dot_x) where x[0] is the h0 value.
    h0 > 0 means the CBF constraint is satisfied (safe region).

    Args:
        debug_trajectories: List of debug trajectory dicts from grid path nodes
        plot_dir: Directory to save plots (if None, plots are shown interactively)
        dpi: DPI for saved plots

    Returns:
        dict: CBF evaluation statistics
    """
    if not debug_trajectories or not any(t is not None for t in debug_trajectories):
        print("No debug trajectories available for CBF evaluation")
        return {}

    # Collect h0 values and active masks for all CBF keys across all transitions
    # Structure: {cbf_key: list of (h0, is_active) across all timesteps}
    all_h0_values = {}
    all_active_masks = {}
    # Per-timestep context: contact state and which finger is being moved
    all_fingers_in_contact = []  # shape will be (max_len, 4)
    all_finger_moved = []  # finger name string per timestep
    all_next_removable = []  # next_removable_finger name per timestep
    # Track transition boundaries (global timestep indices where transitions occur)
    transition_boundaries = []
    transition_labels = []
    global_timestep = 0

    for traj_idx, traj in enumerate(debug_trajectories):
        if traj is None:
            continue

        timesteps = traj.get("timesteps", [])
        if not timesteps:
            continue

        transition_boundaries.append(global_timestep)
        finger_moved = traj.get("finger_to_move", f"T{traj_idx}")
        next_removable = traj.get("next_removable_finger", None)
        transition_labels.append(finger_moved)

        for ts_data in timesteps:
            obs = ts_data.get(
                "observation_after", ts_data.get("observation_before", {})
            )
            actions = ts_data.get("actions", {})
            if not obs:
                all_fingers_in_contact.append(np.full(4, np.nan))
                all_finger_moved.append(finger_moved)
                all_next_removable.append(next_removable)
                global_timestep += 1
                continue

            # Extract FingersInContact from actions
            fic = actions.get("FingersInContact")
            if fic is not None:
                if hasattr(fic, "flatten"):
                    all_fingers_in_contact.append(fic.flatten()[:4].copy())
                else:
                    all_fingers_in_contact.append(
                        np.array(fic, dtype=float).flatten()[:4]
                    )
            else:
                all_fingers_in_contact.append(np.full(4, np.nan))
            all_finger_moved.append(finger_moved)
            all_next_removable.append(next_removable)

            for key, value in obs.items():
                if "CBF" not in key:
                    continue
                if isinstance(value, tuple) and len(value) == 2:
                    x_val = value[0]
                    if hasattr(x_val, "flatten"):
                        h0 = x_val.flatten()[0]
                    else:
                        h0 = float(x_val)

                    # Check if this CBF is active via w_dict
                    weight = _extract_cbf_weight(actions, key)
                    is_active = weight is not None and abs(weight) > 0

                    if key not in all_h0_values:
                        all_h0_values[key] = []
                        all_active_masks[key] = []
                    # Pad with NaN for previous timesteps if this key appeared late
                    while len(all_h0_values[key]) < global_timestep:
                        all_h0_values[key].append(np.nan)
                        all_active_masks[key].append(False)
                    all_h0_values[key].append(h0)
                    all_active_masks[key].append(is_active)

            global_timestep += 1

    # Convert per-timestep context to arrays
    if all_fingers_in_contact:
        fingers_in_contact_arr = np.array(all_fingers_in_contact)  # (max_len, 4)
    else:
        fingers_in_contact_arr = np.zeros((0, 4))
    finger_moved_arr = all_finger_moved  # list of strings, len = max_len
    next_removable_arr = all_next_removable  # list of strings/None, len = max_len

    if not all_h0_values:
        print("No CBF observation keys found in debug trajectories")
        return {}

    # Pad all series to same length
    max_len = global_timestep
    for key in all_h0_values:
        while len(all_h0_values[key]) < max_len:
            all_h0_values[key].append(np.nan)
            all_active_masks[key].append(False)

    # Convert to numpy arrays and apply active mask (NaN out inactive timesteps)
    h0_arrays = {}
    active_arrays = {}
    for key in all_h0_values:
        h0_arr = np.array(all_h0_values[key], dtype=float)
        active_arr = np.array(all_active_masks[key], dtype=bool)
        # Mask inactive timesteps with NaN
        h0_active = h0_arr.copy()
        h0_active[~active_arr] = np.nan
        h0_arrays[key] = h0_active
        active_arrays[key] = active_arr

    # Filter out CBFs that were never active
    active_keys = [k for k in h0_arrays if np.any(~np.isnan(h0_arrays[k]))]
    inactive_keys = [k for k in h0_arrays if k not in active_keys]

    # Separate CBF keys by type for organized plotting
    def categorize_keys(keys):
        joint_limit = sorted([k for k in keys if "JointLimit" in k])
        force_closure = sorted([k for k in keys if "ForceClosureCBF" in k])
        fingertip_dist = sorted(
            [k for k in keys if "FingertipDistance" in k or "FingertipObjectLift" in k]
        )
        distal_dist = sorted([k for k in keys if "Distal" in k and "Distance" in k])
        # FingerFingerMinimumDistanceCBF (always-on collision avoidance)
        finger_finger_min = sorted(
            [k for k in keys if "FingerFingerMinimumDistance" in k]
        )
        # FingerFingerDistanceCBF (toggled per-finger-pair distance)
        finger_finger_dist = sorted(
            [
                k
                for k in keys
                if "FingerFinger" in k
                and "MinimumDistance" not in k
                and "Distance" in k
            ]
        )
        # FingerCenterTableCBF and other table-related
        table_cbfs = sorted([k for k in keys if "Table" in k])
        categorized = set(
            joint_limit
            + force_closure
            + fingertip_dist
            + distal_dist
            + finger_finger_min
            + finger_finger_dist
            + table_cbfs
        )
        other = sorted([k for k in keys if k not in categorized])
        return (
            joint_limit,
            force_closure,
            fingertip_dist,
            distal_dist,
            finger_finger_min,
            finger_finger_dist,
            table_cbfs,
            other,
        )

    (
        joint_limit_keys,
        force_closure_keys,
        fingertip_dist_keys,
        distal_dist_keys,
        finger_finger_min_keys,
        finger_finger_dist_keys,
        table_cbf_keys,
        other_keys,
    ) = categorize_keys(active_keys)

    timestep_array = np.arange(max_len)

    # Compute statistics (only for active timesteps)
    stats = {}
    total_violations = 0
    total_samples = 0
    for key in active_keys:
        arr = h0_arrays[key]
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            continue
        violations = int(np.sum(valid < 0))
        total_violations += violations
        total_samples += len(valid)
        stats[key] = {
            "min_h0": float(np.min(valid)),
            "max_h0": float(np.max(valid)),
            "mean_h0": float(np.mean(valid)),
            "num_violations": violations,
            "violation_rate": float(violations / len(valid)),
            "num_active_samples": len(valid),
            "active_fraction": float(np.sum(active_arrays[key]) / max_len),
        }

    # Separate FingertipObjectLiftDistance CBFs: these start violated by design
    # (activated when finger is in contact, h0 < 0). Only count as real violations
    # timesteps where h0 was previously positive then went negative.
    lift_cbf_keys = set()
    for key in active_keys:
        if "FingertipObjectLiftDistance" in key:
            lift_cbf_keys.add(key)
    lift_design_violations = 0  # violations due to starting in unsafe set
    lift_real_violations = 0  # violations after h0 was positive
    for key in lift_cbf_keys:
        arr = h0_arrays[key]
        ever_positive = False
        for val in arr:
            if np.isnan(val):
                continue
            if val >= 0:
                ever_positive = True
            elif ever_positive:
                lift_real_violations += 1
            else:
                lift_design_violations += 1
        if key in stats:
            stats[key]["design_violations"] = True

    # Recompute totals excluding lift-distance design violations
    enforced_violations = total_violations - (
        lift_design_violations + lift_real_violations
    )
    enforced_samples = total_samples
    for key in lift_cbf_keys:
        if key in stats:
            enforced_samples -= stats[key]["num_active_samples"]

    # Print summary
    print("\n" + "=" * 60)
    print("CBF EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total timesteps analyzed: {max_len}")
    print(f"Total CBF keys found: {len(all_h0_values)}")
    print(f"Active CBF keys (weight > 0 at some point): {len(active_keys)}")
    print(f"Always-inactive CBF keys (skipped): {len(inactive_keys)}")
    print(
        f"Total active-sample violations (h0 < 0): {total_violations} / {total_samples}"
    )
    if total_samples > 0:
        print(f"Overall violation rate: {total_violations / total_samples * 100:.2f}%")
    print("\nExcluding FingertipObjectLiftDistance (starts violated by design):")
    print(f"  Enforced CBF violations: {enforced_violations} / {enforced_samples}")
    if enforced_samples > 0:
        print(
            f"  Enforced violation rate: {enforced_violations / enforced_samples * 100:.2f}%"
        )
    if lift_cbf_keys:
        print(
            f"  FingertipObjectLiftDistance: {lift_design_violations} design + {lift_real_violations} real violations"
        )

    # Print per-key stats for keys with violations
    violated_keys = {k: v for k, v in stats.items() if v["num_violations"] > 0}
    if violated_keys:
        print(f"\nCBF keys with violations ({len(violated_keys)}):")
        for key in sorted(violated_keys.keys()):
            s = violated_keys[key]
            design_tag = (
                " [starts-violated-by-design]" if s.get("design_violations") else ""
            )
            print(
                f"  {key}: min_h0={s['min_h0']:.4f}, violations={s['num_violations']}"
                f" ({s['violation_rate'] * 100:.1f}%), active {s['active_fraction'] * 100:.0f}% of path{design_tag}"
            )
    else:
        print("\nNo CBF violations detected among active CBFs")

    if inactive_keys:
        print(f"\nSkipped {len(inactive_keys)} always-inactive CBFs:")
        for key in sorted(inactive_keys):
            print(f"  {key}")

    # --- Plotting ---
    def _add_transition_markers(ax, boundaries, labels):
        for tb, lbl in zip(boundaries, labels):
            ax.axvline(x=tb, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

    def _save_or_show(fig, plot_dir, name_slug, dpi):
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(plot_dir, f"cbf_h0_{name_slug}_{timestamp}.png")
            plt.savefig(filename, dpi=dpi, bbox_inches="tight")
            print(f"Saved CBF plot to {filename}")
            plt.close(fig)
        else:
            plt.show()

    # --- Joint Limit CBFs: one subplot per finger ---
    if joint_limit_keys:
        finger_groups = {}
        for k in joint_limit_keys:
            # Parse joint index from key like "JointLimitCBF_lb_3" or "JointLimitCBF_ub_12"
            parts = k.split("_")
            try:
                joint_idx = int(parts[-1])
            except ValueError:
                joint_idx = -1
            finger_idx = joint_idx // 4 if joint_idx >= 0 else -1
            finger_groups.setdefault(finger_idx, []).append(k)

        finger_names_map = {0: "Index", 1: "Middle", 2: "Ring", 3: "Thumb", -1: "Other"}
        num_fingers = len(finger_groups)
        fig, axes = plt.subplots(
            num_fingers, 1, figsize=(14, 3.0 * num_fingers), sharex=True
        )
        if num_fingers == 1:
            axes = [axes]

        for ax_idx, (finger_idx, keys) in enumerate(sorted(finger_groups.items())):
            ax = axes[ax_idx]
            finger_name = finger_names_map.get(finger_idx, f"Finger {finger_idx}")
            for key in sorted(keys):
                h0_arr = h0_arrays[key]
                # Shorten label: "JointLimitCBF_lb_3" -> "lb_3"
                short = key.replace("JointLimitCBF_", "")
                ax.plot(timestep_array, h0_arr, linewidth=1.0, alpha=0.8, label=short)
            ax.axhline(y=0, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
            _add_transition_markers(ax, transition_boundaries, transition_labels)
            ax.set_ylabel("h0")
            ax.set_title(f"{finger_name} Finger Joint Limit CBFs")
            ax.legend(fontsize=8, loc="upper right", ncol=4)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Timestep")
        fig.suptitle(
            "Joint Limit CBFs h0 (active only)", fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        _save_or_show(fig, plot_dir, "joint_limit", dpi)

    # --- Force Closure CBFs: role-based analysis per policy phase ---
    #
    # Policy state machine (finger_lift_and_drop_policy.py):
    #   LIFTING -> TRAVERSING -> DROPPING -> ADJUSTING -> (success)
    #
    # Two FC roles per gaiting step:
    #   1. "Current grasp FC" = FC_exclude_{finger_being_moved}
    #      The 3 fingers in contact (excluding the lifted one) must maintain
    #      force closure throughout LIFT, TRAVERSE, and DROP.
    #   2. "Next-step FC" = FC_exclude_{next_removable_finger}
    #      By ADJUSTING, the subset excluding next_removable must be in
    #      force closure so the next finger can be safely lifted.
    #
    # These are dynamic lookups: the CBF key changes per gaiting step.
    if force_closure_keys:
        from matplotlib.patches import Patch

        # Build raw h0 arrays for all FC CBF keys (h0 from observation, regardless of weight)
        raw_h0_arrays = {}
        for key in force_closure_keys:
            raw_h0_arrays[key] = np.array(all_h0_values[key], dtype=float)

        # Infer phase per timestep
        any_fc_active = np.zeros(max_len, dtype=bool)
        for key in force_closure_keys:
            any_fc_active |= active_arrays[key]
        any_lift_cbf_active = np.zeros(max_len, dtype=bool)
        for key in active_arrays:
            if "FingertipObjectLiftDistance" in key:
                any_lift_cbf_active |= active_arrays[key]
        n_contacts = (
            np.nansum(fingers_in_contact_arr, axis=1)
            if len(fingers_in_contact_arr) > 0
            else np.full(max_len, np.nan)
        )

        # Phase: 0=LIFTING, 1=TRAVERSING, 2=DROPPING, 3=ADJUSTING
        phase_arr = np.full(max_len, np.nan)
        for t in range(max_len):
            nc = n_contacts[t]
            if np.isnan(nc):
                continue
            nc = int(nc)
            if nc >= 4:
                phase_arr[t] = 3  # ADJUSTING
            elif nc == 3:
                if not any_fc_active[t]:
                    phase_arr[t] = 0  # LIFTING
                elif any_lift_cbf_active[t]:
                    phase_arr[t] = 1  # TRAVERSING
                else:
                    phase_arr[t] = 2  # DROPPING

        phase_names = {0: "LIFT", 1: "TRAVERSE", 2: "DROP", 3: "ADJUST"}
        phase_colors_map = {0: "#9467bd", 1: "#2ca02c", 2: "#d62728", 3: "#1f77b4"}

        # Build role-based h0 time series:
        #   current_grasp_h0[t] = h0 of FC_exclude_{finger_being_moved[t]} ONLY when weight > 0
        #   next_step_h0[t]     = h0 of FC_exclude_{next_removable[t]} ONLY when weight > 0
        #   raw versions (regardless of weight) for plotting context
        current_grasp_h0 = np.full(max_len, np.nan)
        current_grasp_h0_raw = np.full(max_len, np.nan)
        next_step_h0 = np.full(max_len, np.nan)
        next_step_h0_raw = np.full(max_len, np.nan)

        for t in range(max_len):
            # Current grasp: exclude the finger being moved
            moved = finger_moved_arr[t] if t < len(finger_moved_arr) else None
            if moved is not None:
                fc_key = f"ForceClosureCBF_exclude_{moved}"
                if fc_key in raw_h0_arrays and t < len(raw_h0_arrays[fc_key]):
                    current_grasp_h0_raw[t] = raw_h0_arrays[fc_key][t]
                    # Only count as enforced when weight > 0
                    if (
                        fc_key in active_arrays
                        and t < len(active_arrays[fc_key])
                        and active_arrays[fc_key][t]
                    ):
                        current_grasp_h0[t] = raw_h0_arrays[fc_key][t]

            # Next step: exclude next_removable
            nr = next_removable_arr[t] if t < len(next_removable_arr) else None
            if nr is not None:
                fc_key = f"ForceClosureCBF_exclude_{nr}"
                if fc_key in raw_h0_arrays and t < len(raw_h0_arrays[fc_key]):
                    next_step_h0_raw[t] = raw_h0_arrays[fc_key][t]
                    if (
                        fc_key in active_arrays
                        and t < len(active_arrays[fc_key])
                        and active_arrays[fc_key][t]
                    ):
                        next_step_h0[t] = raw_h0_arrays[fc_key][t]

        # --- Plot: 3 rows ---
        # Row 1: Current grasp FC h0 (should be >= 0 during LIFT/TRAVERSE/DROP)
        # Row 2: Next-step FC h0 (should be >= 0 by ADJUSTING)
        # Row 3: Phase strip
        fig, (ax_current, ax_next, ax_phase) = plt.subplots(
            3,
            1,
            figsize=(16, 10),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 3, 1]},
        )

        # --- Row 1: Current grasp FC ---
        # Plot raw h0 as faint background, enforced h0 as solid
        # Raw (unenforced) for visual context
        ax_current.plot(
            timestep_array,
            current_grasp_h0_raw,
            linewidth=0.5,
            alpha=0.2,
            color="tab:blue",
            label="h0 (unenforced, weight=0)",
        )
        # Enforced (weight > 0) in solid
        ax_current.plot(
            timestep_array,
            current_grasp_h0,
            linewidth=0.8,
            alpha=0.9,
            color="tab:blue",
            label="h0 (enforced, weight>0)",
        )
        ax_current.axhline(y=0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        _add_transition_markers(ax_current, transition_boundaries, transition_labels)

        # Compute stats ONLY for enforced timesteps
        valid_enforced = current_grasp_h0[~np.isnan(current_grasp_h0)]
        n_enforced_violations = (
            int(np.sum(valid_enforced < 0)) if len(valid_enforced) > 0 else 0
        )
        n_enforced_total = len(valid_enforced)
        enforced_min = (
            float(np.min(valid_enforced)) if len(valid_enforced) > 0 else float("nan")
        )

        ax_current.set_ylabel("h0")
        ax_current.set_title(
            f"Current Grasp FC: h0 of FC_exclude_{{finger_being_moved}}\n"
            f"Enforced (weight>0): {n_enforced_violations}/{n_enforced_total} violations "
            f"({n_enforced_violations / n_enforced_total * 100:.1f}% of timesteps), "
            f"min h0 = {enforced_min:.4f}",
            fontsize=10,
        )
        ax_current.legend(fontsize=8, loc="upper right")
        ax_current.grid(True, alpha=0.3)

        # Per-phase breakdown for enforced current grasp
        n_gaiting_violations = n_enforced_violations
        n_gaiting_total = n_enforced_total
        gaiting_min = enforced_min

        # --- Row 2: Next-step FC ---
        # Raw for context, enforced for stats
        ax_next.plot(
            timestep_array,
            next_step_h0_raw,
            linewidth=0.5,
            alpha=0.2,
            color="tab:orange",
            label="h0 (unenforced, weight=0)",
        )
        ax_next.plot(
            timestep_array,
            next_step_h0,
            linewidth=0.8,
            alpha=0.9,
            color="tab:orange",
            label="h0 (enforced, weight>0)",
        )
        ax_next.axhline(y=0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        _add_transition_markers(ax_next, transition_boundaries, transition_labels)

        # Compute stats ONLY for enforced timesteps
        valid_next_enforced = next_step_h0[~np.isnan(next_step_h0)]
        n_adjust_violations = (
            int(np.sum(valid_next_enforced < 0)) if len(valid_next_enforced) > 0 else 0
        )
        n_adjust_total = len(valid_next_enforced)
        adjust_min = (
            float(np.min(valid_next_enforced))
            if len(valid_next_enforced) > 0
            else float("nan")
        )

        ax_next.set_ylabel("h0")
        ax_next.set_title(
            f"Next-Step FC: h0 of FC_exclude_{{next_removable}}\n"
            f"Enforced (weight>0): {n_adjust_violations}/{n_adjust_total} violations "
            f"({n_adjust_violations / n_adjust_total * 100:.1f}% of timesteps), "
            f"min h0 = {adjust_min:.4f}",
            fontsize=10,
        )
        ax_next.legend(fontsize=8, loc="upper right")
        ax_next.grid(True, alpha=0.3)

        # --- Row 3: Phase strip ---
        for p_idx, p_color in phase_colors_map.items():
            mask = phase_arr == p_idx
            if not np.any(mask):
                continue
            ax_phase.fill_between(
                timestep_array,
                0,
                1,
                where=mask,
                color=p_color,
                alpha=0.6,
                linewidth=0,
                step="mid",
            )
        _add_transition_markers(ax_phase, transition_boundaries, transition_labels)
        ax_phase.set_ylabel("phase")
        ax_phase.set_ylim(0, 1)
        ax_phase.set_yticks([])
        ax_phase.set_xlabel("Timestep")
        ax_phase.grid(False)

        # Phase legend
        phase_legend = [
            Patch(facecolor=phase_colors_map[0], alpha=0.6, label="LIFTING"),
            Patch(facecolor=phase_colors_map[1], alpha=0.6, label="TRAVERSING"),
            Patch(facecolor=phase_colors_map[2], alpha=0.6, label="DROPPING"),
            Patch(facecolor=phase_colors_map[3], alpha=0.6, label="ADJUSTING"),
        ]
        ax_phase.legend(handles=phase_legend, fontsize=7, loc="upper right", ncol=4)

        fig.suptitle(
            "Force Closure CBFs -- Role-Based Policy Analysis\n"
            "Current grasp: 3 in-contact fingers excl. lifted finger must hold FC during LIFT/TRAVERSE/DROP\n"
            "Next step: FC excl. next_removable must be satisfied by ADJUSTING",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout()
        _save_or_show(fig, plot_dir, "force_closure", dpi)

        # Print role-based analysis (enforced only = weight > 0)
        #
        # Policy FC enforcement:
        #   LIFTING:     No FC CBF enforced (assumes FC maintained passively)
        #   TRAVERSING:  FC_exclude_{next_finger_to_move} enforced (prepares next gait)
        #   DROPPING:    FC_exclude_{next_finger_to_move} enforced (prepares next gait)
        #   ADJUSTING:   FC_exclude_{finger_just_moved} enforced (via grasping action)
        #
        # Note: The current-grasp FC (FC_exclude_{finger_being_moved}) is NOT
        # explicitly enforced during LIFT/TRAVERSE/DROP. The policy assumes it
        # is maintained passively by the other tasks.
        print("\nForce Closure -- Role-Based Analysis (enforced only, weight > 0):")
        print("  Current grasp FC (FC_exclude_{finger_being_moved}):")
        if n_gaiting_total > 0:
            print(
                f"    Enforced violations: {n_gaiting_violations}/{n_gaiting_total} "
                f"({n_gaiting_violations / n_gaiting_total * 100:.1f}%)"
            )
            print(f"    Min h0 (enforced): {gaiting_min:.4f}")
        else:
            print(
                "    Not enforced during LIFT/TRAVERSE/DROP (policy assumes passive maintenance)"
            )
        # Per-phase breakdown for enforced current grasp
        for p_idx in [0, 1, 2]:
            p_mask = phase_arr == p_idx
            p_vals = current_grasp_h0[p_mask & ~np.isnan(current_grasp_h0)]
            if len(p_vals) > 0:
                n_v = int(np.sum(p_vals < 0))
                print(
                    f"    {phase_names[p_idx]:10s}: {n_v:4d}/{len(p_vals):5d} violations "
                    f"({n_v / len(p_vals) * 100:.1f}%), min h0={np.min(p_vals):.4f}"
                )

        # Observed (unenforced) current grasp FC for reference
        valid_raw = current_grasp_h0_raw[~np.isnan(current_grasp_h0_raw)]
        if len(valid_raw) > 0:
            n_raw_violations = int(np.sum(valid_raw < 0))
            print(
                f"    Observed (unenforced): {n_raw_violations}/{len(valid_raw)} h0<0 "
                f"({n_raw_violations / len(valid_raw) * 100:.1f}%), min h0={np.min(valid_raw):.4f}"
            )

        print(
            "  Next-step FC (FC_exclude_{next_removable}, enforced in TRAVERSE/DROP/ADJUST):"
        )
        if n_adjust_total > 0:
            print(
                f"    Enforced violations: {n_adjust_violations}/{n_adjust_total} "
                f"({n_adjust_violations / n_adjust_total * 100:.1f}%)"
            )
            print(f"    Min h0 (enforced): {adjust_min:.4f}")
        else:
            print("    No enforced samples")

    # --- Generic grouped plot for remaining categories ---
    remaining_groups = []
    if fingertip_dist_keys:
        remaining_groups.append(
            ("Fingertip Lift Distance CBFs", fingertip_dist_keys, "fingertip_distance")
        )
    if distal_dist_keys:
        remaining_groups.append(
            ("Distal-Object Distance CBFs", distal_dist_keys, "distal_distance")
        )
    if finger_finger_min_keys:
        remaining_groups.append(
            (
                "Finger-Finger Min Distance CBFs",
                finger_finger_min_keys,
                "finger_finger_min_dist",
            )
        )
    if finger_finger_dist_keys:
        remaining_groups.append(
            (
                "Finger-Finger Distance CBFs",
                finger_finger_dist_keys,
                "finger_finger_dist",
            )
        )
    if table_cbf_keys:
        remaining_groups.append(
            ("Table Avoidance CBFs", table_cbf_keys, "table_avoidance")
        )
    if other_keys:
        remaining_groups.append(("Other CBFs", other_keys, "other"))

    for group_name, keys, slug in remaining_groups:
        fig, ax = plt.subplots(figsize=(14, 5))
        for key in keys:
            h0_arr = h0_arrays[key]
            # Shorten labels by stripping the group-common prefix
            short = key
            for prefix in [
                "FingertipObjectLiftDistanceCBF_",
                "FingertipDistanceCBF_",
                "DistalObjectDistanceCBF_",
                "FingerFingerMinimumDistanceCBF_",
                "FingerFingerDistanceCBF_",
                "FingerCenterTableCBF_",
            ]:
                if short.startswith(prefix):
                    short = short[len(prefix) :]
                    break
            ax.plot(timestep_array, h0_arr, linewidth=1.0, alpha=0.8, label=short)
        ax.axhline(y=0, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
        _add_transition_markers(ax, transition_boundaries, transition_labels)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("h0")
        ax.set_title(f"{group_name} h0 (active only)")
        ax.legend(fontsize=8, loc="best", ncol=max(1, len(keys) // 6))
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save_or_show(fig, plot_dir, slug, dpi)

    return stats


def visualize_nodes_only(planner, path_nodes, hold_time=2.0):
    """
    Visualize states at each node in sequence without simulating path transitions.

    Args:
        planner: The grid planner instance
        path_nodes: List of node dictionaries containing state information
        hold_time: Time to hold each state for visualization (seconds)
    """
    print(f"Visualizing {len(path_nodes)} node states...")

    # Get access to the simulation environment
    env = planner.main_env
    sim = None

    # Try to find the sim object through potential wrappers
    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        print("Error: Could not find sim object for visualization")
        return

    for i, node_info in enumerate(path_nodes):
        state = node_info["state"]
        depth = node_info.get("depth", i)  # Keep fallback for compatibility
        # Keep fallback for compatibility
        finger_moved = node_info.get("finger_moved", "None")

        # Get object quaternion and calculate rotation/tilt
        qpos = object_surface_gaiting_grid_planner.state_to_qpos(state)
        object_quat = qpos.flatten()[3:7]

        # Calculate tilt angle (deviation from upright)
        # For an upright object, z-axis should point up [0, 0, 1]
        # Convert quaternion to rotation matrix using scipy
        # scipy expects quaternion in xyzw order, MuJoCo uses wxyz
        quat_xyzw = np.array(
            [object_quat[1], object_quat[2], object_quat[3], object_quat[0]]
        )
        rotation = R.from_quat(quat_xyzw)
        rot_matrix = rotation.as_matrix()
        z_axis = rot_matrix[:, 2]  # Third column is z-axis in world frame

        # Tilt is angle between object z-axis and world z-axis
        tilt_angle = np.arccos(np.clip(z_axis[2], -1.0, 1.0))
        tilt_degrees = np.degrees(tilt_angle)

        # Calculate rotation around z-axis (yaw)
        # Project x-axis onto xy-plane and measure angle from world x-axis
        x_axis = rot_matrix[:, 0]  # First column is x-axis in world frame
        yaw_angle = np.arctan2(x_axis[1], x_axis[0])
        yaw_degrees = np.degrees(yaw_angle)

        print(
            f"Node {i + 1}/{len(path_nodes)} - Depth: {depth}, Finger: {finger_moved}"
        )
        print(f"  Object Rotation (yaw): {yaw_degrees:.1f}°, Tilt: {tilt_degrees:.1f}°")
        print(
            f"  Object quaternion: [{object_quat[0]:.3f}, {object_quat[1]:.3f}, {object_quat[2]:.3f}, {object_quat[3]:.3f}]"
        )

        options = {"qpos": qpos}
        observation, info = env.reset(options=options)
        # Hold the state for visualization with proper rendering
        time.time()
        if sim.visualizer is not None:
            sim.visualizer.visualize(sim.data)
        time.sleep(hold_time)  # Small sleep to prevent busy waiting

    print("✓ Node visualization completed")


def open_fingers_outward(
    planner, initial_state, opening_distance, timestep_delay, num_steps=50
):
    """
    Move fingers outward very slightly in the normal direction using Jacobian-based control.

    Args:
        planner: The grid planner instance
        initial_state: Initial state to start from
        opening_distance: Distance to move outward in meters (default: 5mm - very slight opening)
        timestep_delay: Delay between timesteps in seconds
        num_steps: Number of steps for the opening motion
    """
    print(
        f"\nOpening fingers slightly by {opening_distance * 1000:.1f}mm over {num_steps} steps..."
    )

    # Get access to the simulation environment
    env = planner.main_env
    sim = None

    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        print("Error: Could not find sim object")
        return

    # Set initial state
    qpos = object_surface_gaiting_grid_planner.state_to_qpos(initial_state)
    sim.data.qpos[:] = qpos.flatten()
    sim.data.qvel[:] = 0

    import mujoco as mj

    mj.mj_forward(sim.model, sim.data)

    # Get initial joint positions
    initial_joint_positions = sim.data.qpos[sim.finger_joint_q_indices].copy()

    # Get initial fingertip positions and compute normals (away from object)
    initial_fingertip_positions = []
    fingertip_normals = []
    object_pos = sim.data.qpos[:3].copy()

    for finger in FINGERS:
        if (
            hasattr(sim, "finger_geom_ids")
            and "fingertip-center" in sim.finger_geom_ids[finger]
        ):
            geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
        elif (
            hasattr(sim, "finger_geom_ids")
            and "fingertip" in sim.finger_geom_ids[finger]
        ):
            geom_id = sim.finger_geom_ids[finger]["fingertip"]
        else:
            continue

        initial_pos = sim.data.geom_xpos[geom_id].copy()
        initial_fingertip_positions.append(initial_pos)

        # Compute normal direction (pointing away from object)
        normal = initial_pos - object_pos
        normal = normal / (np.linalg.norm(normal) + 1e-8)
        fingertip_normals.append(normal)

    initial_fingertip_positions = np.array(initial_fingertip_positions)
    fingertip_normals = np.array(fingertip_normals)

    # Perform opening motion using Jacobian-based IK
    current_joints = initial_joint_positions.copy()

    for step in range(num_steps):
        alpha = (step + 1) / num_steps
        target_offset = opening_distance * alpha

        # Compute target fingertip positions (move along normals)
        target_fingertip_positions = (
            initial_fingertip_positions + fingertip_normals * target_offset
        )

        # Set current joint positions
        sim.data.qpos[sim.finger_joint_q_indices] = current_joints
        mj.mj_forward(sim.model, sim.data)

        # Get current fingertip positions
        current_fingertip_positions = []
        for finger in FINGERS:
            if (
                hasattr(sim, "finger_geom_ids")
                and "fingertip-center" in sim.finger_geom_ids[finger]
            ):
                geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
            elif (
                hasattr(sim, "finger_geom_ids")
                and "fingertip" in sim.finger_geom_ids[finger]
            ):
                geom_id = sim.finger_geom_ids[finger]["fingertip"]
            else:
                current_fingertip_positions.append(np.zeros(3))
                continue
            current_fingertip_positions.append(sim.data.geom_xpos[geom_id].copy())
        current_fingertip_positions = np.array(current_fingertip_positions)

        # Compute position errors
        position_errors = target_fingertip_positions - current_fingertip_positions
        position_errors_flat = position_errors.flatten()

        # Compute Jacobian for all fingertips using finite differences
        epsilon = 1e-6
        J = np.zeros((12, 16))
        for j in range(16):
            sim.data.qpos[sim.finger_joint_q_indices[j]] += epsilon
            mj.mj_forward(sim.model, sim.data)

            perturbed_positions = []
            for finger in FINGERS:
                if (
                    hasattr(sim, "finger_geom_ids")
                    and "fingertip-center" in sim.finger_geom_ids[finger]
                ):
                    geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
                elif (
                    hasattr(sim, "finger_geom_ids")
                    and "fingertip" in sim.finger_geom_ids[finger]
                ):
                    geom_id = sim.finger_geom_ids[finger]["fingertip"]
                else:
                    perturbed_positions.append(np.zeros(3))
                    continue
                perturbed_positions.append(sim.data.geom_xpos[geom_id].copy())

            perturbed_positions = np.array(perturbed_positions)
            J[:, j] = (
                (perturbed_positions - current_fingertip_positions) / epsilon
            ).flatten()

            sim.data.qpos[sim.finger_joint_q_indices[j]] -= epsilon

        mj.mj_forward(sim.model, sim.data)

        # Use damped least squares to compute joint velocity
        damping = 0.01
        J_damped = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(12))
        delta_q = J_damped @ position_errors_flat

        # Update joint positions with gain
        gain = 0.5
        current_joints = current_joints + gain * delta_q

        # Clip to joint limits
        current_joints = np.clip(current_joints, -np.pi, np.pi)

        # Set joint positions
        sim.data.qpos[sim.finger_joint_q_indices] = current_joints
        mj.mj_forward(sim.model, sim.data)

        # Send to hardware if enabled
        if (
            hasattr(sim, "hardware_enabled")
            and sim.hardware_enabled
            and hasattr(sim, "hardware_connected")
            and sim.hardware_connected
        ):
            sim.send_joint_positions_to_hardware(
                current_joints,
                fingertip_p_desired_offset=np.zeros((4, 3)),
                fingers_in_contact=np.zeros(4),
            )

        # Visualize if not headless
        if sim.visualizer is not None:
            sim.visualizer.visualize(sim.data)

        time.sleep(timestep_delay)

        if (step + 1) % 10 == 0:
            print(f"  Opening progress: {alpha * 100:.0f}%")

    print(
        "Fingers opened slightly. Press Enter to close onto the first configuration..."
    )
    input()


def close_to_first_configuration(planner, first_state, timestep_delay, num_steps=100):
    """
    Close fingers onto the first configuration using Jacobian-based control.

    Args:
        planner: The grid planner instance
        first_state: The first state in the manipulation plan
        timestep_delay: Delay between timesteps in seconds
        num_steps: Number of steps for the closing motion
    """
    print(
        f"\nClosing fingers to first configuration over {num_steps} steps using Jacobian control..."
    )

    # Get access to the simulation environment
    env = planner.main_env
    sim = None

    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        print("Error: Could not find sim object")
        return

    import mujoco as mj

    # Get target state information
    target_qpos = object_surface_gaiting_grid_planner.state_to_qpos(first_state)
    target_joints = target_qpos.flatten()[sim.finger_joint_q_indices]

    # Set object pose to target
    sim.data.qpos[:7] = target_qpos.flatten()[:7]

    # Compute target fingertip positions by setting target joints temporarily
    sim.data.qpos[sim.finger_joint_q_indices] = target_joints
    mj.mj_forward(sim.model, sim.data)

    target_fingertip_positions = []
    for finger in FINGERS:
        if (
            hasattr(sim, "finger_geom_ids")
            and "fingertip-center" in sim.finger_geom_ids[finger]
        ):
            geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
        elif (
            hasattr(sim, "finger_geom_ids")
            and "fingertip" in sim.finger_geom_ids[finger]
        ):
            geom_id = sim.finger_geom_ids[finger]["fingertip"]
        else:
            target_fingertip_positions.append(np.zeros(3))
            continue
        target_fingertip_positions.append(sim.data.geom_xpos[geom_id].copy())
    target_fingertip_positions = np.array(target_fingertip_positions)

    # Get current joint positions and restore them
    current_joints = sim.data.qpos[sim.finger_joint_q_indices].copy()

    # Perform closing motion using Jacobian-based control
    for step in range(num_steps):
        alpha = (step + 1) / num_steps

        # Set current state
        sim.data.qpos[sim.finger_joint_q_indices] = current_joints
        sim.data.qpos[:7] = target_qpos.flatten()[:7]
        mj.mj_forward(sim.model, sim.data)

        # Get current fingertip positions
        current_fingertip_positions = []
        for finger in FINGERS:
            if (
                hasattr(sim, "finger_geom_ids")
                and "fingertip-center" in sim.finger_geom_ids[finger]
            ):
                geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
            elif (
                hasattr(sim, "finger_geom_ids")
                and "fingertip" in sim.finger_geom_ids[finger]
            ):
                geom_id = sim.finger_geom_ids[finger]["fingertip"]
            else:
                current_fingertip_positions.append(np.zeros(3))
                continue
            current_fingertip_positions.append(sim.data.geom_xpos[geom_id].copy())
        current_fingertip_positions = np.array(current_fingertip_positions)

        # Compute position errors (gradually increase target as we converge)
        position_errors = target_fingertip_positions - current_fingertip_positions
        position_errors_flat = position_errors.flatten()

        # Compute Jacobian for all fingertips using finite differences
        epsilon = 1e-6
        J = np.zeros((12, 16))
        for j in range(16):
            sim.data.qpos[sim.finger_joint_q_indices[j]] += epsilon
            mj.mj_forward(sim.model, sim.data)

            perturbed_positions = []
            for finger in FINGERS:
                if (
                    hasattr(sim, "finger_geom_ids")
                    and "fingertip-center" in sim.finger_geom_ids[finger]
                ):
                    geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
                elif (
                    hasattr(sim, "finger_geom_ids")
                    and "fingertip" in sim.finger_geom_ids[finger]
                ):
                    geom_id = sim.finger_geom_ids[finger]["fingertip"]
                else:
                    perturbed_positions.append(np.zeros(3))
                    continue
                perturbed_positions.append(sim.data.geom_xpos[geom_id].copy())

            perturbed_positions = np.array(perturbed_positions)
            J[:, j] = (
                (perturbed_positions - current_fingertip_positions) / epsilon
            ).flatten()

            sim.data.qpos[sim.finger_joint_q_indices[j]] -= epsilon

        mj.mj_forward(sim.model, sim.data)

        # Use damped least squares to compute joint velocity
        damping = 0.01
        J_damped = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(12))
        delta_q = J_damped @ position_errors_flat

        # Update joint positions with adaptive gain (higher as we get closer)
        gain = 0.3 + 0.5 * alpha  # Gradually increase gain from 0.3 to 0.8
        current_joints = current_joints + gain * delta_q

        # Clip to joint limits
        current_joints = np.clip(current_joints, -np.pi, np.pi)

        # Set joint positions
        sim.data.qpos[sim.finger_joint_q_indices] = current_joints
        mj.mj_forward(sim.model, sim.data)

        # Send to hardware if enabled
        if (
            hasattr(sim, "hardware_enabled")
            and sim.hardware_enabled
            and hasattr(sim, "hardware_connected")
            and sim.hardware_connected
        ):
            # Gradually increase contact as we approach the target
            fingers_in_contact = np.ones(4) * alpha
            fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                fingers_in_contact=fingers_in_contact,
                max_penetration_depth=sim.config["hardware"]["max_penetration_depth"],
                external_wrench=None,
            )
            sim.send_joint_positions_to_hardware(
                current_joints,
                fingertip_p_desired_offset=fingertip_offsets,
                fingers_in_contact=fingers_in_contact,
            )

        # Visualize if not headless
        if sim.visualizer is not None:
            sim.visualizer.visualize(sim.data)

        time.sleep(timestep_delay)

        if (step + 1) % 20 == 0:
            error_norm = np.linalg.norm(position_errors)
            print(
                f"  Closing progress: {alpha * 100:.0f}%, error: {error_norm * 1000:.2f}mm"
            )

    print(
        "Fingers closed to first configuration. Press Enter to start plan execution..."
    )
    input()


def compute_wrist_angles(
    elapsed_time,
    initial_j5,
    initial_j6,
    motion_type,
    j5_amplitude,
    j6_amplitude,
    j5_frequency,
    j6_frequency,
    j5_offset,
    j6_offset,
):
    """
    Compute target wrist angles based on elapsed time and motion pattern.

    Args:
        elapsed_time: Time since start of playback in seconds
        initial_j5, initial_j6: Starting joint angles (radians)
        motion_type: "sinusoidal", "linear", or "constant"
        j5_amplitude, j6_amplitude: Oscillation amplitudes (radians)
        j5_frequency, j6_frequency: Oscillation frequencies (Hz) - decoupled
        j5_offset, j6_offset: Center offsets from initial position

    Returns:
        (j5_target, j6_target): Target angles in radians
    """
    # Franka joint limits (from franka_deoxys_utils.py)
    J5_LIMITS = (-2.8973, 2.8973)
    J6_LIMITS = (-0.0175, 3.7525)  # Asymmetric!

    # Smooth cosine ramp-up to avoid sudden acceleration at start.
    # sin(2*pi*f*t) has maximum slope at t=0, so without ramping the arm
    # gets commanded at peak velocity from the very first timestep.
    # Multiplying by 0.5*(1 - cos(pi*t/T)) gives zero velocity AND zero
    # acceleration at t=0, then smoothly reaches full amplitude after T seconds.
    ramp_duration = 4.0  # seconds
    if elapsed_time >= ramp_duration:
        ramp = 1.0
    else:
        ramp = 0.5 * (1.0 - np.cos(np.pi * elapsed_time / ramp_duration))

    if motion_type == "sinusoidal":
        # Sinusoidal oscillation around center point (decoupled frequencies)
        j5_target = (
            initial_j5
            + ramp * j5_offset
            + ramp * j5_amplitude * np.sin(2 * np.pi * j5_frequency * elapsed_time)
        )
        j6_target = (
            initial_j6
            + ramp * j6_offset
            + ramp * j6_amplitude * np.sin(2 * np.pi * j6_frequency * elapsed_time)
        )
    elif motion_type == "linear":
        # Linear ramp (for testing range of motion) - decoupled frequencies
        j5_phase = (elapsed_time * j5_frequency) % 2.0  # 0 to 2 cycle
        j6_phase = (elapsed_time * j6_frequency) % 2.0
        if j5_phase < 1.0:
            j5_target = initial_j5 + ramp * (j5_offset + j5_amplitude * j5_phase)
        else:
            j5_target = initial_j5 + ramp * (
                j5_offset + j5_amplitude * (2.0 - j5_phase)
            )
        if j6_phase < 1.0:
            j6_target = initial_j6 + ramp * (j6_offset + j6_amplitude * j6_phase)
        else:
            j6_target = initial_j6 + ramp * (
                j6_offset + j6_amplitude * (2.0 - j6_phase)
            )
    else:  # "constant"
        j5_target = initial_j5 + ramp * j5_offset
        j6_target = initial_j6 + ramp * j6_offset

    # Clamp to joint limits
    j5_target = np.clip(j5_target, J5_LIMITS[0], J5_LIMITS[1])
    j6_target = np.clip(j6_target, J6_LIMITS[0], J6_LIMITS[1])

    return j5_target, j6_target


def compute_wrist_orientation_from_arm_joints(arm_controller, arm_joint_positions):
    """
    Compute wrist (hand base) orientation matrix from arm joint positions using FK.
    Uses Deoxys's PyBullet FK via FrankaController.

    Args:
        arm_controller: FrankaController instance
        arm_joint_positions: 7-element array of arm joint positions (radians)

    Returns:
        3x3 rotation matrix representing wrist (hand base) orientation in world frame,
        or None if computation fails
    """
    if arm_controller is None:
        return None

    try:
        # Get EE orientation using Deoxys's PyBullet FK
        R_WE = arm_controller.compute_ee_orientation_from_joints(arm_joint_positions)
        if R_WE is None:
            return None

        # Get X_EH transform (cached to avoid reading JSON from disk every call)
        if not hasattr(compute_wrist_orientation_from_arm_joints, "_X_EH"):
            from safepbds.utils.franka_config_loader import load_default_config

            franka_config = load_default_config()
            compute_wrist_orientation_from_arm_joints._X_EH = franka_config.get_X_EH()
        X_EH = compute_wrist_orientation_from_arm_joints._X_EH

        # Compute hand orientation: R_WH = R_WE @ R_EH
        R_EH = X_EH[:3, :3]
        R_WH = R_WE @ R_EH

        return R_WH

    except Exception:
        return None


def playback_recorded_trajectories(
    planner,
    debug_trajectories,
    nominal_states,
    timestep_delay,
    tracking_data_collector,
    transition_wait_time,
    fingertip_tracker,
    enable_opening_phase,
    enable_wrist_motion,
    wrist_motion_type,
    wrist_j5_amplitude,
    wrist_j6_amplitude,
    wrist_j5_frequency,
    wrist_j6_frequency,
    wrist_j5_offset,
    wrist_j6_offset,
    mock_arm,
    playback_stride,
    num_stops,
    pause_interval_deg,
    nominal_states_for_rotation,
):
    """
    Playback the exact states recorded during planning without rerunning PBDS.
    Supports hardware mode by sending joint commands and computing impedance control.

    Args:
        planner: The grid planner instance
        debug_trajectories: List of recorded trajectories from planning
        nominal_states: List of nominal states from the path (for showing expected angles)
        timestep_delay: Delay between timesteps in seconds (default: 0.02 for 50Hz)
        tracking_data_collector: Optional collector for hardware tracking data
        transition_wait_time: Wait time between transitions
        fingertip_tracker: Optional FingertipTracker for detailed fingertip error tracking
        enable_opening_phase: If True, perform opening and closing phases before execution
        enable_wrist_motion: If True, enable independent wrist (J5/J6) motion during playback
        wrist_motion_type: Motion pattern type ("sinusoidal", "linear", or "constant")
        wrist_j5_amplitude: J5 oscillation amplitude in radians (default: 1.5 rad = ~86 deg)
        wrist_j6_amplitude: J6 oscillation amplitude in radians (default: 0.3 rad)
        wrist_j5_frequency: J5 oscillation frequency in Hz (default: 0.1 - slow for large motion)
        wrist_j6_frequency: J6 oscillation frequency in Hz (default: 0.5)
        wrist_j5_offset: J5 center offset from initial position (radians)
        wrist_j6_offset: J6 center offset from initial position (radians)
        mock_arm: If True, use mock arm controller for testing without real hardware
        num_stops: Number of evenly-spaced pause points, or 0 to disable
        pause_interval_deg: Pause every N degrees of cumulative rotation, or None to disable
        nominal_states_for_rotation: Nominal states used to compute total planned rotation
    """
    if not debug_trajectories:
        print("No debug trajectories available for playback")
        return

    # Get access to the simulation environment EARLY (needed for arm reset before opening)
    env = planner.main_env
    sim = None

    # Try to find the sim object through potential wrappers
    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        print("Error: Could not find sim object for visualization")
        return

    # Check if hardware is enabled
    hardware_enabled = (
        hasattr(sim, "hardware_enabled")
        and sim.hardware_enabled
        and hasattr(sim, "hardware_connected")
        and sim.hardware_connected
    )

    if hardware_enabled:
        print("Hardware mode detected - will send joint commands during playback")

    # Check if arm hardware is already available on sim (e.g., set up by another script)
    arm_hardware_available = (
        enable_wrist_motion
        and hasattr(sim, "arm_hardware_enabled")
        and sim.arm_hardware_enabled
        and hasattr(sim, "arm_controller")
        and sim.arm_controller is not None
        and hasattr(sim, "arm_joint_q_indices")
        and sim.arm_joint_q_indices is not None
    )

    # If wrist motion is enabled but arm not yet set up, create controller
    # When hardware_enabled (hand hardware is on), assume real arm should be used
    # Otherwise, create mock arm only if --mock-arm is passed
    arm_controller_created = None
    arm_controller = None
    if enable_wrist_motion and not arm_hardware_available:
        from safepbds.utils import franka_deoxys_utils as franka_utils

        if hardware_enabled:
            # Hand hardware is on - assume real arm is available
            print("=" * 60)
            print("INITIALIZING FRANKA ARM CONTROLLER (HARDWARE MODE)")
            print("=" * 60)
            print(
                "NOTE: Requires PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python environment variable"
            )
            arm_controller_created = franka_utils.get_controller(
                mock_mode=False, use_visualizer=False
            )
            print("Franka arm controller initialized - connected to real robot")
            # Try to set the arm controller on the sim (may fail if no arm in sim)
            if hasattr(sim, "arm_type") and sim.arm_type is not None:
                sim.set_arm_controller(arm_controller_created, enable_hardware=True)
            else:
                print("Note: No arm in simulation - will use arm controller directly")
            arm_hardware_available = True
        elif mock_arm:
            # No hand hardware, but mock arm explicitly requested
            print("=" * 60)
            print("INITIALIZING FRANKA ARM CONTROLLER (MOCK MODE)")
            print("=" * 60)
            print(
                "NOTE: Requires PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python environment variable"
            )
            arm_controller_created = franka_utils.get_controller(
                mock_mode=True, use_visualizer=True
            )
            print("Mock arm controller created with PyBullet visualizer")
            # Try to set the mock arm controller on the sim (may fail if no arm in sim)
            if hasattr(sim, "arm_type") and sim.arm_type is not None:
                sim.set_arm_controller(arm_controller_created, enable_hardware=True)
            else:
                print("Note: No arm in simulation - will use arm controller directly")
            arm_hardware_available = True
        else:
            raise RuntimeError(
                "Wrist motion requested but no arm available. "
                "Use --hardware flag to connect to real arm, "
                "or --mock-arm flag for simulation testing."
            )

    # Get unified arm controller (either from sim or newly created)
    if arm_hardware_available:
        if hasattr(sim, "arm_controller") and sim.arm_controller is not None:
            arm_controller = sim.arm_controller
        elif arm_controller_created is not None:
            arm_controller = arm_controller_created

    # Reset arm to home pose BEFORE opening phase
    if arm_hardware_available and arm_controller is not None:
        print("Resetting arm to home pose before opening phase...")
        reset_success = arm_controller.reset()
        if reset_success:
            print("Arm reset to home pose successfully")
        else:
            print("Warning: Arm reset did not complete successfully")
        # Do NOT start the keepalive thread yet — the arm holds position on
        # its own after reset, and repeatedly commanding joint positions during
        # the opening/closing phases causes the arm to rattle.

    # Opening phase: move fingers outward
    if enable_opening_phase and nominal_states:
        first_state = nominal_states[0]
        if first_state.ndim == 1:
            first_state = first_state.reshape(-1, 1)

        # Phase 1: Open fingers outward very slightly using Jacobian control
        open_fingers_outward(
            planner,
            first_state,
            opening_distance=0.005,
            timestep_delay=timestep_delay,
            num_steps=50,
        )

        # Phase 2: Close to first configuration using Jacobian control
        close_to_first_configuration(
            planner, first_state, timestep_delay=timestep_delay, num_steps=100
        )

    # Start keepalive thread now that the hand is closed and playback is about
    # to begin — this prevents the NUC watchdog from firing during execution.
    if arm_hardware_available and arm_controller is not None:
        arm_controller.start_keepalive(use_impedance=True)

    # Filter out None trajectories and provide diagnostic info
    valid_trajectories = []
    missing_indices = []
    for i, traj in enumerate(debug_trajectories):
        if traj is not None:
            valid_trajectories.append((i, traj))
        else:
            missing_indices.append(i + 1)  # +1 for 1-based transition numbering

    if not valid_trajectories:
        print("No valid debug trajectories found")
        return

    if missing_indices:
        print(f"Warning: Missing debug trajectories for transitions: {missing_indices}")
        print(
            f"  (Only {len(valid_trajectories)} out of {len(debug_trajectories)} transitions have trajectories)"
        )

    print(f"Playing back {len(valid_trajectories)} recorded trajectories...")

    # Capture initial wrist position for motion center
    initial_j5 = 0.0
    initial_j6 = 1.57  # Default home position
    if arm_hardware_available and arm_controller is not None:
        # Get current arm state from hardware via deoxys interface
        try:
            if (
                hasattr(arm_controller, "robot_interface")
                and arm_controller.robot_interface is not None
                and arm_controller.robot_interface.state_buffer_size > 0
            ):
                current_arm_q = np.array(arm_controller.robot_interface.last_q)
                initial_j5 = current_arm_q[4]  # J5 index
                initial_j6 = current_arm_q[5]  # J6 index
                print(
                    f"Wrist motion enabled: initial J5={np.degrees(initial_j5):.1f} deg, J6={np.degrees(initial_j6):.1f} deg"
                )
                print(f"  Pattern: {wrist_motion_type}")
                print(
                    f"  J5: amplitude={np.degrees(wrist_j5_amplitude):.1f} deg, frequency={wrist_j5_frequency} Hz"
                )
                print(
                    f"  J6: amplitude={np.degrees(wrist_j6_amplitude):.1f} deg, frequency={wrist_j6_frequency} Hz"
                )
            else:
                print(
                    "Warning: Arm robot interface not ready, using default wrist position"
                )
        except Exception as e:
            print(f"Warning: Could not get initial arm state: {e}")

    # Global tracking data for multi-step visualization
    import mujoco as mj

    def get_fingertip_positions_from_joints(sim, joint_pos):
        """Compute fingertip positions using FK with given joint positions"""
        original_qpos = sim.data.qpos[sim.finger_joint_q_indices].copy()
        sim.data.qpos[sim.finger_joint_q_indices] = joint_pos
        mj.mj_forward(sim.model, sim.data)
        fingertip_pos = np.zeros((4, 3))
        for i, finger in enumerate(FINGERS):
            if "fingertip-center" in sim.finger_geom_ids[finger]:
                geom_id = sim.finger_geom_ids[finger]["fingertip-center"]
            elif "fingertip" in sim.finger_geom_ids[finger]:
                geom_id = sim.finger_geom_ids[finger]["fingertip"]
            else:
                continue
            fingertip_pos[i] = sim.data.geom_xpos[geom_id].copy()
        sim.data.qpos[sim.finger_joint_q_indices] = original_qpos
        mj.mj_forward(sim.model, sim.data)
        return fingertip_pos

    global_tracking_data = {
        "time": [],
        "desired_fingertip_pos": [],
        "measured_fingertip_pos": [],
        "desired_joint_pos": [],
        "measured_joint_pos": [],
        "fingers_in_contact": [],
        "fingertip_offsets": [],  # Commanded offsets for contact forces
        "gaiting_step": [],  # Which gaiting step (trajectory) we're in
        "phase": [],  # "trajectory" or "transition"
    }
    contact_change_times = []  # Times when contact state changes
    contact_change_info = []  # Info about each contact change
    deferred_plots = []  # Tracking plot data deferred to after playback
    global_time = 0.0

    # Pause-at-angle tracking: track unwrapped yaw from the initial object orientation.
    # We track the previous yaw to unwrap across the +/-180 degree boundary,
    # giving a monotonically increasing (or decreasing) total yaw from start.
    # Compute total planned rotation from nominal states to derive pause interval.
    initial_yaw = None
    prev_yaw = None
    unwrapped_yaw_offset = 0.0  # accumulated unwrap corrections
    pause_thresholds = []  # list of absolute yaw thresholds (radians)
    pause_threshold_idx = 0
    use_open_ended_pause = (
        False  # True for --pause-interval mode (unlimited thresholds)
    )
    open_ended_interval = None

    # Determine pause mode: --pause-interval (open-ended) or --num-stops (finite)
    use_pause = (pause_interval_deg is not None) or (
        num_stops is not None and num_stops > 0
    )

    if use_pause and valid_trajectories:
        # Initialize yaw from first trajectory
        first_traj = valid_trajectories[0][1]
        if isinstance(first_traj, dict) and "starting_state" in first_traj:
            init_qpos = object_surface_gaiting_grid_planner.state_to_qpos(
                first_traj["starting_state"]
            )
            init_quat = init_qpos.flatten()[3:7]  # [w, x, y, z]
            init_rot = R.from_quat(
                [init_quat[1], init_quat[2], init_quat[3], init_quat[0]]
            )
            initial_yaw = init_rot.as_euler("xyz")[2]  # radians
            prev_yaw = initial_yaw

        if pause_interval_deg is not None:
            # Open-ended mode: pause every N degrees, no cap
            use_open_ended_pause = True
            open_ended_interval = np.radians(pause_interval_deg)
            pause_thresholds = [open_ended_interval]  # seed with first threshold
            print(
                f"Pause-at enabled: every {pause_interval_deg:.1f} degrees "
                f"(initial yaw: {np.degrees(initial_yaw):.1f} degrees)"
            )
        elif (
            num_stops > 0
            and nominal_states_for_rotation is not None
            and len(nominal_states_for_rotation) >= 2
        ):
            # Finite mode: compute total rotation and divide into num_stops + 1 segments
            prev_nom_yaw = None
            nom_unwrap_offset = 0.0
            first_nom_yaw = None
            for ns in nominal_states_for_rotation:
                if ns.ndim == 1:
                    ns = ns.reshape(-1, 1)
                ns_qpos = object_surface_gaiting_grid_planner.state_to_qpos(
                    ns
                ).flatten()
                ns_quat = ns_qpos[3:7]
                ns_rot = R.from_quat([ns_quat[1], ns_quat[2], ns_quat[3], ns_quat[0]])
                ns_yaw = ns_rot.as_euler("xyz")[2]
                if first_nom_yaw is None:
                    first_nom_yaw = ns_yaw
                if prev_nom_yaw is not None:
                    d = ns_yaw - prev_nom_yaw
                    if d > np.pi:
                        nom_unwrap_offset -= 2 * np.pi
                    elif d < -np.pi:
                        nom_unwrap_offset += 2 * np.pi
                prev_nom_yaw = ns_yaw
            total_planned_rotation = abs(
                (prev_nom_yaw + nom_unwrap_offset) - first_nom_yaw
            )
            interval = total_planned_rotation / (num_stops + 1)
            pause_thresholds = [interval * (i + 1) for i in range(num_stops)]
            print(
                f"Pause-at enabled: {num_stops} stops over {np.degrees(total_planned_rotation):.1f} degrees "
                f"(every {np.degrees(interval):.1f} degrees, initial yaw: {np.degrees(initial_yaw):.1f} degrees)"
            )

    total_timesteps = 0
    for valid_idx, (orig_idx, trajectory) in enumerate(valid_trajectories):
        # Show which transition this is from the original path
        # Get expected yaw angle from the target state of this transition if nominal_states provided
        if nominal_states and orig_idx + 1 < len(nominal_states):
            target_state = nominal_states[orig_idx + 1]
            if target_state.ndim == 1:
                target_state = target_state.reshape(-1, 1)
            target_qpos = object_surface_gaiting_grid_planner.state_to_qpos(
                target_state
            )
            target_quat = target_qpos.flatten()[3:7]
            # Convert quaternion to yaw angle
            target_rot = R.from_quat(
                [target_quat[1], target_quat[2], target_quat[3], target_quat[0]]
            )
            target_yaw = target_rot.as_euler("xyz", degrees=True)[2]
            print(
                f"\nPlaying back trajectory {valid_idx + 1}/{len(valid_trajectories)} (transition {orig_idx + 1}) - Expected yaw: {target_yaw:.1f}°"
            )
        else:
            print(
                f"\nPlaying back trajectory {valid_idx + 1}/{len(valid_trajectories)} (transition {orig_idx + 1})"
            )

        # Debug trajectory is a dictionary with 'timesteps' containing the data
        if isinstance(trajectory, dict) and "timesteps" in trajectory:
            # Set initial state if available
            if "starting_state" in trajectory:
                starting_state = trajectory["starting_state"]
                qpos = object_surface_gaiting_grid_planner.state_to_qpos(starting_state)
                sim.data.qpos[:] = qpos.flatten()
                # Reset velocities to zero
                sim.data.qvel[:] = 0
                mj.mj_forward(sim.model, sim.data)
                if sim.visualizer is not None:
                    sim.visualizer.visualize(sim.data)

                # Yield GIL at trajectory boundary so keepalive thread can send
                time.sleep(0)

                # Send initial state to hardware if enabled
                if hardware_enabled:
                    joint_positions = qpos.flatten()[sim.finger_joint_q_indices]
                    print("Sending initial state to hardware")
                    # Get initial contact configuration from first timestep if available
                    initial_fingers_in_contact = trajectory["timesteps"][0]["actions"][
                        "FingersInContact"
                    ]
                    for _ in range(int(transition_wait_time / timestep_delay)):
                        # Compute contact forces assuming all 4 fingers are contact
                        fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                            fingers_in_contact=np.ones(4),
                            max_penetration_depth=sim.config["hardware"][
                                "max_penetration_depth"
                            ],
                            external_wrench=None,
                        )  # No external wrench for initial positioning
                        sim.send_joint_positions_to_hardware(
                            joint_positions,
                            # No offsets for initial positioning
                            fingertip_p_desired_offset=fingertip_offsets,
                            fingers_in_contact=np.ones(4),
                        )
                        time.sleep(timestep_delay)
                    for _ in range(int(transition_wait_time / timestep_delay)):
                        fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                            fingers_in_contact=initial_fingers_in_contact,
                            max_penetration_depth=sim.config["hardware"][
                                "max_penetration_depth"
                            ],
                            external_wrench=None,
                        )  # No external wrench for initial positioning
                        sim.send_joint_positions_to_hardware(
                            joint_positions,
                            # No offsets for initial positioning
                            fingertip_p_desired_offset=fingertip_offsets,
                            fingers_in_contact=np.ones(4),
                        )
                        time.sleep(timestep_delay)

                else:
                    time.sleep(timestep_delay)

            # Play through timesteps
            timesteps = trajectory["timesteps"]
            for step_idx in range(0, len(timesteps), playback_stride):
                step_start_time = time.time()
                timestep_data = timesteps[step_idx]
                # Extract observation after step which contains the new state
                if "observation_after" in timestep_data:
                    obs = timestep_data["observation_after"]
                    # Use qpos directly from observation
                    if "qpos" in obs:
                        qpos = obs["qpos"]
                        # Set simulation state directly from qpos
                        sim.data.qpos[:] = qpos.flatten()
                        mj.mj_forward(sim.model, sim.data)

                        # Check if we should pause at this rotation angle
                        if (
                            pause_threshold_idx < len(pause_thresholds)
                            and initial_yaw is not None
                        ):
                            current_quat = qpos.flatten()[3:7]  # [w, x, y, z]
                            current_rot = R.from_quat(
                                [
                                    current_quat[1],
                                    current_quat[2],
                                    current_quat[3],
                                    current_quat[0],
                                ]
                            )
                            current_yaw = current_rot.as_euler("xyz")[2]
                            # Unwrap yaw to handle +/-pi boundary crossings
                            delta = current_yaw - prev_yaw
                            if delta > np.pi:
                                unwrapped_yaw_offset -= 2 * np.pi
                            elif delta < -np.pi:
                                unwrapped_yaw_offset += 2 * np.pi
                            prev_yaw = current_yaw
                            total_yaw_from_start = (
                                current_yaw + unwrapped_yaw_offset
                            ) - initial_yaw
                            threshold = pause_thresholds[pause_threshold_idx]
                            if abs(total_yaw_from_start) >= threshold:
                                print(
                                    f"\n--- PAUSED at {np.degrees(abs(total_yaw_from_start)):.1f} degrees yaw "
                                    f"(stop {pause_threshold_idx + 1}, "
                                    f"threshold: {np.degrees(threshold):.1f} degrees) ---"
                                )
                                input("Press Enter to continue...")
                                print("--- Resuming playback ---\n")
                                pause_threshold_idx += 1
                                # In open-ended mode, append the next threshold
                                if use_open_ended_pause:
                                    pause_thresholds.append(
                                        pause_thresholds[-1] + open_ended_interval
                                    )

                        # Send hardware command if enabled
                        if hardware_enabled:
                            # Extract joint angles for hardware command
                            joint_positions = qpos.flatten()[sim.finger_joint_q_indices]

                            # Compute feedforward wrench from next state in trajectory (quasi-static assumption)
                            external_wrench = np.zeros(6)
                            # if idx + 1 < len(timesteps):
                            #     # Get next timestep data
                            #     next_timestep = timesteps[idx + 1]
                            #     if 'observation_after' in next_timestep and 'qpos' in next_timestep['observation_after']:
                            #         # Extract object state from current and next timesteps
                            #         current_obj_pos = qpos.flatten()[:3]  # Object position
                            #         current_obj_quat = qpos.flatten()[3:7]  # Object quaternion [w,x,y,z]

                            #         next_qpos = next_timestep['observation_after']['qpos'].flatten()
                            #         next_obj_pos = next_qpos[:3]
                            #         next_obj_quat = next_qpos[3:7]

                            #         # Compute position error
                            #         pos_error = (next_obj_pos - current_obj_pos)/(sim.dt*sim.config['sim']['control_hold'])

                            #         # Compute orientation error using quaternion difference
                            #         # q_error = q_next * q_current^(-1)
                            #         current_rot = R.from_quat([current_obj_quat[1], current_obj_quat[2],
                            #                                    current_obj_quat[3], current_obj_quat[0]])  # [x,y,z,w] format
                            #         next_rot = R.from_quat([next_obj_quat[1], next_obj_quat[2],
                            #                                next_obj_quat[3], next_obj_quat[0]])
                            #         rot_error = next_rot * current_rot.inv()
                            #         # Convert to axis-angle to get angular error
                            #         axis_angle = rot_error.as_rotvec()/(sim.dt*sim.config['sim']['control_hold'])

                            #         # Get object mass for gravity compensation
                            #         obj_mass = sim.model.body("object").mass.squeeze()

                            #         # Feedforward gains (tune these based on your system)
                            #         kp_linear = 0.5  # N/m - linear position gain
                            #         kp_angular = 0.5  # Nm/rad - angular position gain

                            #         # Compute feedforward wrench
                            #         external_wrench = np.zeros(6)
                            #         # Linear forces: F = kp * pos_error + mg (gravity compensation)
                            #         external_wrench[:3] = kp_linear * pos_error #+ np.array([0, 0, obj_mass * 9.81])
                            #         # Torques: T = kp * angular_error
                            #         external_wrench[3:] = kp_angular * axis_angle

                            # Compute fingertip penetration offsets for impedance control
                            # This provides grasp force control
                            fingers_in_contact = np.asarray(
                                timestep_data["actions"]["FingersInContact"]
                            )
                            fingertip_offsets = (
                                sim._compute_fingertip_penetration_offsets(
                                    fingers_in_contact=fingers_in_contact,
                                    max_penetration_depth=sim.config["hardware"][
                                        "max_penetration_depth"
                                    ],
                                    external_wrench=external_wrench,
                                )
                            )

                            # Compute arm command with wrist motion if enabled
                            arm_command = None
                            if arm_hardware_available and arm_controller is not None:
                                try:
                                    if (
                                        arm_controller.robot_interface.state_buffer_size
                                        > 0
                                    ):
                                        current_arm_q = np.array(
                                            arm_controller.robot_interface.last_q
                                        )
                                        arm_command = current_arm_q.copy()

                                        # Compute new wrist angles based on elapsed time
                                        j5_target, j6_target = compute_wrist_angles(
                                            elapsed_time=global_time,
                                            initial_j5=initial_j5,
                                            initial_j6=initial_j6,
                                            motion_type=wrist_motion_type,
                                            j5_amplitude=wrist_j5_amplitude,
                                            j6_amplitude=wrist_j6_amplitude,
                                            j5_frequency=wrist_j5_frequency,
                                            j6_frequency=wrist_j6_frequency,
                                            j5_offset=wrist_j5_offset,
                                            j6_offset=wrist_j6_offset,
                                        )

                                        # Override only J5 and J6
                                        arm_command[4] = j5_target
                                        arm_command[5] = j6_target

                                        # Compute wrist orientation for gravity compensation
                                        # based on the TARGET arm position (not current)
                                        (
                                            compute_wrist_orientation_from_arm_joints(
                                                arm_controller, arm_command
                                            )
                                        )
                                except Exception as e:
                                    if total_timesteps % 200 == 0:
                                        print(
                                            f"Warning: Arm command computation failed: {e}"
                                        )

                            # Send hand command to hardware
                            sim.send_joint_positions_to_hardware(
                                joint_positions,
                                fingertip_p_desired_offset=fingertip_offsets,
                                fingers_in_contact=fingers_in_contact,
                            )

                            # Send arm command if wrist motion is enabled
                            # (non-blocking, background thread handles rate limiting)
                            if arm_hardware_available and arm_command is not None:
                                # Use arm controller directly (sim may not have arm)
                                arm_controller.send_joint_positions(
                                    arm_command,
                                    use_impedance=True,
                                )

                            # --- Shared FK computation for all tracking ---
                            # The desired FK was already computed at line 2388
                            # (mj_forward with full qpos from observation).
                            # Read fingertip positions directly from sim.data
                            # instead of calling get_fingertip_positions_from_joints
                            # (which redundantly sets qpos, runs mj_forward, restores).
                            measured_joints_global = sim.get_hardware_joint_positions()

                            # Read desired fingertip world positions (already computed)
                            desired_ft_world = np.zeros((4, 3))
                            for i, finger in enumerate(FINGERS):
                                if "fingertip-center" in sim.finger_geom_ids[finger]:
                                    geom_id = sim.finger_geom_ids[finger][
                                        "fingertip-center"
                                    ]
                                elif "fingertip" in sim.finger_geom_ids[finger]:
                                    geom_id = sim.finger_geom_ids[finger]["fingertip"]
                                else:
                                    continue
                                desired_ft_world[i] = sim.data.geom_xpos[geom_id].copy()

                            # Compute measured fingertip positions (single mj_forward + restore)
                            measured_ft_world = np.zeros((4, 3))
                            if measured_joints_global is not None:
                                saved_qpos = sim.data.qpos[
                                    sim.finger_joint_q_indices
                                ].copy()
                                sim.data.qpos[sim.finger_joint_q_indices] = (
                                    measured_joints_global
                                )
                                mj.mj_forward(sim.model, sim.data)

                                for i, finger in enumerate(FINGERS):
                                    if (
                                        "fingertip-center"
                                        in sim.finger_geom_ids[finger]
                                    ):
                                        geom_id = sim.finger_geom_ids[finger][
                                            "fingertip-center"
                                        ]
                                    elif "fingertip" in sim.finger_geom_ids[finger]:
                                        geom_id = sim.finger_geom_ids[finger][
                                            "fingertip"
                                        ]
                                    else:
                                        continue
                                    measured_ft_world[i] = sim.data.geom_xpos[
                                        geom_id
                                    ].copy()

                                # Also read hand base frame for fingertip tracker
                                hand_base_pos = None
                                hand_base_mat = None
                                for name in [
                                    "hand-base",
                                    "hand-palm",
                                    "hand-root",
                                    "hand-wrist",
                                    "palm",
                                    "hand_base",
                                ]:
                                    try:
                                        body_id = mj.mj_name2id(
                                            sim.model, mj.mjtObj.mjOBJ_BODY, name
                                        )
                                        if body_id >= 0:
                                            hand_base_pos = sim.data.xpos[
                                                body_id
                                            ].copy()
                                            hand_base_mat = (
                                                sim.data.xmat[body_id]
                                                .reshape(3, 3)
                                                .copy()
                                            )
                                            break
                                    except Exception:
                                        continue

                                # Restore original qpos
                                sim.data.qpos[sim.finger_joint_q_indices] = saved_qpos
                                mj.mj_forward(sim.model, sim.data)

                            # Collect global tracking data for multi-step plot
                            if measured_joints_global is not None:
                                global_tracking_data["time"].append(global_time)
                                global_tracking_data["desired_fingertip_pos"].append(
                                    desired_ft_world.copy()
                                )
                                global_tracking_data["measured_fingertip_pos"].append(
                                    measured_ft_world.copy()
                                )
                                global_tracking_data["desired_joint_pos"].append(
                                    joint_positions.copy()
                                )
                                global_tracking_data["measured_joint_pos"].append(
                                    measured_joints_global.copy()
                                )
                                global_tracking_data["fingers_in_contact"].append(
                                    fingers_in_contact.copy()
                                )
                                global_tracking_data["fingertip_offsets"].append(
                                    fingertip_offsets.copy().reshape(4, 3)
                                    if fingertip_offsets is not None
                                    else np.zeros((4, 3))
                                )
                                global_tracking_data["gaiting_step"].append(valid_idx)
                                global_tracking_data["phase"].append("trajectory")
                            global_time += timestep_delay

                            # Collect tracking data if collector is provided
                            if tracking_data_collector is not None:
                                if measured_joints_global is not None:
                                    tracking_data_collector.record_sample(
                                        joint_positions, measured_joints_global
                                    )

                            # Collect detailed fingertip tracking data if tracker is provided
                            # Reuses FK results computed above (no extra mj_forward calls)
                            if (
                                fingertip_tracker is not None
                                and hardware_enabled
                                and measured_joints_global is not None
                                and hand_base_pos is not None
                                and hand_base_mat is not None
                            ):
                                try:
                                    # Transform desired fingertip positions to hand base frame
                                    desired_fingertips = np.zeros((4, 3))
                                    for i in range(4):
                                        if not np.allclose(desired_ft_world[i], 0):
                                            relative_pos = (
                                                desired_ft_world[i] - hand_base_pos
                                            )
                                            desired_fingertips[i] = (
                                                hand_base_mat.T @ relative_pos
                                            )

                                    # Transform measured fingertip positions to hand base frame
                                    actual_fingertips = np.zeros((4, 3))
                                    for i in range(4):
                                        if not np.allclose(measured_ft_world[i], 0):
                                            relative_pos = (
                                                measured_ft_world[i] - hand_base_pos
                                            )
                                            actual_fingertips[i] = (
                                                hand_base_mat.T @ relative_pos
                                            )

                                    # Get motion types if available
                                    hw_state = getattr(
                                        sim, "_last_hardware_response", None
                                    )
                                    motion_types = (
                                        hw_state.motion_types
                                        if hw_state is not None
                                        and hasattr(hw_state, "motion_types")
                                        else np.ones(4)
                                    )

                                    fingertip_tracker.record_sample(
                                        timestep=total_timesteps,
                                        desired_positions=desired_fingertips,
                                        actual_positions=actual_fingertips,
                                        commanded_offsets=(
                                            fingertip_offsets.reshape(4, 3)
                                            if fingertip_offsets is not None
                                            else np.zeros((4, 3))
                                        ),
                                        fingers_in_contact=fingers_in_contact,
                                        desired_joints=joint_positions,
                                        measured_joints=measured_joints_global,
                                        object_pose=(
                                            (qpos.flatten()[:3], qpos.flatten()[3:7])
                                            if "qpos" in obs
                                            else None
                                        ),
                                        motion_types=motion_types,
                                    )
                                except Exception as e:
                                    if total_timesteps % 50 == 0:
                                        print(
                                            f"Warning: Could not collect fingertip tracking data: {e}"
                                        )

                        # Visualize if not headless
                        if sim.visualizer is not None:
                            sim.visualizer.visualize(sim.data)

                        # Sleep for remaining interval (subtract computation time)
                        step_elapsed = time.time() - step_start_time
                        time.sleep(max(0.0, timestep_delay - step_elapsed))
                        total_timesteps += 1
                        if total_timesteps % 50 == 0:
                            object_quat = qpos.flatten()[3:7]
                            # Convert quaternion to Euler angles to get yaw
                            # Quaternion is in [w, x, y, z] format in MuJoCo
                            rot = R.from_quat(
                                [
                                    object_quat[1],
                                    object_quat[2],
                                    object_quat[3],
                                    object_quat[0],
                                ]
                            )
                            euler_angles = rot.as_euler("xyz", degrees=True)
                            yaw_angle = euler_angles[2]  # z-axis rotation
                            print(
                                f"  Timestep {total_timesteps}: Object quat = [{object_quat[0]:.3f}, {object_quat[1]:.3f}, {object_quat[2]:.3f}, {object_quat[3]:.3f}], Yaw = {yaw_angle:.1f}°"
                            )
            if hardware_enabled:
                # Transition to all-impedance control
                print(
                    "Inter-trajectory transition: Setting all fingers_in_contact=np.ones(4)"
                )
                print(
                    f"  Current fingers_in_contact from trajectory: {fingers_in_contact}"
                )
                print(f"  joint_positions: {joint_positions[:4]}...")

                # Record contact change event
                finger_names = ["Index", "Middle", "Ring", "Thumb"]
                moving_finger_indices = np.where(fingers_in_contact == 0)[0]
                moving_finger_name = (
                    ", ".join([finger_names[i] for i in moving_finger_indices])
                    if len(moving_finger_indices) > 0
                    else "None"
                )
                contact_change_times.append(global_time)
                contact_change_info.append(
                    {
                        "gaiting_step": valid_idx,
                        "moving_finger": moving_finger_name,
                        "fingers_in_contact_before": fingers_in_contact.copy(),
                        "fingers_in_contact_after": np.ones(4),
                    }
                )

                for step_idx in range(int(transition_wait_time / timestep_delay)):
                    fingertip_offsets = sim._compute_fingertip_penetration_offsets(
                        fingers_in_contact=fingers_in_contact,
                        max_penetration_depth=sim.config["hardware"][
                            "max_penetration_depth"
                        ],
                        external_wrench=None,
                    )  # No external wrench for initial positioning

                    # Compute arm command and wrist orientation for transitions
                    arm_command = None
                    if arm_hardware_available and arm_controller is not None:
                        try:
                            if arm_controller.robot_interface.state_buffer_size > 0:
                                current_arm_q = np.array(
                                    arm_controller.robot_interface.last_q
                                )
                                arm_command = current_arm_q.copy()
                                j5_target, j6_target = compute_wrist_angles(
                                    elapsed_time=global_time,
                                    initial_j5=initial_j5,
                                    initial_j6=initial_j6,
                                    motion_type=wrist_motion_type,
                                    j5_amplitude=wrist_j5_amplitude,
                                    j6_amplitude=wrist_j6_amplitude,
                                    j5_frequency=wrist_j5_frequency,
                                    j6_frequency=wrist_j6_frequency,
                                    j5_offset=wrist_j5_offset,
                                    j6_offset=wrist_j6_offset,
                                )
                                arm_command[4] = j5_target
                                arm_command[5] = j6_target
                                # Compute wrist orientation for gravity compensation
                                (
                                    compute_wrist_orientation_from_arm_joints(
                                        arm_controller, arm_command
                                    )
                                )
                        except Exception as e:
                            if total_timesteps % 200 == 0:
                                print(f"Warning: Transition arm command failed: {e}")

                    # Send hand command
                    sim.send_joint_positions_to_hardware(
                        joint_positions,
                        fingertip_p_desired_offset=fingertip_offsets,
                        fingers_in_contact=np.ones(4),
                    )

                    # Send arm command if wrist motion is enabled
                    # (non-blocking, background thread handles rate limiting)
                    if arm_hardware_available and arm_command is not None:
                        # Use arm controller directly (sim may not have arm)
                        arm_controller.send_joint_positions(
                            arm_command, use_impedance=True
                        )

                    # Collect global tracking data
                    measured_joints = sim.get_hardware_joint_positions()
                    if measured_joints is not None:
                        desired_ft = get_fingertip_positions_from_joints(
                            sim, joint_positions
                        )
                        measured_ft = get_fingertip_positions_from_joints(
                            sim, measured_joints
                        )
                        global_tracking_data["time"].append(global_time)
                        global_tracking_data["desired_fingertip_pos"].append(
                            desired_ft.copy()
                        )
                        global_tracking_data["measured_fingertip_pos"].append(
                            measured_ft.copy()
                        )
                        global_tracking_data["desired_joint_pos"].append(
                            joint_positions.copy()
                        )
                        global_tracking_data["measured_joint_pos"].append(
                            measured_joints.copy()
                        )
                        global_tracking_data["fingers_in_contact"].append(
                            np.ones(4)
                        )  # All in contact during transition
                        global_tracking_data["fingertip_offsets"].append(
                            fingertip_offsets.copy().reshape(4, 3)
                            if fingertip_offsets is not None
                            else np.zeros((4, 3))
                        )
                        global_tracking_data["gaiting_step"].append(valid_idx)
                        global_tracking_data["phase"].append("transition")
                    global_time += timestep_delay

                    time.sleep(timestep_delay)

        else:
            print(
                f"  Warning: Unexpected trajectory format for trajectory {valid_idx + 1}"
            )

        # Snapshot tracking data every 5 gaiting steps for deferred plotting
        if (
            hardware_enabled
            and (valid_idx + 1) % 5 == 0
            and len(global_tracking_data["time"]) > 0
        ):
            if args.enable_tracking_plots:
                deferred_plots.append(
                    {
                        "plot_num": (valid_idx + 1) // 5,
                        "valid_idx": valid_idx,
                        "time": list(global_tracking_data["time"]),
                        "desired_fingertip_pos": list(
                            global_tracking_data["desired_fingertip_pos"]
                        ),
                        "measured_fingertip_pos": list(
                            global_tracking_data["measured_fingertip_pos"]
                        ),
                        "fingertip_offsets": list(
                            global_tracking_data["fingertip_offsets"]
                        ),
                        "fingers_in_contact": list(
                            global_tracking_data["fingers_in_contact"]
                        ),
                        "contact_change_times": list(contact_change_times),
                        "contact_change_info": list(contact_change_info),
                    }
                )

            # Reset tracking data for next batch
            global_tracking_data = {
                "time": [],
                "desired_fingertip_pos": [],
                "measured_fingertip_pos": [],
                "desired_joint_pos": [],
                "measured_joint_pos": [],
                "fingers_in_contact": [],
                "fingertip_offsets": [],
                "gaiting_step": [],
                "phase": [],
            }
            contact_change_times = []
            contact_change_info = []

    # Stop keepalive thread when playback is done
    if arm_hardware_available and arm_controller is not None:
        arm_controller.stop_keepalive()

    print(
        f"\n Playback completed: {total_timesteps} total timesteps from {len(valid_trajectories)} trajectories"
    )

    # Generate deferred tracking plots (after playback to avoid GIL stalls)
    if deferred_plots:
        print(f"\nGenerating {len(deferred_plots)} deferred tracking plots...")
        import matplotlib.pyplot as plt

        finger_names = ["Index", "Middle", "Ring", "Thumb"]
        colors = ["r", "g", "b", "orange"]

        for job in deferred_plots:
            time_arr = np.array(job["time"])
            desired_pos = np.array(job["desired_fingertip_pos"])
            measured_pos = np.array(job["measured_fingertip_pos"])
            fingertip_offsets_arr = np.array(job["fingertip_offsets"])
            fingers_in_contact_arr = np.array(job["fingers_in_contact"])

            error_magnitudes = np.linalg.norm(measured_pos - desired_pos, axis=2)
            commanded_pos = desired_pos + fingertip_offsets_arr
            error_with_offset = np.linalg.norm(measured_pos - commanded_pos, axis=2)

            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

            for i, (name, color) in enumerate(zip(finger_names, colors)):
                ax1.plot(
                    time_arr,
                    error_magnitudes[:, i] * 1000,
                    label=name,
                    color=color,
                    linewidth=1.5,
                )
            for t, _ in zip(job["contact_change_times"], job["contact_change_info"]):
                ax1.axvline(x=t, color="k", linestyle="--", linewidth=2)
            ax1.set_ylabel("Error (mm)")
            ax1.set_title(
                f"Tracking Error (desired from FK) - Steps {job['valid_idx'] - 3} to {job['valid_idx'] + 1}"
            )
            ax1.legend(loc="upper right")
            ax1.grid(True, alpha=0.3)

            for i, (name, color) in enumerate(zip(finger_names, colors)):
                ax2.plot(
                    time_arr,
                    error_with_offset[:, i] * 1000,
                    label=name,
                    color=color,
                    linewidth=1.5,
                )
            for t, _ in zip(job["contact_change_times"], job["contact_change_info"]):
                ax2.axvline(x=t, color="k", linestyle="--", linewidth=2)
            ax2.set_ylabel("Error (mm)")
            ax2.set_title(
                "Tracking Error (commanded = FK + fingertip offset for contact force)"
            )
            ax2.legend(loc="upper right")
            ax2.grid(True, alpha=0.3)

            for i, (name, color) in enumerate(zip(finger_names, colors)):
                contact_state = fingers_in_contact_arr[:, i]
                ax3.fill_between(
                    time_arr,
                    i,
                    i + contact_state * 0.8,
                    alpha=0.5,
                    color=color,
                    label=name,
                )
            for t, _ in zip(job["contact_change_times"], job["contact_change_info"]):
                ax3.axvline(x=t, color="k", linestyle="--", linewidth=2)
            ax3.set_xlabel("Time (s)")
            ax3.set_ylabel("Finger")
            ax3.set_yticks([0.4, 1.4, 2.4, 3.4])
            ax3.set_yticklabels(finger_names)
            ax3.set_title("Contact State (filled = in contact, gap = NOT in contact)")
            ax3.set_ylim(-0.2, 4.2)
            ax3.grid(True, alpha=0.3, axis="x")

            plt.tight_layout()
            plot_filename = f"tracking_error_{job['plot_num']}.png"
            plt.savefig(plot_filename, dpi=150)
            print(f"Saved {plot_filename}")
            plt.close(fig)


def simulate_with_data_collection(
    planner,
    actions,
    local_controllers,
    tracking_collector,
    node_nominal_states,
    next_removable_fingers,
    debug_trajectories=None,
):
    """Execute simulation while collecting tracking data for hardware mode"""

    # Get access to the underlying simulation environment
    # Handle gymnasium wrappers like OrderEnforcing
    env = planner.main_env
    sim = None

    # Try to find the sim object through potential wrappers
    if hasattr(env, "sim"):
        sim = env.sim
    elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
        sim = env.unwrapped.sim
    elif hasattr(env, "env") and hasattr(env.env, "sim"):
        sim = env.env.sim
    else:
        print("Warning: Could not find sim object, using normal execution")
        planner.simulate_from_node_sequence(
            actions,
            local_controllers,
            node_nominal_states,
            next_removable_fingers,
            no_termination=True,
            debug_trajectories=debug_trajectories,
        )
        return

    # Check if hardware is available for data collection
    if not (
        hasattr(sim, "hardware_enabled")
        and sim.hardware_enabled
        and hasattr(sim, "hardware_connected")
        and sim.hardware_connected
    ):
        print(
            "Warning: Hardware not available for data collection, using normal execution"
        )
        planner.simulate_from_node_sequence(
            actions,
            local_controllers,
            node_nominal_states,
            next_removable_fingers,
            no_termination=True,
            debug_trajectories=debug_trajectories,
        )
        return

    print("Executing with joint tracking data collection...")

    # Execute the normal simulation but collect tracking data during steps
    original_step = sim.step

    def step_with_data_collection(*args, **kwargs):
        # Execute the normal step
        result = original_step(*args, **kwargs)

        # Collect tracking data after the step
        try:
            # Get commanded positions (from simulation)
            commanded_joints = sim.data.qpos[sim.finger_joint_q_indices].copy()
            # Get measured positions (from hardware)
            measured_joints = sim.get_hardware_joint_positions()
            if measured_joints is not None:
                tracking_collector.record_sample(commanded_joints, measured_joints)
        except Exception as e:
            print(f"Warning: Error collecting tracking data: {e}")

        return result

    # Temporarily replace the step function
    sim.step = step_with_data_collection

    try:
        # Execute normal simulation with data collection
        planner.simulate_from_node_sequence(
            actions,
            local_controllers,
            node_nominal_states,
            next_removable_fingers,
            no_termination=True,
            debug_trajectories=debug_trajectories,
        )
    finally:
        # Restore original step function
        sim.step = original_step

    print(f"✓ Collected {tracking_collector.get_sample_count()} tracking data samples")


def main(args):
    try:
        grid_data = load_grid_results(args.grid_path)
        print(f"✓ Loaded grid results from: {args.grid_path}")
        print(f"  - Number of nodes explored: {grid_data['num_nodes']}")
        print(f"  - Best rotation achieved: {grid_data['best_rotation']:.1f}°")
        print(f"  - Best path length: {len(grid_data['best_path'])}")
    except Exception as e:
        print(f"✗ Error loading grid results: {e}")
        return False

    # CBF evaluation mode - analyze stored trajectories without launching simulation
    if args.evaluate_cbf:
        if args.vis_deepest:
            selected_path = find_deepest_path_with_most_rotation(grid_data)
        else:
            selected_path = grid_data["best_path"]

        if not selected_path:
            print("No valid path found in grid results")
            return False

        if args.depth_limit > 0 and args.depth_limit < len(selected_path):
            selected_path = selected_path[: args.depth_limit + 1]

        all_nodes = grid_data.get("all_nodes", None)
        (
            _actions,
            _local_controllers,
            _nominal_states,
            _next_removable_fingers,
            debug_trajectories,
        ) = reconstruct_actions_from_grid_path(selected_path, all_nodes)

        if not debug_trajectories or not any(t is not None for t in debug_trajectories):
            print("Error: No debug trajectories found in grid data")
            print("  The grid must be generated with --store_debug_trajectories flag")
            return False

        evaluate_cbf_from_debug_trajectories(
            debug_trajectories,
            plot_dir=args.plot_dir,
            dpi=args.plot_dpi,
        )
        return True

    # Initialize the simulation
    render_mode = "human" if not args.headless else None

    # Parse hand side from grid path
    hand_side = parse_hand_from_grid_path(args.grid_path)
    print(f"✓ Detected hand side: {hand_side} from grid path")

    try:
        # Load policy config from saved grid data if available, otherwise load from file
        if "policy_config" in grid_data:
            policy_config = grid_data["policy_config"]
            print("✓ Using saved policy_config from grid data")
        else:
            policy_config = finger_lift_and_drop_policy.get_config(
                args.object, hand_side, use_arm=False
            )
            print("✓ Loaded policy_config from file (no saved config in grid data)")

        planner_config = object_surface_gaiting_grid_planner.get_config()

        # Apply any saved planner config from the grid data
        if "planner_config" in grid_data:
            planner_config.update(grid_data["planner_config"])

        print(f"✓ Loaded configuration for object: {args.object} with {hand_side} hand")
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        return False

    # Check for incompatible options
    if args.vis_nodes_only and args.hardware:
        print("✗ Error: --vis-nodes-only and --hardware modes are incompatible")
        print("  Node-only visualization mode cannot be used with hardware mode")
        return False

    if args.playback_recorded_states and args.vis_nodes_only:
        print(
            "✗ Error: --playback-recorded-states and --vis-nodes-only are incompatible"
        )
        print("  Please choose one visualization mode")
        return False

    # Handle wrist orientation override
    wrist_orientation_override = None
    if args.wrist_orientation_override != "none":
        # Import Rotation for matrix to quaternion conversion
        from scipy.spatial.transform import Rotation

        if args.wrist_orientation_override == "fingers_up":
            # Fingers Up (Palm Vertical) - Identity rotation
            # Fingers point upward (+Z), palm faces sideways (+X)
            # This is the Allegro hand's native coordinate system
            rotation_matrix = np.eye(3)
            wrist_orientation_override = Rotation.from_matrix(
                rotation_matrix
            ).as_quat()  # [x, y, z, w] in scipy
            # Convert to [w, x, y, z] format
            wrist_orientation_override = np.array(
                [
                    wrist_orientation_override[3],
                    wrist_orientation_override[0],
                    wrist_orientation_override[1],
                    wrist_orientation_override[2],
                ]
            )
            print("✓ Using 'fingers_up' orientation (palm vertical, fingers up)")
            print("  Gravity in hand frame: [0, 0, -9.8] m/s²")
            print(f"  Quaternion [w,x,y,z]: {wrist_orientation_override}")

        elif args.wrist_orientation_override == "fingers_down":
            # Fingers Down (Palm Vertical) - 180° rotation around X
            # Fingers point downward (-Z), palm faces opposite sideways (-X)
            angle = np.pi  # 180 degrees
            c, s = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            wrist_orientation_override = Rotation.from_matrix(rotation_matrix).as_quat()
            # Convert to [w, x, y, z] format
            wrist_orientation_override = np.array(
                [
                    wrist_orientation_override[3],
                    wrist_orientation_override[0],
                    wrist_orientation_override[1],
                    wrist_orientation_override[2],
                ]
            )
            print("✓ Using 'fingers_down' orientation (palm vertical, fingers down)")
            print("  Gravity in hand frame: [0, 0, +9.8] m/s²")
            print(f"  Quaternion [w,x,y,z]: {wrist_orientation_override}")

        elif args.wrist_orientation_override == "palm_down":
            # Fingers Forward (Palm Down) - 90° rotation around Y
            # Fingers point forward (horizontal), palm faces down
            angle = np.pi / 2  # 90 degrees
            c, s = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            wrist_orientation_override = Rotation.from_matrix(rotation_matrix).as_quat()
            # Convert to [w, x, y, z] format
            wrist_orientation_override = np.array(
                [
                    wrist_orientation_override[3],
                    wrist_orientation_override[0],
                    wrist_orientation_override[1],
                    wrist_orientation_override[2],
                ]
            )
            print("✓ Using 'palm_down' orientation (fingers forward, palm down)")
            print("  Gravity in hand frame: [-9.8, 0, 0] m/s²")
            print(f"  Quaternion [w,x,y,z]: {wrist_orientation_override}")

        elif args.wrist_orientation_override == "palm_up":
            # Fingers Forward (Palm Up) - -90° rotation around Y
            # Fingers point forward (horizontal), palm faces up
            angle = -np.pi / 2  # -90 degrees
            c, s = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            wrist_orientation_override = Rotation.from_matrix(rotation_matrix).as_quat()
            # Convert to [w, x, y, z] format
            wrist_orientation_override = np.array(
                [
                    wrist_orientation_override[3],
                    wrist_orientation_override[0],
                    wrist_orientation_override[1],
                    wrist_orientation_override[2],
                ]
            )
            print("✓ Using 'palm_up' orientation (fingers forward, palm up)")
            print("  Gravity in hand frame: [+9.8, 0, 0] m/s²")
            print(f"  Quaternion [w,x,y,z]: {wrist_orientation_override}")

        elif args.wrist_orientation_override == "custom":
            if args.wrist_quat is None:
                print(
                    "✗ Error: --wrist-quat must be specified when using --wrist-orientation-override custom"
                )
                return False
            wrist_orientation_override = np.array(args.wrist_quat)
            # Normalize quaternion
            wrist_orientation_override = wrist_orientation_override / np.linalg.norm(
                wrist_orientation_override
            )
            print("✓ Using custom wrist orientation for gravity compensation")
            print(f"  Quaternion [w,x,y,z]: {wrist_orientation_override}")

        # Add to policy config for hardware to use
        if "hardware" not in policy_config:
            policy_config["hardware"] = {}
        policy_config["hardware"]["wrist_orientation_override"] = (
            wrist_orientation_override.tolist()
        )

    # Enable hardware mode if requested
    if args.hardware:
        print("=" * 60)
        print("HARDWARE MODE ENABLED")
        print("=" * 60)
        print(f"ZMQ Server Address: {args.zmq_address}")
        if wrist_orientation_override is not None:
            print(f"Wrist Orientation Override: {args.wrist_orientation_override}")
        print("WARNING: This will command the physical Allegro hand!")
        print("Ensure the hardware is properly connected and initialized.")
        print("=" * 60)

        # Enable hardware in the loaded configuration
        try:
            if "hardware" not in policy_config:
                policy_config["hardware"] = {}

            policy_config["hardware"]["enabled"] = True
            policy_config["hardware"]["zmq_address"] = args.zmq_address
            policy_config["hardware"]["sync_simulation_with_hardware"] = True
            policy_config["hardware"]["hardware_timeout_ms"] = 1000

            # Reload control_gains from current config file (not from saved grid data)
            # This allows tuning gains without regenerating the grid
            current_config_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "systems",
                "configs",
                "mujoco_manip_allegro_default.json",
            )
            if os.path.exists(current_config_path):
                with open(current_config_path, "r") as f:
                    current_config = json.load(f)
                if (
                    "hardware" in current_config
                    and "control_gains" in current_config["hardware"]
                ):
                    policy_config["hardware"]["control_gains"] = current_config[
                        "hardware"
                    ]["control_gains"]
                    print(f"Reloaded control_gains from {current_config_path}")
                    print(
                        f"  fingertip_impedance_normal_kp: {policy_config['hardware']['control_gains'].get('fingertip_impedance_normal_kp')}"
                    )
                    print(
                        f"  fingertip_impedance_tangential_kp: {policy_config['hardware']['control_gains'].get('fingertip_impedance_tangential_kp')}"
                    )

            print(f"Hardware config set: {policy_config['hardware']}")

            # Give user a moment to read the warning
            print("Starting in 3 seconds...")
            time.sleep(3)
        except Exception as e:
            print(f"✗ Error configuring hardware: {e}")
            return False
    else:
        if args.vis_nodes_only:
            print(
                "Node-only visualization mode - states will be displayed without path simulation"
            )
        else:
            print("Simulation-only mode - no hardware will be commanded")
        # Ensure hardware is disabled
        if "hardware" in policy_config:
            policy_config["hardware"]["enabled"] = False
            policy_config["hardware"]["sync_simulation_with_hardware"] = False

    try:
        planner = object_surface_gaiting_grid_planner.ObjectSurfaceGaitingGridPlanner(
            planner_config=planner_config,
            policy_config=policy_config,
            render_mode=render_mode,
            compare_debug_trajectories=args.compare_debug_trajectories,
        )
        print("✓ Planner initialized successfully")

        # Initialize tracking data collector for hardware mode
        tracking_data_collector = None
        if args.hardware:
            tracking_data_collector = JointTrackingDataCollector()
            print("✓ Initialized joint tracking data collector")

            # Check if hardware was actually enabled in the simulation
            # Handle gymnasium wrappers like OrderEnforcing
            sim = None
            if hasattr(planner, "env"):
                env = planner.main_env
                if hasattr(env, "sim"):
                    sim = env.sim
                elif hasattr(env, "unwrapped") and hasattr(env.unwrapped, "sim"):
                    sim = env.unwrapped.sim
                elif hasattr(env, "env") and hasattr(env.env, "sim"):
                    sim = env.env.sim

            if sim is not None:
                hw_enabled = getattr(sim, "hardware_enabled", False)
                hw_connected = getattr(sim, "hardware_connected", False)
                print(
                    f"Hardware status - Enabled: {hw_enabled}, Connected: {hw_connected}"
                )
            else:
                print("Warning: Could not access sim object for hardware status check")

    except Exception as e:
        print(f"✗ Error initializing planner: {e}")
        if args.hardware:
            print("This might be due to hardware connection issues.")
            print(
                "Try running without --hardware flag first to test simulation-only mode."
            )
        return False

    # Extract the path to visualize based on options
    if args.vis_deepest:
        print("=" * 60)
        print("DEEPEST NODE SELECTION")
        print("=" * 60)
        selected_path = find_deepest_path_with_most_rotation(grid_data)
        print("=" * 60)
    else:
        selected_path = grid_data["best_path"]

    if not selected_path:
        print("✗ No valid path found in grid results")
        return False

    # Visualize either the selected path or a specific depth
    if args.depth_limit > 0 and args.depth_limit < len(selected_path):
        # Truncate path to depth limit
        # +1 to include the node at depth_limit
        vis_path = selected_path[: args.depth_limit + 1]
        print(
            f"Limiting visualization to depth {args.depth_limit} (path length: {len(vis_path)})"
        )
    else:
        vis_path = selected_path
        if args.vis_deepest:
            print(
                f"Visualizing deepest path with most rotation (length: {len(vis_path)})"
            )
        else:
            print(f"Visualizing complete best path (length: {len(vis_path)})")

    try:
        # Get all_nodes for debug trajectory extraction
        all_nodes = grid_data.get("all_nodes", None)
        (
            actions,
            local_controllers,
            nominal_states,
            next_removable_fingers,
            debug_trajectories,
        ) = reconstruct_actions_from_grid_path(vis_path, all_nodes)

        print(
            "Fingers to be moved: ",
            [controller()[1].name for controller in local_controllers],
        )
        print(f"Extracted {len(actions)} actions from grid path")
        print(f"Extracted {len(nominal_states)} nominal states from path nodes")
        print(
            f"Extracted {len(next_removable_fingers)} next removable fingers from path nodes"
        )

        if args.compare_debug_trajectories:
            debug_count = sum(1 for dt in debug_trajectories if dt is not None)
            if debug_count > 0:
                print(f"Found {debug_count} debug trajectories for comparison")
            else:
                print(
                    "WARNING: No debug trajectories found in grid. Was it generated with --store_debug_trajectories?"
                )

    except Exception as e:
        print(f"✗ Error extracting actions from grid path: {e}")
        return False
    # Get root and target states for rotation calculation
    root_state = nominal_states[0]
    target_state = nominal_states[-1]

    # Calculate rotation progress for the visualized path
    # Ensure states are properly shaped
    if root_state.ndim == 1:
        root_state = root_state.reshape(-1, 1)
    if target_state.ndim == 1:
        target_state = target_state.reshape(-1, 1)

    root_quat = object_surface_gaiting_grid_planner.state_to_qpos(root_state).flatten()[
        3:7
    ]
    target_quat = object_surface_gaiting_grid_planner.state_to_qpos(
        target_state
    ).flatten()[3:7]
    rotation_rad = quat_geodesic_distance(root_quat, target_quat)
    print(
        f"Path rotation: {np.degrees(rotation_rad):.1f}° ({rotation_rad:.4f} radians)"
    )

    try:
        # Check if we should playback recorded states directly
        if args.playback_recorded_states:
            if args.hardware:
                print("Recorded state playback mode enabled WITH HARDWARE")
                print("Joint angles from recorded states will be sent to hardware")
                print("Grasp force impedance control will be computed and applied")
            else:
                print("Recorded state playback mode enabled")

            # Check if debug trajectories are available
            if not debug_trajectories or not any(
                t is not None for t in debug_trajectories
            ):
                print("✗ Error: No debug trajectories found in grid data")
                print(
                    "  The grid must be generated with --store_debug_trajectories flag"
                )
                print("  to enable recorded state playback")
                return False

            # Create fingertip tracker for hardware mode
            fingertip_tracker = None
            if args.hardware:
                fingertip_tracker = FingertipTracker()
                fingertip_tracker.start_tracking()

            # Flip wrist oscillation direction for clockwise rotation
            rotation_direction = grid_data["planner_config"][
                "target_rotation_direction"
            ]
            wrist_direction_sign = -1.0 if rotation_direction == "clockwise" else 1.0
            print(
                f"Wrist oscillation sign: {wrist_direction_sign} ({rotation_direction})"
            )

            # Playback recorded trajectories directly
            playback_recorded_trajectories(
                planner,
                debug_trajectories,
                nominal_states,
                args.timestep_delay,
                tracking_data_collector=(
                    tracking_data_collector if args.hardware else None
                ),
                transition_wait_time=0.01,
                fingertip_tracker=fingertip_tracker,
                enable_opening_phase=args.enable_opening_phase,
                enable_wrist_motion=args.enable_wrist_motion,
                wrist_motion_type=args.wrist_motion_type,
                wrist_j5_amplitude=wrist_direction_sign * args.wrist_j5_amplitude,
                wrist_j6_amplitude=wrist_direction_sign * args.wrist_j6_amplitude,
                wrist_j5_frequency=args.wrist_j5_frequency,
                wrist_j6_frequency=args.wrist_j6_frequency,
                wrist_j5_offset=args.wrist_j5_offset,
                wrist_j6_offset=args.wrist_j6_offset,
                mock_arm=args.mock_arm,
                playback_stride=args.playback_stride,
                num_stops=args.num_stops,
                pause_interval_deg=args.pause_interval,
                nominal_states_for_rotation=nominal_states,
            )

            # Analyze and plot fingertip tracking results if available
            if (
                fingertip_tracker is not None
                and len(fingertip_tracker.tracking_data) > 0
            ):
                print("\n" + "=" * 50)
                print("FINGERTIP TRACKING ANALYSIS")
                print("=" * 50)

                # Analyze tracking data
                stats = fingertip_tracker.analyze_tracking()

                # Print summary statistics
                print("\nTracking Summary:")
                print(f"  Duration: {stats['duration']:.2f} seconds")
                print(f"  Samples collected: {stats['n_samples']}")
                print("\nFingertip Position Errors:")
                print(
                    f"  Overall mean: {stats['fingertip_errors']['overall_mean'] * 1000:.2f} mm"
                )
                print(
                    f"  Overall max:  {stats['fingertip_errors']['overall_max'] * 1000:.2f} mm"
                )
                print(
                    f"  Overall RMS:  {stats['fingertip_errors']['overall_rms'] * 1000:.2f} mm"
                )

                print("\nPer-finger mean errors (mm):")
                finger_names = ["Index", "Middle", "Ring", "Thumb"]
                for finger in range(4):
                    mean_err = (
                        stats["fingertip_errors"]["mean_per_finger"][finger] * 1000
                    )
                    max_err = stats["fingertip_errors"]["max_per_finger"][finger] * 1000
                    contact_freq = (
                        stats["contact_analysis"]["contact_frequency"][finger] * 100
                    )
                    print(
                        f"  {finger_names[finger]:6s}: mean={mean_err:.2f}mm, max={max_err:.2f}mm, contact={contact_freq:.1f}%"
                    )

                # Create and save plots
                plot_dir = (
                    args.plot_dir if args.plot_dir else "fingertip_tracking_plots"
                )
                fingertip_tracker.create_plots(save_dir=plot_dir, dpi=args.plot_dpi)

        # Check if we should only visualize node states
        elif args.vis_nodes_only:
            print("Node-only visualization mode enabled")

            # Visualize nodes without simulation
            visualize_nodes_only(planner, vis_path, hold_time=args.hold_time)

        else:
            print(f"Starting execution of {len(actions)} actions...")

            # Print object rotation and tilt for each node in the path
            print("\nObject orientation at each node:")
            for i, node_info in enumerate(vis_path):
                state = node_info["state"]
                depth = node_info.get("depth", i)
                finger_moved = node_info.get("finger_moved", "None")

                # Get object quaternion and calculate rotation/tilt
                qpos = object_surface_gaiting_grid_planner.state_to_qpos(state)
                object_quat = qpos.flatten()[3:7]

                # Calculate tilt angle (deviation from upright)
                # scipy expects quaternion in xyzw order, MuJoCo uses wxyz
                quat_xyzw = np.array(
                    [object_quat[1], object_quat[2], object_quat[3], object_quat[0]]
                )
                rotation = R.from_quat(quat_xyzw)
                rot_matrix = rotation.as_matrix()
                # Third column is z-axis in world frame
                z_axis = rot_matrix[:, 2]

                # Tilt is angle between object z-axis and world z-axis
                tilt_angle = np.arccos(np.clip(z_axis[2], -1.0, 1.0))
                tilt_degrees = np.degrees(tilt_angle)

                # Calculate rotation around z-axis (yaw)
                # First column is x-axis in world frame
                x_axis = rot_matrix[:, 0]
                yaw_angle = np.arctan2(x_axis[1], x_axis[0])
                yaw_degrees = np.degrees(yaw_angle)

                print(
                    f"  Node {i}/{len(vis_path) - 1} - Depth: {depth}, Finger: {finger_moved}"
                )
                print(
                    f"    Rotation (yaw): {yaw_degrees:.1f}°, Tilt: {tilt_degrees:.1f}°"
                )
            print()

            # Execute with or without data collection based on hardware mode
            if args.hardware and tracking_data_collector is not None:
                simulate_with_data_collection(
                    planner,
                    actions,
                    local_controllers,
                    tracking_data_collector,
                    nominal_states,
                    next_removable_fingers,
                    debug_trajectories if args.compare_debug_trajectories else None,
                )
            else:
                planner.simulate_from_node_sequence(
                    actions,
                    local_controllers,
                    nominal_states,
                    next_removable_fingers,
                    no_termination=True,  # Prevent early termination during playback
                    debug_trajectories=(
                        debug_trajectories if args.compare_debug_trajectories else None
                    ),
                )

        print("✓ Execution completed successfully")

        # Generate tracking plots if hardware data was collected
        if (
            args.hardware
            and tracking_data_collector is not None
            and tracking_data_collector.get_sample_count() > 0
        ):
            print("\n" + "=" * 60)
            print("GENERATING JOINT TRACKING PLOTS")
            print("=" * 60)

            # Define joint names for the Allegro hand
            joint_names = [
                "Index MCP",
                "Index PIP",
                "Index DIP",
                "Index Tip",
                "Middle MCP",
                "Middle PIP",
                "Middle DIP",
                "Middle Tip",
                "Ring MCP",
                "Ring PIP",
                "Ring DIP",
                "Ring Tip",
                "Thumb MCP",
                "Thumb PIP",
                "Thumb DIP",
                "Thumb Tip",
            ]

            # Get tracking data
            tracking_data = tracking_data_collector.get_data_arrays()

            # Create plots
            saved_plots = create_joint_tracking_plots(
                tracking_data, joint_names, args.plot_dir, args.plot_dpi
            )

            if saved_plots:
                print(f"✓ Generated {len(saved_plots)} tracking plots:")
                for plot_path in saved_plots:
                    print(f"  - {plot_path}")
                print(
                    f"✓ Plots saved at {args.plot_dpi} DPI in '{args.plot_dir}/' directory"
                )

                # Print tracking statistics
                if tracking_data is not None:
                    tracking_error = tracking_data["tracking_error"]
                    overall_rmse = np.sqrt(np.mean(tracking_error**2))
                    max_error = np.max(np.abs(tracking_error))
                    mean_abs_error = np.mean(np.abs(tracking_error))

                    print("✓ Tracking Performance Summary:")
                    print(
                        f"  - Overall RMSE: {overall_rmse:.4f} rad ({np.degrees(overall_rmse):.2f}°)"
                    )
                    print(
                        f"  - Maximum Error: {max_error:.4f} rad ({np.degrees(max_error):.2f}°)"
                    )
                    print(
                        f"  - Mean Absolute Error: {mean_abs_error:.4f} rad ({np.degrees(mean_abs_error):.2f}°)"
                    )
                    print(f"  - Samples Collected: {len(tracking_data['time'])}")
            else:
                print("⚠ No tracking plots were generated")

        # Print summary
        if args.hardware:
            print("\n" + "=" * 60)
            print("HARDWARE PLAYBACK COMPLETED")
            print("=" * 60)
            print("The grid plan has been executed on both simulation and hardware.")
            if (
                tracking_data_collector is not None
                and tracking_data_collector.get_sample_count() > 0
            ):
                print("Joint tracking plots have been generated for analysis.")
            print("Hardware connection will be closed automatically.")
            print("=" * 60)
        else:
            print("\n✓ Simulation playback completed successfully")

        return True

    except Exception as e:
        print(f"✗ Error during execution: {e}")
        if args.hardware:
            print("Hardware connection will be closed automatically on error.")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Playback grid search planning results for dexterous hand manipulation."
    )
    parser.add_argument(
        "--grid_path",
        type=str,
        required=True,
        help="Path to the grid search save file. Hand side (left/right) will be parsed from filename.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run the simulation in headless mode.",
    )
    parser.add_argument(
        "--object",
        type=str,
        default="002_master_chef_can",
        help="Object to use for the simulation.",
    )
    parser.add_argument(
        "--depth-limit",
        type=int,
        default=0,
        help="Limit the depth of the path to visualize (0 = no limit).",
    )
    parser.add_argument(
        "--vis-deepest",
        action="store_true",
        default=False,
        help="Visualize the deepest node (most finger gaiting steps) with the most rotation in the desired direction, instead of the best path by rotation.",
    )
    parser.add_argument(
        "--vis-nodes-only",
        action="store_true",
        default=False,
        help="Visualize only the states at each node without simulating the full path transitions.",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        default=False,
        help="Enable hardware mode to command physical Allegro hand along with simulation.",
    )
    parser.add_argument(
        "--zmq-address",
        type=str,
        default="tcp://localhost:5556",
        help="ZMQ server address for hardware communication (default: tcp://localhost:5556).",
    )
    parser.add_argument(
        "--plot-dpi",
        type=int,
        default=300,
        help="DPI for saved tracking error plots (default: 300).",
    )
    parser.add_argument(
        "--plot-dir",
        type=str,
        default="hardware_tracking_plots",
        help="Directory to save tracking error plots (default: hardware_tracking_plots).",
    )
    parser.add_argument(
        "--hold-time",
        type=float,
        default=2.0,
        help="Hold time in seconds for each node when using --vis-nodes-only (default: 2.0).",
    )
    parser.add_argument(
        "--compare-debug-trajectories",
        action="store_true",
        default=False,
        help="Compare stored debug trajectories from planning with current playback simulation. "
        "Requires that the grid was generated with --store_debug_trajectories enabled. "
        "Will print detailed comparisons of states, observations, and actions at each timestep.",
    )
    parser.add_argument(
        "--playback-recorded-states",
        action="store_true",
        default=False,
        help="Playback the exact states recorded during planning without rerunning PBDS. "
        "This directly sets qpos/qvel from the stored debug trajectories instead of "
        "re-simulating with the PBDS controller. Requires that the grid was generated "
        "with --store_debug_trajectories enabled. Cannot be used with --hardware mode.",
    )
    parser.add_argument(
        "--timestep-delay",
        type=float,
        default=0.005,
        help="Delay in seconds between timesteps when using --playback-recorded-states (default: 0.005 for 200Hz).",
    )
    parser.add_argument(
        "--wrist-orientation-override",
        type=str,
        choices=[
            "none",
            "fingers_up",
            "fingers_down",
            "palm_down",
            "palm_up",
            "custom",
        ],
        default="palm_down",
        help="Override the wrist orientation for gravity compensation. "
        "'fingers_up': Fingers point up (+Z), palm faces sideways (+X) - vertical palm. "
        "'fingers_down': Fingers point down (-Z), palm faces sideways (-X) - vertical palm. "
        "'palm_down': Fingers point forward horizontally, palm faces down. "
        "'palm_up': Fingers point forward horizontally, palm faces up. "
        "'custom': use --wrist-quat to specify quaternion. "
        "'none': use simulation/config values (default).",
    )
    parser.add_argument(
        "--wrist-quat",
        type=float,
        nargs=4,
        default=None,
        help="Custom wrist quaternion [w, x, y, z] when using --wrist-orientation-override custom.",
    )
    parser.add_argument(
        "--enable-opening-phase",
        action="store_true",
        default=False,
        help="Enable opening phase: fingers first open outward, then close to first configuration before executing plan. "
        "Requires user input between each phase.",
    )
    parser.add_argument(
        "--enable-wrist-motion",
        action="store_true",
        default=False,
        help="Enable independent wrist (J5/J6) motion during playback to demonstrate force closure robustness.",
    )
    parser.add_argument(
        "--mock-arm",
        action="store_true",
        default=False,
        help="Use mock arm controller for testing wrist motion without real hardware. "
        "Creates a simulated FrankaController with PyBullet FK.",
    )
    parser.add_argument(
        "--wrist-motion-type",
        type=str,
        default="sinusoidal",
        choices=["sinusoidal", "linear", "constant"],
        help="Wrist motion pattern type (default: sinusoidal).",
    )
    parser.add_argument(
        "--wrist-j5-amplitude",
        type=float,
        default=1.5,
        help="J5 oscillation amplitude in radians.",
    )
    parser.add_argument(
        "--wrist-j6-amplitude",
        type=float,
        default=1.5,
        help="J6 oscillation amplitude in radians.",
    )
    parser.add_argument(
        "--wrist-j5-frequency",
        type=float,
        default=0.17,
        help="J5 oscillation frequency in Hz.",
    )
    parser.add_argument(
        "--wrist-j6-frequency",
        type=float,
        default=0.23,
        help="J6 oscillation frequency in Hz.",
    )
    parser.add_argument(
        "--wrist-j5-offset",
        type=float,
        default=0.0,
        help="J5 center offset from initial position in radians (default: 0.0).",
    )
    parser.add_argument(
        "--wrist-j6-offset",
        type=float,
        default=0.0,
        help="J6 center offset from initial position in radians (default: 0.0).",
    )
    parser.add_argument(
        "--playback-stride",
        type=int,
        default=3,
        help="Stride for playback timesteps (default: 5).",
    )
    parser.add_argument(
        "--evaluate-cbf",
        action="store_true",
        default=False,
        help="Evaluate CBF (Control Barrier Function) satisfaction from stored debug trajectories. "
        "Extracts h0 values for all CBF tasks at each timestep and plots them along the path. "
        "h0 > 0 means the safety constraint is satisfied. "
        "Requires that the grid was generated with --store_debug_trajectories enabled.",
    )
    parser.add_argument(
        "--enable-tracking-plots",
        action="store_true",
        default=False,
        help="Generate tracking error plots during hardware playback. "
        "Plots are deferred to after playback completes to avoid arm pauses.",
    )
    parser.add_argument(
        "--num-stops",
        type=int,
        default=0,
        help="Number of evenly-spaced pause points during playback (default: 0 = no stops). "
        "Total rotation is divided by (num_stops+1) to determine the pause interval. "
        "Cannot be used together with --pause-interval.",
    )
    parser.add_argument(
        "--pause-interval",
        type=float,
        help="Pause every N degrees of cumulative object rotation. "
        "Cannot be used together with --num-stops.",
    )

    args = parser.parse_args()
    if args.num_stops > 0 and args.pause_interval is not None:
        parser.error("--num-stops and --pause-interval cannot be used together")
    success = main(args)
    exit(0 if success else 1)
