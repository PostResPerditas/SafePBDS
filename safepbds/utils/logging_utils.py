import numpy as np
import time
import os


class JointTrackingDataCollector:
    """Collects joint tracking data for hardware vs simulation comparison"""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset data collection"""
        self.timestamps = []
        self.commanded_positions = []
        self.measured_positions = []
        self.start_time = None

    def record_sample(self, commanded_joints: np.ndarray, measured_joints: np.ndarray):
        """Record a sample of commanded vs measured joint positions"""
        current_time = time.time()
        if self.start_time is None:
            self.start_time = current_time

        relative_time = current_time - self.start_time
        self.timestamps.append(relative_time)
        self.commanded_positions.append(commanded_joints.copy())
        self.measured_positions.append(measured_joints.copy())

    def get_data_arrays(self):
        """Get data as numpy arrays for analysis"""
        if not self.timestamps:
            return None

        data = {
            "time": np.array(self.timestamps),
            "commanded": np.array(self.commanded_positions),  # Shape: (n_samples, 16)
            "measured": np.array(self.measured_positions),  # Shape: (n_samples, 16)
            "tracking_error": np.array(self.measured_positions)
            - np.array(self.commanded_positions),
        }
        return data

    def get_sample_count(self):
        """Get number of recorded samples"""
        return len(self.timestamps)


def create_joint_tracking_plots(
    data: dict, joint_names: list, output_dir: str, dpi: int = 300
):
    """Create comprehensive joint tracking plots"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available, skipping plots")
        return []

    if data is None or len(data["time"]) == 0:
        print("Warning: No tracking data available for plotting")
        return []

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    time_vec = data["time"]
    commanded = data["commanded"]
    measured = data["measured"]
    tracking_error = data["tracking_error"]

    saved_plots = []

    # 1. Overview plot with all joints
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Joint Tracking Overview - All Joints", fontsize=16, fontweight="bold")

    # Plot tracking errors for all joints
    for joint_idx in range(16):
        ax1.plot(
            time_vec,
            tracking_error[:, joint_idx],
            alpha=0.7,
            linewidth=1,
            label=f"Joint {joint_idx}",
        )

    ax1.set_ylabel("Tracking Error (rad)")
    ax1.set_title("Joint Position Tracking Errors")
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=2)

    # Plot RMS error over time
    rms_error = np.sqrt(np.mean(tracking_error**2, axis=1))
    ax2.plot(time_vec, rms_error, "r-", linewidth=2, label="RMS Error (All Joints)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("RMS Error (rad)")
    ax2.set_title("Root Mean Square Tracking Error")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    overview_path = os.path.join(output_dir, "joint_tracking_overview.png")
    plt.savefig(overview_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    saved_plots.append(overview_path)

    # 2. Individual finger plots (4 joints per finger)
    finger_names = ["Index", "Middle", "Ring", "Thumb"]
    for finger_idx, finger_name in enumerate(finger_names):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"{finger_name} Finger Joint Tracking", fontsize=16, fontweight="bold"
        )

        for joint_in_finger in range(4):
            joint_idx = finger_idx * 4 + joint_in_finger
            row = joint_in_finger // 2
            col = joint_in_finger % 2
            ax = axes[row, col]

            # Plot commanded vs measured
            ax.plot(
                time_vec, commanded[:, joint_idx], "b--", linewidth=2, label="Commanded"
            )
            ax.plot(
                time_vec, measured[:, joint_idx], "r-", linewidth=1.5, label="Measured"
            )

            # Add tracking error as shaded area
            ax.fill_between(
                time_vec,
                commanded[:, joint_idx],
                measured[:, joint_idx],
                alpha=0.3,
                color="red",
                label="Tracking Error",
            )

            # Statistics
            rmse = np.sqrt(np.mean(tracking_error[:, joint_idx] ** 2))
            max_error = np.max(np.abs(tracking_error[:, joint_idx]))
            mean_abs_error = np.mean(np.abs(tracking_error[:, joint_idx]))

            ax.set_title(
                f"Joint {joint_idx} ({joint_names[joint_idx]})\n"
                f"RMSE: {rmse:.4f} rad, Max Error: {max_error:.4f} rad"
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Position (rad)")
            ax.grid(True, alpha=0.3)
            ax.legend()

            # Add statistics text
            stats_text = f"RMSE: {rmse:.4f} rad\nMax Error: {max_error:.4f} rad\nMean Abs Error: {mean_abs_error:.4f} rad"
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

        plt.tight_layout()
        finger_path = os.path.join(
            output_dir, f"{finger_name.lower()}_finger_tracking.png"
        )
        plt.savefig(finger_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        saved_plots.append(finger_path)

    # 3. Statistics summary plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Joint Tracking Statistics Summary", fontsize=16, fontweight="bold")

    # RMSE per joint
    joint_rmse = np.sqrt(np.mean(tracking_error**2, axis=0))
    ax1.bar(range(16), joint_rmse, color="skyblue", alpha=0.7)
    ax1.set_xlabel("Joint Index")
    ax1.set_ylabel("RMSE (rad)")
    ax1.set_title("Root Mean Square Error per Joint")
    ax1.grid(True, alpha=0.3)

    # Max error per joint
    joint_max_error = np.max(np.abs(tracking_error), axis=0)
    ax2.bar(range(16), joint_max_error, color="lightcoral", alpha=0.7)
    ax2.set_xlabel("Joint Index")
    ax2.set_ylabel("Max Error (rad)")
    ax2.set_title("Maximum Tracking Error per Joint")
    ax2.grid(True, alpha=0.3)

    # Error distribution histogram
    all_errors = tracking_error.flatten()
    ax3.hist(all_errors, bins=50, alpha=0.7, color="lightgreen", edgecolor="black")
    ax3.set_xlabel("Tracking Error (rad)")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Tracking Error Distribution")
    ax3.grid(True, alpha=0.3)

    # Error over time (RMS)
    window_size = max(1, len(time_vec) // 20)  # 20 windows
    windowed_rms = []
    windowed_time = []
    for i in range(0, len(time_vec) - window_size, window_size):
        window_error = tracking_error[i : i + window_size]
        windowed_rms.append(np.sqrt(np.mean(window_error**2)))
        windowed_time.append(np.mean(time_vec[i : i + window_size]))

    ax4.plot(windowed_time, windowed_rms, "bo-", linewidth=2, markersize=4)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("RMS Error (rad)")
    ax4.set_title("RMS Error Evolution Over Time")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    stats_path = os.path.join(output_dir, "joint_tracking_statistics.png")
    plt.savefig(stats_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    saved_plots.append(stats_path)

    return saved_plots
