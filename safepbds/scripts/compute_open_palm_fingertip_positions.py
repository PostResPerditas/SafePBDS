"""
Compute fingertip positions in hand frame for open palm configuration.

This script uses full MuJoCo simulation to accurately compute where the fingertips
are positioned when the hand is in the open palm configuration.
"""

import numpy as np
import os
import sys

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

from safepbds.systems.mujoco_manip import MujocoManip, FINGERS
import safepbds.utils.json_utils as json_utils


def compute_fingertip_positions_for_hand(hand_orientation, clip_to_limits=True):
    """Compute fingertip positions for left or right hand."""
    print(f"\nComputing fingertip positions for {hand_orientation} hand...")

    # Load config
    config_path = os.path.join(
        os.path.dirname(__file__),
        "safepbds/systems/configs/mujoco_manip_inverted_002_master_chef_can_allegro.json",
    )
    config = json_utils.load_json_config(config_path)

    # Set hand to open palm configuration
    hand_config = config["hand"][hand_orientation]
    config["hand"]["hand_orientation"] = hand_orientation
    config["hand"]["pos"] = hand_config["pos"]
    config["hand"]["quat"] = hand_config["quat"]

    # Get open hand qpos and clip to joint limits if requested
    open_hand_qpos = np.array(hand_config["open_hand_qpos"])

    if clip_to_limits:
        # Allegro hand joint limits from XML
        joint_limits = [
            (-0.47, 0.47),  # base joints (0, 4, 8, 12)
            (-0.196, 1.61),  # proximal joints (1, 5, 9, 13)
            (-0.174, 1.709),  # medial joints (2, 6, 10, 14)
            (-0.227, 1.618),  # distal joints (3, 7, 11, 15)
        ]

        # Expand to all 16 joints (4 fingers x 4 joints each)
        all_limits = []
        for finger in range(4):
            all_limits.extend(joint_limits)

        # Clip values
        clipped_qpos = np.array(open_hand_qpos)
        for i, (lb, ub) in enumerate(all_limits):
            if open_hand_qpos[i] < lb:
                print(
                    f"  WARNING: Joint {i} value {open_hand_qpos[i]:.6f} < {lb:.6f}, clipping to {lb:.6f}"
                )
                clipped_qpos[i] = lb
            elif open_hand_qpos[i] > ub:
                print(
                    f"  WARNING: Joint {i} value {open_hand_qpos[i]:.6f} > {ub:.6f}, clipping to {ub:.6f}"
                )
                clipped_qpos[i] = ub

        config["hand"]["finger_qpos"] = clipped_qpos.tolist()
    else:
        config["hand"]["finger_qpos"] = hand_config["open_hand_qpos"]

    # Create simulation in headless mode (no visualizer)
    sim = MujocoManip(config=config, render_mode=None)

    # Get fingertip positions in world frame
    fingertip_data = sim.get_finger_link_geom_pos_quat_WF(
        list(FINGERS), ["fingertip-center"]
    )

    # fingertip_data shape: (4, 1, 7) - 4 fingers, 1 link, 7D pose
    fingertip_positions_W = fingertip_data[:, 0, :3]  # (4, 3)

    # Get palm position and orientation (using index finger base as reference)
    palm_geom_id = sim.finger_geom_ids[FINGERS.INDEX]["base"]
    palm_position_W = sim.data.geom_xpos[palm_geom_id]
    palm_rotation_W = sim.data.geom_xmat[palm_geom_id].reshape(3, 3)

    # Transform fingertip positions to hand frame
    # p_H = R_W^T * (p_W - palm_W)
    fingertip_positions_H = (fingertip_positions_W - palm_position_W) @ palm_rotation_W

    # Compute average
    average_fingertip_H = np.mean(fingertip_positions_H, axis=0)
    avg_distance = np.linalg.norm(average_fingertip_H)

    # Print results
    print("\nFingertip positions in hand frame (m):")
    for i, finger_name in enumerate(["INDEX", "MIDDLE", "RING", "THUMB"]):
        pos = fingertip_positions_H[i]
        dist = np.linalg.norm(pos)
        print(
            f"  {finger_name:6s}: [{pos[0]:8.5f}, {pos[1]:8.5f}, {pos[2]:8.5f}] dist={dist:.5f}m"
        )

    print(
        f"\nAverage fingertip position: [{average_fingertip_H[0]:8.5f}, {average_fingertip_H[1]:8.5f}, {average_fingertip_H[2]:8.5f}]"
    )
    print(
        f"Average distance from palm: {avg_distance:.5f}m ({avg_distance * 100:.2f}cm)"
    )

    # Format for JSON
    print(f"\nJSON format for {hand_orientation} hand:")
    print('    "open_palm_fingertip_positions_H": [')
    for i, pos in enumerate(fingertip_positions_H):
        comma = "," if i < len(fingertip_positions_H) - 1 else ""
        print(f"      [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}]{comma}")
    print("    ],")
    print(
        f'    "open_palm_avg_fingertip_H": [{average_fingertip_H[0]:.6f}, {average_fingertip_H[1]:.6f}, {average_fingertip_H[2]:.6f}],'
    )
    print(f'    "open_palm_avg_reach": {avg_distance:.6f}')

    return fingertip_positions_H, average_fingertip_H, avg_distance


if __name__ == "__main__":
    print("=" * 70)
    print("COMPUTING OPEN PALM FINGERTIP POSITIONS")
    print("=" * 70)

    # Compute for both hands
    right_data = compute_fingertip_positions_for_hand("right")
    left_data = compute_fingertip_positions_for_hand("left")

    print("\n" + "=" * 70)
    print("COMPUTATION COMPLETE")
    print("=" * 70)
    print("\nCopy the JSON format output above into the hand configurations")
    print("in safepbds/systems/configs/mujoco_manip_allegro_default.json")
