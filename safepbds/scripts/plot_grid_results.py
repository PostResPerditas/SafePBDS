#!/usr/bin/env python3
"""
Script to generate plots from saved grid search results.
"""

import argparse
import os
import dill
from safepbds.utils.grid_utils import plot_grid_planar_rotation_tree
from safepbds.planning.object_surface_gaiting_grid_planner import GridNode


def load_and_plot_grid_results(pkl_path, output_path=None):
    """
    Load grid search results from pickle file and generate plot.

    Args:
        pkl_path: Path to the saved .pkl file
        output_path: Optional path for output plot. If None, saves next to pkl file.
    """
    # Load the data
    with open(pkl_path, "rb") as f:
        data = dill.load(f)

    print(f"Loaded grid search results from {pkl_path}")
    print(f"Number of nodes: {data['num_nodes']}")
    print(f"Best rotation: {data['best_rotation']:.1f}°")
    print(f"Best path length: {len(data['best_path'])}")

    # Reconstruct nodes for plotting
    all_nodes = []
    best_node = None

    # Create root node
    root_state = data["best_path"][0]["state"]
    root_node = GridNode(state=root_state)
    all_nodes.append(root_node)

    # Reconstruct path nodes
    current_parent = root_node
    for i in range(1, len(data["best_path"])):
        node_data = data["best_path"][i]
        node = GridNode(
            state=node_data["state"],
            parent=current_parent,
            finger_moved=None,  # We'll set this from the name
            action=node_data["action"],
            depth=node_data["depth"],
        )

        # Set finger from name if available
        if node_data["finger_moved"]:
            from safepbds.systems.mujoco_manip import FINGERS

            for finger in FINGERS:
                if finger.name == node_data["finger_moved"]:
                    node.finger_moved = finger
                    break

        all_nodes.append(node)
        current_parent = node

    best_node = current_parent

    # Determine output path
    if output_path is None:
        output_path = pkl_path.replace(".pkl", "_plot.png")

    # Generate plot - pass target direction from planner config if available
    target_direction = data.get("planner_config", {}).get(
        "target_rotation_direction", None
    )
    plot_grid_planar_rotation_tree(all_nodes, best_node, output_path, target_direction)
    print(f"Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate plots from saved grid search results."
    )
    parser.add_argument(
        "pkl_path", type=str, help="Path to the saved grid search .pkl file"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for the plot. If not specified, saves next to pkl file.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.pkl_path):
        print(f"Error: File not found: {args.pkl_path}")
        return

    load_and_plot_grid_results(args.pkl_path, args.output)


if __name__ == "__main__":
    main()
