import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import collections as mc
import os
import dill
from typing import List

matplotlib.use("Agg")  # Use non-GUI backend


def plot_grid_planar_rotation_tree(
    all_nodes: List, best_node, save_path: str, target_direction: str = None
):
    """
    Plot the grid search tree showing rotation progress.

    Args:
        all_nodes: List of GridNode objects from the search
        best_node: The best GridNode found
        save_path: Path to save the plot
        target_direction: Optional target rotation direction ('clockwise' or 'counterclockwise')
    """
    # Extract node count and runtime from filename if available
    import re

    total_nodes = len(all_nodes)
    runtime_str = ""

    # Try to extract runtime from filename (format: ..._XXX-nodes_YYYs.pkl or .png)
    filename = os.path.basename(save_path)
    runtime_match = re.search(r"_(\d+)s[._]", filename)
    if runtime_match:
        runtime_seconds = int(runtime_match.group(1))
        runtime_str = f", Runtime: {runtime_seconds}s"
    point_colors = {
        "INDEX": "red",
        "MIDDLE": "green",
        "RING": "blue",
        "THUMB": "purple",
        None: "black",  # Root node
    }

    # Import the cumulative rotation function
    from safepbds.planning.object_surface_gaiting_grid_planner import (
        compute_cumulative_rotation_signed,
    )

    lines_to_plot = []
    points_to_plot = []
    colors_to_plot = []
    markers_to_plot = []  # Track marker style for each node

    # Find the root node for cumulative rotation calculation
    root_node = None
    for node in all_nodes:
        if node.parent is None:
            root_node = node
            break
    root_state = root_node.state if root_node else None

    # Create a cache for cumulative rotations to avoid recalculation
    rotation_cache = {}

    # Process each node
    for node in all_nodes:
        # Use cumulative rotation that doesn't wrap
        if id(node) not in rotation_cache:
            cumulative_rotation_deg = compute_cumulative_rotation_signed(
                node, root_state
            )
            rotation_cache[id(node)] = cumulative_rotation_deg
        else:
            cumulative_rotation_deg = rotation_cache[id(node)]

        # Convert to radians for plotting
        obj_yaw = np.radians(cumulative_rotation_deg)

        # Add point
        points_to_plot.append((node.depth, obj_yaw))
        colors_to_plot.append(
            point_colors.get(
                node.finger_moved.name if node.finger_moved else None, "black"
            )
        )
        # Use 'x' marker for fully explored nodes, 'o' for others
        markers_to_plot.append("x" if getattr(node, "fully_explored", False) else "o")

        # Add line from parent
        if node.parent is not None:
            if id(node.parent) not in rotation_cache:
                parent_cumulative_deg = compute_cumulative_rotation_signed(
                    node.parent, root_state
                )
                rotation_cache[id(node.parent)] = parent_cumulative_deg
            else:
                parent_cumulative_deg = rotation_cache[id(node.parent)]

            parent_obj_yaw = np.radians(parent_cumulative_deg)

            lines_to_plot.append(
                ((node.parent.depth, parent_obj_yaw), (node.depth, obj_yaw))
            )

    # Highlight best path
    best_path_lines = []
    best_path_points = []
    best_path_markers = []  # Track markers for best path nodes
    best_path_colors = []  # Track colors for best path nodes
    current = best_node
    while current is not None:
        # Use cached cumulative rotation if available, otherwise compute
        if id(current) not in rotation_cache:
            cumulative_rotation_deg = compute_cumulative_rotation_signed(
                current, root_state
            )
            rotation_cache[id(current)] = cumulative_rotation_deg
        else:
            cumulative_rotation_deg = rotation_cache[id(current)]

        obj_yaw = np.radians(cumulative_rotation_deg)
        best_path_points.append((current.depth, obj_yaw))
        # Use same o/x convention for best path nodes
        best_path_markers.append(
            "x" if getattr(current, "fully_explored", False) else "o"
        )
        # Use finger color convention for best path nodes
        best_path_colors.append(
            point_colors.get(
                current.finger_moved.name if current.finger_moved else None, "black"
            )
        )

        if current.parent is not None:
            if id(current.parent) not in rotation_cache:
                parent_cumulative_deg = compute_cumulative_rotation_signed(
                    current.parent, root_state
                )
                rotation_cache[id(current.parent)] = parent_cumulative_deg
            else:
                parent_cumulative_deg = rotation_cache[id(current.parent)]

            parent_obj_yaw = np.radians(parent_cumulative_deg)
            best_path_lines.append(
                ((current.parent.depth, parent_obj_yaw), (current.depth, obj_yaw))
            )

        current = current.parent

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot all nodes and connections
    if lines_to_plot:
        lc = mc.LineCollection(lines_to_plot, colors="gray", alpha=0.3, linewidths=1)
        ax.add_collection(lc)

    points_to_plot = np.array(points_to_plot)
    if len(points_to_plot) > 0:
        # Plot nodes with different markers based on exploration status
        for i, (point, color, marker) in enumerate(
            zip(points_to_plot, colors_to_plot, markers_to_plot)
        ):
            ax.scatter(point[0], point[1], c=color, s=30, alpha=0.6, marker=marker)

    # Highlight best path
    if best_path_lines:
        best_lc = mc.LineCollection(best_path_lines, colors="gold", linewidths=3)
        ax.add_collection(best_lc)

    best_path_points = np.array(best_path_points)
    if len(best_path_points) > 0:
        # Plot best path nodes with finger colors, same o/x convention, but larger size
        for point, marker, color in zip(
            best_path_points, best_path_markers, best_path_colors
        ):
            ax.scatter(
                point[0],
                point[1],
                c=color,
                s=100,
                marker=marker,
                edgecolors="black",
                linewidths=1.5,
            )

    ax.autoscale()
    ax.margins(0.1)
    plt.xlabel("Tree Depth")
    plt.ylabel("Object Yaw (radians)")
    plt.title(
        f"Grid Search Tree - R: Index, G: Middle, B: Ring, P: Thumb\nBest Path: Gold | Markers: o=Exploring, x=Fully Explored\nTotal Nodes: {total_nodes}{runtime_str}"
    )
    plt.grid(True, alpha=0.3)

    # Add text annotation for best rotation
    if best_node is not None:
        from safepbds.planning.object_surface_gaiting_grid_planner import (
            compute_cumulative_rotation_progress,
        )

        # Use provided target_direction or try to infer from rotation
        if target_direction is None:
            # Try to infer direction from the signed rotation
            from safepbds.planning.object_surface_gaiting_grid_planner import (
                compute_cumulative_rotation_signed,
            )

            signed_rotation = compute_cumulative_rotation_signed(best_node)
            target_direction = (
                "counterclockwise" if signed_rotation > 0 else "clockwise"
            )
        best_rotation = compute_cumulative_rotation_progress(
            best_node, target_direction=target_direction
        )
        plt.text(
            0.02,
            0.98,
            f"Best Rotation: {best_rotation:.1f}° ({target_direction})",
            transform=ax.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved grid search plot to {save_path}")


def save_grid_search_results(
    all_nodes: List, best_node, planner_config: dict, save_path: str
):
    """
    Save grid search results to a pickle file.

    Args:
        all_nodes: List of all GridNode objects explored
        best_node: The best GridNode found
        planner_config: Configuration dictionary used for planning
        save_path: Path to save the results
    """
    # Create save directory if it doesn't exist
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    # Extract path from root to best node
    best_path = []
    current = best_node
    while current is not None:
        best_path.append(
            {
                "state": current.state,
                "finger_moved": current.finger_moved.name
                if current.finger_moved
                else None,
                "action": current.action,
                "depth": current.depth,
            }
        )
        current = current.parent
    best_path.reverse()

    # Compute statistics
    from safepbds.planning.object_surface_gaiting_grid_planner import (
        compute_cumulative_rotation_progress,
    )

    best_rotation = (
        compute_cumulative_rotation_progress(best_node) if best_node else 0.0
    )

    # Save data
    save_data = {
        "num_nodes": len(all_nodes),
        "best_rotation": best_rotation,
        "best_path": best_path,
        "planner_config": planner_config,
        "all_nodes_summary": [
            {
                "depth": node.depth,
                "finger_moved": node.finger_moved.name if node.finger_moved else None,
                "rotation_progress": compute_cumulative_rotation_progress(node),
            }
            for node in all_nodes
        ],
    }

    with open(save_path, "wb") as f:
        dill.dump(save_data, f)

    print(f"Saved grid search results to {save_path}")
    return save_path


def load_grid_search_results(load_path: str):
    """
    Load grid search results from a pickle file.

    Args:
        load_path: Path to the saved results file

    Returns:
        dict: Loaded grid search data
    """
    with open(load_path, "rb") as f:
        return dill.load(f)
