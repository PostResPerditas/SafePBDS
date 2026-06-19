#!/usr/bin/env python3
"""Test script for the depth-first grid search planner."""

import argparse
import numpy as np
from safepbds.planning.object_surface_gaiting_grid_planner import (
    ObjectSurfaceGaitingGridPlanner,
    get_config,
)
from safepbds.policies.finger_lift_and_drop_policy import get_config as get_policy_config


def main():
    parser = argparse.ArgumentParser(description="Test grid search planner")
    parser.add_argument(
        "--object", type=str, default="002_master_chef_can", help="Object to manipulate"
    )
    parser.add_argument(
        "--hand",
        type=str,
        default="right",
        choices=["left", "right"],
        help="Which hand to use",
    )
    parser.add_argument(
        "--max_node_count",
        type=int,
        default=100,
        help="Maximum number of nodes to explore",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=20,
        help="Save interval for intermediate results",
    )
    parser.add_argument(
        "--num_workers", type=int, default=1, help="Number of parallel workers"
    )
    parser.add_argument("--render", action="store_true", help="Enable rendering")
    parser.add_argument(
        "--rotation_direction",
        type=str,
        default="clockwise",
        choices=["clockwise", "counterclockwise"],
        help="Target rotation direction",
    )

    args = parser.parse_args()

    # Load configurations
    planner_config = get_config()
    policy_config = get_policy_config(args.object, args.hand)

    # Create planner
    render_mode = "human" if args.render else None
    planner = ObjectSurfaceGaitingGridPlanner(
        planner_config=planner_config,
        policy_config=policy_config,
        render_mode=render_mode,
    )

    print("Testing grid search planner with:")
    print(f"  Object: {args.object}")
    print(f"  Hand: {args.hand}")
    print(f"  Max nodes: {args.max_node_count}")
    print(f"  Workers: {args.num_workers}")
    print(f"  Rotation direction: {args.rotation_direction}")
    print(f"  Grid size: {len(planner.p_P_step_direction_grid)} directions")

    # Run planning
    try:
        all_nodes, best_node = planner.plan(
            object_R_W_target=np.eye(3),  # Not used in current implementation
            initial_state=None,  # Use current state
            max_node_count=args.max_node_count,
            save_interval=args.save_interval,
            save_name_prefix=f"grid_search_{args.object}_{args.hand}",
            num_workers=args.num_workers,
            target_rotation_direction=args.rotation_direction,
        )

        print("\nPlanning complete!")
        print(f"Found {len(all_nodes)} nodes")

        if best_node and best_node.parent:
            # Trace back path
            path = []
            current = best_node
            while current is not None:
                path.append(current)
                current = current.parent
            path.reverse()

            print(f"\nBest path has {len(path)} nodes:")
            for i, node in enumerate(path):
                if node.finger_moved:
                    print(f"  Step {i}: Move {node.finger_moved.name}")

    except Exception as e:
        print(f"Error during planning: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
