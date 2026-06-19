# Limit thread spawning in numerical libraries BEFORE importing them.
# Without this, each worker process spawns ~180 threads (OpenBLAS default),
# causing massive CPU contention with many workers (e.g., 112 workers x 180 threads = 20k threads).
# With this fix, each worker uses single-threaded BLAS since parallelism is at the process level.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
import numpy as np
import safepbds.planning.object_surface_gaiting_grid_planner as object_surface_gaiting_grid_planner
import multiprocessing

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_hand_from_grid_path(grid_path):
    """
    Parse hand side (left/right) from grid search file path.
    Looks for 'left' or 'right' in the filename.

    Args:
        grid_path: Path to grid search file

    Returns:
        str: 'left' or 'right' if found in path, None otherwise
    """
    if grid_path is None:
        return None

    # Extract filename from path and convert to lowercase
    filename = os.path.basename(grid_path).lower()

    # Check for hand side indicators
    if "left" in filename:
        return "left"
    elif "right" in filename:
        return "right"

    return None


def main(args):
    np.random.seed(args.seed)

    # Handle resume logic - parse hand and settings from checkpoint if provided
    if args.resume:
        # Parse hand side from resume path
        parsed_hand = parse_hand_from_grid_path(args.resume)
        if parsed_hand:
            hand_side = parsed_hand
            print(f"Detected hand side '{hand_side}' from resume path: {args.resume}")
        else:
            hand_side = args.hand
            print(f"Using hand side '{hand_side}' from command line argument")

        # For resume, also try to parse object name from filename
        import os

        resume_filename = os.path.basename(args.resume)
        # Common object names in filenames
        object_names = [
            "002_master_chef_can",
            "003_cracker_box",
            "004_sugar_box",
            "005_tomato_soup_can",
            "006_mustard_bottle",
        ]
        detected_object = None
        for obj_name in object_names:
            if obj_name in resume_filename:
                detected_object = obj_name
                break

        if detected_object and detected_object != args.object:
            print(
                f"Warning: Object '{detected_object}' detected in resume file differs from --object '{args.object}'"
            )
            print(f"Using object from resume file: '{detected_object}'")
            args.object = detected_object
    else:
        # Determine hand side - prioritize grid_path parsing over command line arg
        hand_side = args.hand  # default from command line
        if args.grid_path:
            parsed_hand = parse_hand_from_grid_path(args.grid_path)
            if parsed_hand:
                hand_side = parsed_hand
                print(
                    f"Detected hand side '{hand_side}' from grid path: {args.grid_path}"
                )

    policy_config = finger_lift_and_drop_policy.get_config(
        args.object, hand_side, use_arm=False
    )
    planner_config = object_surface_gaiting_grid_planner.get_config(args.object)
    planner = object_surface_gaiting_grid_planner.ObjectSurfaceGaitingGridPlanner(
        planner_config=planner_config,
        policy_config=policy_config,
        render_mode="human" if not args.headless else None,
        debug_trajectory_mode=args.debug_trajectories,
        use_direct_qp=args.direct_qp,
    )  # The initial state is perturbed default qpos
    object_R_W_target = np.eye(3)

    save_prefix = f"{args.object}_{hand_side}hand"

    all_nodes, best_node = planner.plan(
        object_R_W_target,
        max_node_count=args.max_node_count,
        save_interval=args.save_interval,
        save_name_prefix=save_prefix,
        num_workers=args.num_workers,
        target_rotation_direction=args.direction,
        resume_from_checkpoint=args.resume,
    )

    print("\nGrid search complete!")
    print(f"Total nodes explored: {len(all_nodes)}")
    if best_node:
        rotation = (
            object_surface_gaiting_grid_planner.compute_cumulative_rotation_progress(
                best_node
            )
        )
        print(f"Best rotation achieved: {rotation:.1f}°")
        print(f"Best path length: {best_node.depth}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Dexterous hand motion planning using grid search."
    )
    parser.add_argument(
        "--max_node_count",
        type=int,
        default=100000,
        help="Maximum number of nodes in the grid search.",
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
        default="cylinder_60x85",
        help="Object to use for the simulation. "
        "YCB objects: 002_master_chef_can, 003_cracker_box, 004_sugar_box, "
        "005_tomato_soup_can, 006_mustard_bottle, 007_tuna_fish_can, "
        "008_pudding_box, 009_gelatin_box, 010_potted_meat_can, 035_power_drill. "
        "TML objects: cylinder_60x85.",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=50,
        help="Save the grid search results every n nodes.",
    )
    parser.add_argument(
        "--hand",
        type=str,
        choices=["left", "right"],
        help="Hand to use for the simulation (left or right). Can be overridden by parsing from --grid_path.",
    )
    parser.add_argument(
        "--grid_path",
        type=str,
        help="Path to existing grid search file (optional). Hand side will be parsed from filename if present.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of workers to use for parallel grid search. Defaults to 1 (sequential).",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["clockwise", "counterclockwise"],
        default="clockwise",
        help="Target rotation direction for object manipulation. "
        "'clockwise' explores only clockwise rotations, "
        "'counterclockwise' explores only counterclockwise rotations.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to a saved grid search pickle file to resume from. "
        "Will continue exploring from the saved state.",
    )
    parser.add_argument(
        "--debug_trajectories",
        type=str,
        choices=["none", "best-path", "all"],
        default="best-path",
        help="Debug trajectory storage mode: "
        "'none' - Don't store any trajectories (fastest, least memory), "
        "'best-path' - Store only for nodes in the best path (default, balanced), "
        "'all' - Store for all explored nodes (slowest, most memory for debugging)",
    )
    parser.add_argument(
        "--direct-qp",
        action="store_true",
        default=True,
        help="Use direct OSQP solver (with CVXPY fallback) instead of CVXPY-only (default). "
        "Gives ~50%% speedup on the QP solve step.",
    )
    parser.add_argument(
        "--no-direct-qp",
        action="store_false",
        dest="direct_qp",
        help="Disable direct OSQP solver and use CVXPY-only.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for numpy.",
    )
    args = parser.parse_args()
    print(
        "Planning with {} workers (CPU threads: {})".format(
            args.num_workers, multiprocessing.cpu_count()
        )
    )
    print(f"Target rotation direction: {args.direction}")
    print(f"Debug trajectory storage mode: {args.debug_trajectories}")
    print(f"QP solver: {'direct OSQP + fallback' if args.direct_qp else 'CVXPY'}")
    if args.num_workers > 1:
        assert args.headless, "Only headless mode is supported with multiple workers."
    main(args)
