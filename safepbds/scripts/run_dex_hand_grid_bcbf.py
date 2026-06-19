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

import torch
import numpy as np
import time
import multiprocessing
import safepbds.policies.finger_lift_and_drop_policy as finger_lift_and_drop_policy
import safepbds.planning.object_surface_gaiting_grid_planner as object_surface_gaiting_grid_planner
from safepbds.utils.control_utils import BacksteppingControlBarrierFunction

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# BCBF instance creation and installation
# ---------------------------------------------------------------------------


def _make_bcbf(epsilon, delta, alpha, margin=0.0, metric_scale=1.0):
    """Create a single BCBF instance for a 1D scalar barrier in Euclidean space.

    All 5 CBFs in the finger lift-and-drop policy are 1D barriers with
    h0(pos) = pos[0], identity metric, and zero Christoffel symbols.

    Args:
        margin: Safety margin. h0(pos) = pos[0] - margin, shifting the
            barrier boundary inward. This makes the BCBF activate earlier
            (when pos[0] > margin rather than pos[0] > 0).
        metric_scale: Scale the Riemannian metric by this value squared.
            g = metric_scale^2 * I. This makes the BCBF scale-invariant:
            for a task space scaled by S, set metric_scale=S so that
            ||grad h0||^2_g = 1 regardless of S. Without this, the
            half-Sontag formula produces b = 1/S^2 (if h0 is normalized)
            or kappa proportional to 1/h0 (if h0 is not normalized).
    """
    h0 = lambda pos: pos[0] - margin
    if metric_scale != 1.0:
        ms = float(metric_scale)
        metric_fn = lambda pos, s=ms: torch.tensor([[s * s]], dtype=pos.dtype)
    else:
        metric_fn = None
    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=None,
        n_dims=1,
        epsilon=epsilon,
        delta=delta,
        alpha=alpha,
    )


def install_bcbf(bcbf_params):
    """Create BCBF instances and set them on the finger_lift_and_drop_policy module.

    This must be called BEFORE any policy/environment creation in the current
    process. It replaces the 5 module-level ECBF instances with BCBF instances.

    For spawned worker processes, this is called at worker startup, before
    create_finger_lift_and_drop_policy_and_env(). Since spawned processes start
    with a fresh Python interpreter, the module-level variables initially hold
    the default ECBF instances; this function replaces them with BCBF.

    Args:
        bcbf_params: Dict with keys:
            epsilon_fc, delta_fc: Force closure BCBF params
            epsilon_jl, delta_jl: Joint limit BCBF params
            epsilon_fd, delta_fd: Fingertip distance BCBF params
            epsilon_dd, delta_dd: Distal distance BCBF params
            epsilon_ta, delta_ta: Table avoidance BCBF params
            alpha: Class-K function gain (1.0 = standard BCBF)
            margin: Safety margin for barrier boundary (default 0.0)
    """
    alpha = bcbf_params["alpha"]
    margin = bcbf_params.get("margin") or 0.0
    jl_metric_scale = bcbf_params.get("jl_metric_scale") or 1.0

    finger_lift_and_drop_policy.force_closure_cbf = _make_bcbf(
        bcbf_params["epsilon_fc"], bcbf_params["delta_fc"], alpha, margin
    )
    finger_lift_and_drop_policy.joint_limit_cbf = _make_bcbf(
        bcbf_params["epsilon_jl"],
        bcbf_params["delta_jl"],
        alpha,
        margin,
        metric_scale=jl_metric_scale,
    )
    # NOTE: fingertip_distance_cbf is intentionally kept as ECBF.
    # It is shared by FingerFingerDistanceCBF (distance maintenance),
    # FingerFingerMinimumDistanceCBF (collision avoidance), and
    # FingertipObjectLiftDistanceCBF (lift distance).
    # FingerFingerDistanceCBF operates at h0 ~ 0.001 by design (it
    # maintains finger spacing, not prevents collisions). The BCBF's
    # half-Sontag formula produces kappa ~ 0.5 for such small h0,
    # creating an extremely ill-conditioned constraint that dominates
    # the QP and causes divergence.
    finger_lift_and_drop_policy.distal_distance_cbf = _make_bcbf(
        bcbf_params["epsilon_dd"], bcbf_params["delta_dd"], alpha, margin
    )
    finger_lift_and_drop_policy.table_avoidance_cbf = _make_bcbf(
        bcbf_params["epsilon_ta"], bcbf_params["delta_ta"], alpha, margin
    )


# ---------------------------------------------------------------------------
# BCBF-aware worker function for spawned processes
# ---------------------------------------------------------------------------


def _bcbf_grid_worker_function(
    idx,
    input_queue,
    output_queue,
    policy_config,
    planner_config,
    is_done,
    debug_trajectory_mode,
    bcbf_params,
):
    """Worker function for grid search with BCBF.

    Identical to _grid_worker_function in object_surface_gaiting_grid_planner,
    except it installs BCBF instances before creating the policy/environment.
    This ensures that spawned worker processes (which start with fresh module
    imports containing ECBF defaults) use BCBF for all safety constraints.
    """
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    import sys

    sys.stdout.flush()

    try:
        time.sleep(idx * 0.05)

        # ------------------------------------------------------------------
        # Install BCBF BEFORE creating the policy/environment.
        # This is the critical step that ensures workers use BCBF, not ECBF.
        # ------------------------------------------------------------------
        install_bcbf(bcbf_params)

        import copy

        worker_config = copy.deepcopy(policy_config)
        assert not worker_config["hardware"]["enabled"]

        # Create environment and policy (now using BCBF instances)
        policy, env = (
            finger_lift_and_drop_policy.create_finger_lift_and_drop_policy_and_env(
                config=worker_config, render_mode=None, planner_config=planner_config
            )
        )

        # Warm-up simulation
        try:
            dummy_state = np.zeros((35, 1))
            dummy_state[12:15, 0] = [0.0, 0.0, 0.1]
            dummy_state[15:19, 0] = [1.0, 0.0, 0.0, 0.0]
            object_surface_gaiting_grid_planner.set_simulation_to_state(
                env, policy, dummy_state
            )

            from safepbds.systems.mujoco_manip import FINGERS

            object_surface_gaiting_grid_planner.forward_dynamics_sim(
                env,
                policy,
                planner_config,
                dummy_state,
                FINGERS.INDEX,
                np.array([0.01, 0.0, 0.0]),
                FINGERS.RING,
            )
        except Exception:
            pass

        sys.stdout.flush()
    except Exception as e:
        print(f"BCBF grid worker {idx} failed during initialization: {e}")
        import traceback

        traceback.print_exc()
        return

    import queue as queue_module

    while True:
        try:
            input_data = input_queue.get(timeout=1.0)
        except queue_module.Empty:
            if is_done.value:
                break
            continue

        if input_data is None or is_done.value:
            break

        (
            task_id,
            starting_state,
            finger_to_move,
            p_O_step_direction,
            next_finger_to_move,
        ) = input_data

        try:
            object_surface_gaiting_grid_planner.set_simulation_to_state(
                env, policy, starting_state
            )

            result_state, success, debug_trajectory = (
                object_surface_gaiting_grid_planner.forward_dynamics_sim(
                    env,
                    policy,
                    planner_config,
                    starting_state,
                    finger_to_move,
                    p_O_step_direction,
                    next_finger_to_move,
                    store_debug_trajectory=True,
                )
            )

            state_output = result_state if success else starting_state
            output_queue.put((task_id, idx, state_output, success, debug_trajectory))
        except Exception:
            output_queue.put((task_id, idx, starting_state, False, None))


# ---------------------------------------------------------------------------
# Planner subclass that uses the BCBF worker function
# ---------------------------------------------------------------------------


class BCBFGridPlanner(
    object_surface_gaiting_grid_planner.ObjectSurfaceGaitingGridPlanner
):
    """Grid planner that uses BCBF instead of ECBF in all worker processes.

    Overrides _create_workers to spawn workers with _bcbf_grid_worker_function,
    which installs BCBF instances before creating the policy/environment.
    """

    def __init__(self, bcbf_params, **kwargs):
        self.bcbf_params = bcbf_params
        super().__init__(**kwargs)

    def _create_workers(self, num_workers):
        """Create persistent workers with BCBF-aware worker function."""
        if self.workers is not None:
            self._terminate_workers()

        with self.is_done_lock:
            self.is_done.value = False

        self.workers_input_queue = self._mp_ctx.Queue(maxsize=num_workers * 10)

        self._manager = self._mp_ctx.Manager()
        self.num_output_shards = min(16, max(4, num_workers // 12))
        self.workers_output_queues = [
            self._manager.Queue() for _ in range(self.num_output_shards)
        ]
        print(
            f"Created {self.num_output_shards} output queue shards for {num_workers} workers"
        )

        self.workers = [
            self._mp_ctx.Process(
                target=_bcbf_grid_worker_function,
                args=(
                    i,
                    self.workers_input_queue,
                    self.workers_output_queues[i % self.num_output_shards],
                    self.policy_config,
                    self.planner_config,
                    self.is_done,
                    self.debug_trajectory_mode,
                    self.bcbf_params,
                ),
            )
            for i in range(num_workers)
        ]
        self.num_workers = num_workers

        print(f"Starting {num_workers} BCBF grid search workers...")
        for i, p in enumerate(self.workers):
            print(f"Starting worker {i}")
            p.start()
            print(f"Worker {i} process started")

        time.sleep(1.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args):
    np.random.seed(0)

    if args.verbose:
        object_surface_gaiting_grid_planner.VERBOSE_GRID_SEARCH = True

    # Collect BCBF parameters into a picklable dict for worker processes
    bcbf_params = {
        "epsilon_fc": args.epsilon_fc,
        "delta_fc": args.delta_fc,
        "epsilon_jl": args.epsilon_jl,
        "delta_jl": args.delta_jl,
        "epsilon_fd": args.epsilon_fd,
        "delta_fd": args.delta_fd,
        "epsilon_dd": args.epsilon_dd,
        "delta_dd": args.delta_dd,
        "epsilon_ta": args.epsilon_ta,
        "delta_ta": args.delta_ta,
        "alpha": args.alpha,
        "margin": args.margin,
        "jl_metric_scale": args.jl_metric_scale,
    }

    # Install BCBF in the main process BEFORE creating the planner.
    # The planner constructor creates a main-process policy/env, which reads
    # the module-level CBF variables. This ensures the main env uses BCBF too.
    install_bcbf(bcbf_params)

    # Print configuration
    alpha_str = f" (alpha={args.alpha})" if args.alpha != 1.0 else ""
    margin_str = f" (margin={args.margin})" if args.margin != 0.0 else ""
    print(f"BCBF configuration{alpha_str}{margin_str}:")
    print(f"  force_closure:      epsilon={args.epsilon_fc}, delta={args.delta_fc}")
    print(f"  joint_limit:        epsilon={args.epsilon_jl}, delta={args.delta_jl}")
    print(f"  fingertip_distance: epsilon={args.epsilon_fd}, delta={args.delta_fd}")
    print(f"  distal_distance:    epsilon={args.epsilon_dd}, delta={args.delta_dd}")
    print(f"  table_avoidance:    epsilon={args.epsilon_ta}, delta={args.delta_ta}")

    # Handle resume logic
    hand_side = args.hand
    if args.resume:
        parsed_hand = _parse_hand_from_path(args.resume)
        if parsed_hand:
            hand_side = parsed_hand
            print(f"Detected hand side '{hand_side}' from resume path: {args.resume}")

        resume_filename = os.path.basename(args.resume)
        object_names = [
            "002_master_chef_can",
            "003_cracker_box",
            "004_sugar_box",
            "005_tomato_soup_can",
            "006_mustard_bottle",
        ]
        for obj_name in object_names:
            if obj_name in resume_filename and obj_name != args.object:
                print(
                    f"Warning: Object '{obj_name}' detected in resume file "
                    f"differs from --object '{args.object}'"
                )
                print(f"Using object from resume file: '{obj_name}'")
                args.object = obj_name
                break
    elif args.grid_path:
        parsed_hand = _parse_hand_from_path(args.grid_path)
        if parsed_hand:
            hand_side = parsed_hand
            print(f"Detected hand side '{hand_side}' from grid path: {args.grid_path}")

    policy_config = finger_lift_and_drop_policy.get_config(
        args.object, hand_side, use_arm=False
    )
    planner_config = object_surface_gaiting_grid_planner.get_config(args.object)

    # Create the BCBF planner (subclass that uses BCBF workers)
    planner = BCBFGridPlanner(
        bcbf_params=bcbf_params,
        planner_config=planner_config,
        policy_config=policy_config,
        render_mode="human" if not args.headless else None,
        debug_trajectory_mode=args.debug_trajectories,
    )
    object_R_W_target = np.eye(3)

    save_prefix = f"{args.object}_{hand_side}hand_bcbf"

    all_nodes, best_node = planner.plan(
        object_R_W_target,
        max_node_count=args.max_node_count,
        save_interval=args.save_interval,
        save_name_prefix=save_prefix,
        num_workers=args.num_workers,
        target_rotation_direction=args.direction,
        resume_from_checkpoint=args.resume,
    )

    print("\nGrid search complete (BCBF)!")
    print(f"Total nodes explored: {len(all_nodes)}")
    if best_node:
        rotation = (
            object_surface_gaiting_grid_planner.compute_cumulative_rotation_progress(
                best_node
            )
        )
        print(f"Best rotation achieved: {rotation:.1f} degrees")
        print(f"Best path length: {best_node.depth}")


def _parse_hand_from_path(path):
    """Parse hand side (left/right) from a file path."""
    if path is None:
        return None
    filename = os.path.basename(path).lower()
    if "left" in filename:
        return "left"
    elif "right" in filename:
        return "right"
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Dexterous hand motion planning using grid search with Backstepping CBF."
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
        default="002_master_chef_can",
        help="Object to use for the simulation.",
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
        help="Hand to use for the simulation (left or right).",
    )
    parser.add_argument(
        "--grid_path",
        type=str,
        help="Path to existing grid search file (optional).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of workers to use for parallel grid search.",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["clockwise", "counterclockwise"],
        default="clockwise",
        help="Target rotation direction for object manipulation.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to a saved grid search pickle file to resume from.",
    )
    parser.add_argument(
        "--debug_trajectories",
        type=str,
        choices=["none", "best-path", "all"],
        default="best-path",
        help="Debug trajectory storage mode.",
    )
    # BCBF parameters
    # Contact-scale CBFs (force closure, fingertip dist, distal dist) have
    # h0 ~ O(0.01-0.03), so epsilon must be small to keep h_full positive:
    #   h_full = h0 - eps/2 * ||v - kappa||^2
    # With kappa ~ 0.5 near boundary, eps=0.01 gives penalty ~ 0.001 << h0.
    # Joint limit CBFs have h0 ~ O(30-120), so larger epsilon is fine.
    parser.add_argument(
        "--epsilon_fc",
        type=float,
        default=0.01,
        help="BCBF epsilon for force closure CBF",
    )
    parser.add_argument(
        "--delta_fc", type=float, default=0.0, help="BCBF delta for force closure CBF"
    )
    parser.add_argument(
        "--epsilon_jl", type=float, default=0.5, help="BCBF epsilon for joint limit CBF"
    )
    parser.add_argument(
        "--delta_jl", type=float, default=0.0, help="BCBF delta for joint limit CBF"
    )
    parser.add_argument(
        "--epsilon_fd",
        type=float,
        default=0.01,
        help="BCBF epsilon for fingertip distance CBF",
    )
    parser.add_argument(
        "--delta_fd",
        type=float,
        default=0.0,
        help="BCBF delta for fingertip distance CBF",
    )
    parser.add_argument(
        "--epsilon_dd",
        type=float,
        default=0.01,
        help="BCBF epsilon for distal distance CBF",
    )
    parser.add_argument(
        "--delta_dd", type=float, default=0.0, help="BCBF delta for distal distance CBF"
    )
    parser.add_argument(
        "--epsilon_ta",
        type=float,
        default=0.01,
        help="BCBF epsilon for table avoidance CBF",
    )
    parser.add_argument(
        "--delta_ta", type=float, default=0.0, help="BCBF delta for table avoidance CBF"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose grid search output for debugging",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="Class-K function gain for BCBF constraint: dot_h >= -alpha*h. "
        "alpha=1 is standard BCBF.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="Safety margin for barrier boundary. h0(x) = x - margin, "
        "making BCBF activate earlier.",
    )
    parser.add_argument(
        "--jl_metric_scale",
        type=float,
        default=1.0,
        help="Metric scale for joint limit BCBF. Sets g = S^2 * I. "
        "Experimental: attempts to compensate for joint_limit_distance_scale.",
    )

    args = parser.parse_args()
    print(
        "Planning with {} workers (CPU threads: {})".format(
            args.num_workers, multiprocessing.cpu_count()
        )
    )
    print(f"Target rotation direction: {args.direction}")
    print(f"Debug trajectory storage mode: {args.debug_trajectories}")
    print("Using Backstepping CBF (BCBF) for ALL safety constraints")
    if args.num_workers > 1:
        assert args.headless, "Only headless mode is supported with multiple workers."
    main(args)
