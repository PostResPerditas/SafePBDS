"""Paper experiments for the 7-DOF Panda arm (TRO25).

Unified experiment covering safety, composition, steering, and homotopy:

  1. Representative runs: ori-only and full-pose tracking x CBF configs
     (full CBFs, no obstacle CBF).
  2. Autonomous recovery: u=0 action matches no-action policy (Theorem 1).
  3. Homotopy steering: +/-u on waist joint steers left/right of obstacle.
  4. Statistical sweep: randomized scenarios for aggregate statistics.

Goal pose, obstacle geometry, durations, timestep, and homotopy steering
parameters are FIXED module constants near the top of this file (see the
"Paper experiment configuration" block).  No CLI flag overrides them; to
regenerate different data you must edit those constants.

Data is saved to .npz files; plotting is decoupled.

Interactive mode replays any saved scenario in the MuJoCo viewer:
    python run_7dof_paper_experiments.py view <path.npz>

Headless mode:
    MUJOCO_GL=egl python run_7dof_paper_experiments.py run --n-sweep 50
"""

import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from safepbds.systems.mujoco_panda_pose import (
    MuJoCoPandaPose,
    PandaPoseManifoldType,
)
from safepbds.pbds.pbds_task import PBDS, AttractorPBDSTask, ActionTask
from safepbds.utils.panda_utils import (
    create_s3_tasks,
    create_pose_tasks,
    make_r3_attractor_f,
)
from safepbds.utils.s3_utils import s3_geodesic_distance_torch

DTYPE = torch.float64

# Safety body links for obstacle avoidance CBFs
SAFETY_BODIES = ["panda-link4", "panda-link5", "panda-link6"]

# Joint limit barrier margin (matches existing code)
JL_MARGIN = 0.05

# Position error scale: 1cm (0.01m) maps to 0.1 in task space,
# comparable to ~0.1 rad chord distance for orientation.
POS_ERROR_SCALE = 10.0

# ============================================================================
# Paper experiment configuration
# ----------------------------------------------------------------------------
# All knobs that affect the saved .npz outputs are declared here as fixed
# module constants.  No CLI flag, default arg, or factory function is
# permitted to override them.  Changing the data requires editing this block.
# Nomenclature:
#   "orientation"   = S^3 tracking  (ori_*.npz)
#   "position"      = R^3 tracking  (homotopy_*.npz, position-only)
#   "pose"          = position + orientation, 6-DOF  (pose_*.npz)
# ============================================================================

# --- Simulation timestep & per-run duration budget ---
DT = 0.002
MAX_DURATION_TRACKING = 15.0  # ori_*, pose_*, auto_u0
MAX_DURATION_HOMOTOPY = 20.0  # homotopy_*

# --- Goal pose (position + orientation) ---
# Goal position is the endpoint of the orientation-only no-obs trajectory,
# chosen so the straight line from home to goal passes through the obstacle.
GOAL_POSITION = torch.tensor([0.3758, 0.2652, 0.2593], dtype=DTYPE)
# Goal orientation is the home EE rotation pre-multiplied by this Euler XYZ delta.
GOAL_ORIENTATION_EULER_XYZ_DEG = (45.0, 60.0, 90.0)

# --- Obstacle for orientation-only and pose-tracking runs ---
# Placed in the EE swept volume so the no-obs run violates the boundary.
OBS_TRACKING_POSITION = torch.tensor([0.45, 0.12, 0.40], dtype=DTYPE)
OBS_TRACKING_RADIUS = 0.10

# --- Obstacle for homotopy (position-only) runs ---
# Placed in the forearm workspace so different arm homotopy classes navigate
# around it while the EE converges to the same position goal.
OBS_HOMOTOPY_POSITION = torch.tensor([0.38, 0.10, 0.52], dtype=DTYPE)
OBS_HOMOTOPY_RADIUS = 0.10

# --- Homotopy steering action (transient null-space torque on waist joint) ---
HOMOTOPY_STEER_JOINT = 0
HOMOTOPY_STEER_MAGNITUDE = 15.0
HOMOTOPY_STEER_DURATION_S = 3.5
ACTION_WEIGHT = 2.0

# --- Convergence / stuck-detection / acceleration limits ---
# These affect when a run terminates and therefore the saved trajectory
# length, outcome label, and reported convergence_time.
CONV_POS_TOL = 0.01
CONV_QUAT_TOL = 0.02
CONV_VEL_TOL = 0.02
STUCK_ERR_TOL = 0.1
PATIENCE_STEPS = 100
DDOT_SIGMA_MAX = 50.0


def _scaled_r3_attractor_f(goal_pos, scale=POS_ERROR_SCALE, dtype=DTYPE):
    """Wrap make_r3_attractor_f with a scalar multiplier on the output."""
    base_f = make_r3_attractor_f(goal_pos, dtype=dtype)

    def f(x):
        return scale * base_f(x)

    return f


def _scaled_r3_attractor_f_dynamic(goal_state, scale=POS_ERROR_SCALE, dtype=DTYPE):
    """Dynamic R3 attractor that reads goal_state['pos'] at each call."""

    def f(x):
        gn = torch.tensor(goal_state["pos"], dtype=dtype)
        return scale * torch.norm(x.flatten() - gn).view(1)

    return f


# ============================================================================
# Core infrastructure
# ============================================================================


def _make_goal_orientation_quat(system):
    """Goal orientation = home EE rotation pre-multiplied by the fixed delta."""
    q_init = system.get_ee_orientation_quat()
    R_init = R.from_quat(
        [
            q_init[1].item(),
            q_init[2].item(),
            q_init[3].item(),
            q_init[0].item(),
        ]
    )  # scipy xyzw
    R_delta = R.from_euler("xyz", GOAL_ORIENTATION_EULER_XYZ_DEG, degrees=True)
    R_goal = R_delta * R_init
    q = R_goal.as_quat()  # xyzw
    return torch.tensor([q[3], q[0], q[1], q[2]], dtype=DTYPE)


def compute_joint_limit_h(sigma, q_min, q_max, margin=JL_MARGIN):
    """h_k = (q_k - q_min_m)(q_max_m - q_k) for each joint."""
    if isinstance(sigma, torch.Tensor):
        sigma = sigma.detach().numpy()
    sigma = np.asarray(sigma).flatten()
    n = len(sigma)
    h = np.zeros(n)
    for k in range(n):
        lo = q_min[k] + margin
        hi = q_max[k] - margin
        h[k] = (sigma[k] - lo) * (hi - sigma[k])
    return h


def compute_obstacle_h(system):
    """Minimum signed distance from collision geometry to obstacle sphere.

    Uses mj_geomDistance via the system's distance_query_data.
    Returns array of per-geom distances (shape: num_collision_geoms,).
    """
    q = system.data.qpos[: system.nq].copy()
    _, per_geom = system.compute_min_geom_distance(q)
    return per_geom


def save_run_data(data, config, filepath):
    """Save run data and config to a .npz file."""
    save_dict = {}
    for key, val in data.items():
        save_dict[key] = np.array(val)
    # Store config as a serializable dict
    save_dict["config_keys"] = np.array(list(config.keys()))
    for k, v in config.items():
        if isinstance(v, (int, float, bool)):
            save_dict[f"config_{k}"] = np.array(v)
        elif isinstance(v, str):
            save_dict[f"config_{k}"] = np.array(v)
        elif isinstance(v, np.ndarray):
            save_dict[f"config_{k}"] = v
        elif isinstance(v, torch.Tensor):
            save_dict[f"config_{k}"] = v.numpy()
    np.savez_compressed(filepath, **save_dict)


def load_run_data(filepath):
    """Load run data from .npz file. Returns (data_dict, config_dict)."""
    loaded = np.load(filepath, allow_pickle=True)
    config_keys = loaded["config_keys"]
    config = {}
    for k in config_keys:
        k_str = str(k)
        val = loaded[f"config_{k_str}"]
        if val.ndim == 0:
            config[k_str] = val.item()
        else:
            config[k_str] = val
    data = {}
    for k in loaded.files:
        if k == "config_keys" or k.startswith("config_"):
            continue
        data[k] = loaded[k]
    return data, config


# ============================================================================
# Simulation runner with convergence detection
# ============================================================================


def run_simulation(
    system,
    pbds,
    max_duration,
    goal_quat=None,
    goal_pos=None,
    action_fn=None,
    obstacle_pos=None,
    obstacle_radius=None,
):
    """Run the PBDS control loop until converged, stuck, or max_duration.

    Convergence and acceleration thresholds come from the module constants
    (CONV_*, STUCK_*, PATIENCE_STEPS, DDOT_SIGMA_MAX); they are fixed for
    the paper experiments and are not arguments of this function.

    Termination conditions (checked every PATIENCE_STEPS steps):
      - CONVERGED: all active errors below tolerance AND velocity is small,
        sustained for PATIENCE_STEPS consecutive steps.
      - STUCK: velocity is small but errors remain above tolerance,
        sustained for PATIENCE_STEPS consecutive steps.
      - TIMEOUT: max_duration reached.

    Returns:
        data: dict of logged arrays
        outcome: str in {"converged", "stuck", "timeout"}
        convergence_time: float (seconds), or None if not converged
    """
    dt = system.dt
    n_steps_max = int(max_duration / dt)
    acc_limit = DDOT_SIGMA_MAX * np.ones(system.nq)
    q_min, q_max = system.get_joint_limits()

    if goal_quat is not None:
        goal_q = goal_quat.to(DTYPE).flatten()
        goal_q = goal_q / torch.norm(goal_q)
    if goal_pos is not None:
        goal_p = goal_pos.to(DTYPE).flatten()

    data = {
        "joint_pos": [],
        "joint_vel": [],
        "ee_pos": [],
        "ee_quat": [],
        "pos_err": [],
        "quat_dist": [],
        "joint_limit_h": [],
        "obstacle_h": [],
        "ddot_sigma": [],
        "qp_solve_time": [],
    }
    if action_fn is not None:
        data["commanded_action"] = []

    outcome = "timeout"
    convergence_time = None
    converged_count = 0
    stuck_count = 0

    for step in range(n_steps_max):
        sigma = system.get_sigma()
        dot_sigma = system.get_sigma_dot()

        # Build action dict if applicable
        actions_dict = None
        if action_fn is not None:
            actions_dict, u_cmd = action_fn(step, sigma, dot_sigma)
            data["commanded_action"].append(u_cmd.copy())

        t_start = time.time()
        ddot_sigma = pbds.compute_ddot_sigma_via_qp(
            sigma,
            dot_sigma,
            suppress_qp_failure=True,
            ddot_sigma_max=acc_limit,
            ddot_sigma_min=-acc_limit,
            use_direct_qp=True,
            actions_dict=actions_dict,
        )
        qp_time = time.time() - t_start

        if ddot_sigma is None:
            ddot_sigma = torch.zeros(system.nq, dtype=DTYPE)

        system.step(ddot_sigma.detach().numpy(), use_inverse_dynamics=True)
        pbds.clear_cache()

        # --- Log ---
        ee_pos = system.get_ee_position()
        q_ee = system.get_ee_orientation_quat()

        data["joint_pos"].append(sigma.detach().numpy().copy())
        data["joint_vel"].append(dot_sigma.detach().numpy().copy())
        data["ee_pos"].append(ee_pos.detach().numpy().copy())
        data["ee_quat"].append(q_ee.detach().numpy().copy())
        data["ddot_sigma"].append(ddot_sigma.detach().numpy().copy())
        data["qp_solve_time"].append(qp_time)

        # Task errors
        p_err = torch.norm(ee_pos - goal_p).item() if goal_pos is not None else 0.0
        q_dist = (
            s3_geodesic_distance_torch(q_ee, goal_q).item()
            if goal_quat is not None
            else 0.0
        )
        data["pos_err"].append(p_err)
        data["quat_dist"].append(q_dist)

        # Safety values
        h_jl = compute_joint_limit_h(sigma, q_min, q_max)
        data["joint_limit_h"].append(h_jl)

        if obstacle_pos is not None:
            h_obs = compute_obstacle_h(system)
            data["obstacle_h"].append(h_obs)
        else:
            data["obstacle_h"].append(np.array([]))

        # --- Convergence / stuck detection ---
        vel_norm = np.linalg.norm(dot_sigma.detach().numpy())
        errors_small = True
        if goal_pos is not None and p_err > CONV_POS_TOL:
            errors_small = False
        if goal_quat is not None and q_dist > CONV_QUAT_TOL:
            errors_small = False

        vel_small = vel_norm < CONV_VEL_TOL

        if errors_small and vel_small:
            converged_count += 1
            stuck_count = 0
            if converged_count >= PATIENCE_STEPS:
                outcome = "converged"
                convergence_time = step * dt
                if step % 500 == 0 or outcome == "converged":
                    _print_status(step, n_steps_max, p_err, q_dist, vel_norm)
                break
        elif vel_small and not errors_small:
            # Also check that errors aren't stuck (above STUCK_ERR_TOL)
            stuck_above = False
            if goal_pos is not None and p_err > STUCK_ERR_TOL:
                stuck_above = True
            if goal_quat is not None and q_dist > STUCK_ERR_TOL:
                stuck_above = True
            if stuck_above:
                stuck_count += 1
                converged_count = 0
                if stuck_count >= PATIENCE_STEPS:
                    outcome = "stuck"
                    if step % 500 == 0 or outcome == "stuck":
                        _print_status(step, n_steps_max, p_err, q_dist, vel_norm)
                    break
            else:
                # Velocity is small, errors are between CONV_*_TOL and
                # STUCK_ERR_TOL -- close to converged, keep going
                stuck_count = 0
                converged_count += 1
                if converged_count >= PATIENCE_STEPS:
                    outcome = "converged"
                    convergence_time = step * dt
                    break
        else:
            converged_count = 0
            stuck_count = 0

        if step % 500 == 0:
            _print_status(step, n_steps_max, p_err, q_dist, vel_norm)

    # Convert to arrays
    for key in data:
        arr = data[key]
        if len(arr) > 0 and isinstance(arr[0], np.ndarray):
            data[key] = np.array(arr)
        else:
            data[key] = np.array(arr)

    return data, outcome, convergence_time


def _print_status(step, n_steps_max, p_err, q_dist, vel_norm):
    parts = []
    if q_dist > 0:
        parts.append(f"quat={q_dist:.4f}")
    if p_err > 0:
        parts.append(f"pos={p_err:.4f}")
    parts.append(f"|v|={vel_norm:.4f}")
    print(f"  Step {step}/{n_steps_max}: {', '.join(parts)}")


# ============================================================================
# Random scenario sampling
# ============================================================================


def sample_random_scenario(system, seed, include_obstacle=True):
    """Sample a random (goal_quat, goal_pos, obstacle_pos) within feasible workspace.

    Strategy:
      - goal_quat: random rotation of 30-150 deg about a random axis from home
      - goal_pos: home EE pos + random offset (up to 0.2m per axis),
        clamped to a conservative workspace box
      - obstacle: placed roughly between start and goal EE positions,
        with random perpendicular offset.  Rejected and re-sampled if any
        safety body starts inside the obstacle (h_obs < margin at t=0).

    Returns dict with keys: goal_quat, goal_pos, obstacle_pos, obstacle_radius, seed
    """
    rng = np.random.RandomState(seed)

    # Sample goal orientation: random axis, random angle 30-150 deg
    axis = rng.randn(3)
    axis = axis / np.linalg.norm(axis)
    angle_deg = rng.uniform(30, 150)
    q_init = system.get_ee_orientation_quat()
    R_init = R.from_quat(
        [
            q_init[1].item(),
            q_init[2].item(),
            q_init[3].item(),
            q_init[0].item(),
        ]
    )
    R_goal = R.from_rotvec(np.radians(angle_deg) * axis) * R_init
    q = R_goal.as_quat()  # xyzw
    goal_quat = torch.tensor([q[3], q[0], q[1], q[2]], dtype=DTYPE)

    # Sample goal position: offset from home within conservative workspace
    ee_home = system.get_ee_position().detach().numpy()
    offset = rng.uniform(-0.18, 0.18, size=3)
    goal_pos_np = ee_home + offset
    # Clamp to conservative workspace box (Panda reach ~0.85m)
    goal_pos_np[0] = np.clip(goal_pos_np[0], 0.15, 0.75)  # x: forward
    goal_pos_np[1] = np.clip(goal_pos_np[1], -0.4, 0.4)  # y: lateral
    goal_pos_np[2] = np.clip(goal_pos_np[2], 0.15, 0.85)  # z: height
    goal_pos = torch.tensor(goal_pos_np, dtype=DTYPE)

    scenario = {
        "goal_quat": goal_quat,
        "goal_pos": goal_pos,
        "seed": seed,
    }

    if include_obstacle:
        # Place obstacle, guaranteeing no collision geometry overlap at t=0.
        min_init_clearance = 0.05  # at least 5cm clearance at t=0
        obs_radius = 0.08

        while True:
            midpoint = (ee_home + goal_pos_np) / 2.0
            perturb = rng.uniform(-0.20, 0.20, size=3)
            obs_pos_np = midpoint + perturb
            obs_pos_np[2] = np.clip(obs_pos_np[2], 0.2, 0.8)

            system.set_obstacle(obs_pos_np, obs_radius)
            min_d, _ = system.compute_min_geom_distance(system.data.qpos[: system.nq])
            if min_d >= min_init_clearance:
                break

        scenario["obstacle_pos"] = torch.tensor(obs_pos_np, dtype=DTYPE)
        scenario["obstacle_radius"] = obs_radius
    else:
        scenario["obstacle_pos"] = None
        scenario["obstacle_radius"] = None

    return scenario


# ============================================================================
# System + PBDS builders
# ============================================================================


def _create_system(dt, safety_bodies=None):
    if safety_bodies is None:
        safety_bodies = SAFETY_BODIES
    system = MuJoCoPandaPose(
        dt=dt,
        render_mode=None,
        safety_body_names=safety_bodies,
        dtype=DTYPE,
    )
    system.reset(keyframe="home")
    return system


def _build_full_pbds(
    system,
    goal_quat,
    goal_pos=None,
    obstacle_pos=None,
    obstacle_radius=None,
    cbf_type="ecbf",
    with_action=False,
    action_weight=0.1,
    position_only=False,
):
    """Build PBDS with orientation + optional position attractor, damping,
    joint limit CBFs, optional obstacle CBFs, optional action task.

    If position_only=True, only position attractor/damping are used (no
    orientation tasks), giving maximum redundancy for null-space steering.
    """
    if goal_pos is not None:
        pbds_tasks, cbf_tasks, _ = create_pose_tasks(
            system=system,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            obstacle_pos=obstacle_pos,
            obstacle_radius=obstacle_radius,
            cbf_type=cbf_type,
        )
        # Scale position error so meters become comparable to radians.
        # Also scale PositionDamping weight by scale^2 to preserve the
        # attractor/damping ratio (error scaling squares in the QP cost).
        for task in pbds_tasks:
            if task.name == "PositionAttractor":
                task.update_f(_scaled_r3_attractor_f(goal_pos))
            elif task.name == "PositionDamping":
                task.w_scale *= POS_ERROR_SCALE**2
        if position_only:
            pbds_tasks = [t for t in pbds_tasks if "Orientation" not in t.name]
    else:
        pbds_tasks, cbf_tasks, _ = create_s3_tasks(
            system=system,
            goal_quat=goal_quat,
            obstacle_pos=obstacle_pos,
            obstacle_radius=obstacle_radius,
            cbf_type=cbf_type,
        )

    action_tasks = []
    if with_action:
        aw = action_weight
        # 1-DoF control task map: project onto the waist joint q_1 only.
        # Matches the experimental action injection (single-joint torque)
        # and avoids overstating the action-space dimension.
        steer_joint = HOMOTOPY_STEER_JOINT
        action_tasks.append(
            ActionTask(
                f=lambda sigma, j=steer_joint: sigma.flatten()[j : j + 1],
                name="NullSpaceSteer",
                parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                w_function=lambda x, dot_x: aw * torch.eye(1, dtype=x.dtype),
                n=1,
            )
        )

    pbds = PBDS(
        tasks_list=pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
        action_tasks_list=action_tasks,
    )
    return pbds


# ============================================================================
# Experiment A: Safety + Composition + Task Dimensionality
# ============================================================================


def _run_single(
    dt,
    max_duration,
    goal_quat,
    goal_pos,
    obs_pos,
    obs_rad,
    cbf_config,
    with_action=False,
    action_weight=0.1,
    action_fn=None,
    position_only=False,
):
    """Run one scenario.

    cbf_config: "full" (all CBFs) or "no_obs" (no obstacle CBFs)
    position_only: If True, only R^3 position tracking (no orientation).
    """
    system = _create_system(dt=dt)

    # Always set obstacle geometry for distance logging, even if CBFs are off
    if obs_pos is not None:
        obs_np = obs_pos.numpy() if isinstance(obs_pos, torch.Tensor) else obs_pos
        system.set_obstacle(obs_np, obs_rad)

    if cbf_config == "full":
        pbds = _build_full_pbds(
            system,
            goal_quat,
            goal_pos,
            obs_pos,
            obs_rad,
            with_action=with_action,
            action_weight=action_weight,
            position_only=position_only,
        )
    elif cbf_config == "no_obs":
        pbds = _build_full_pbds(
            system,
            goal_quat,
            goal_pos,
            obstacle_pos=None,
            with_action=with_action,
            action_weight=action_weight,
            position_only=position_only,
        )
    data, outcome, conv_time = run_simulation(
        system,
        pbds,
        max_duration=max_duration,
        goal_quat=goal_quat,
        goal_pos=goal_pos,
        action_fn=action_fn,
        obstacle_pos=obs_pos,
        obstacle_radius=obs_rad,
    )

    data["q_min"], data["q_max"] = system.get_joint_limits()
    system.close()
    return data, outcome, conv_time


def _get_min_h_obs(data):
    h = data["obstacle_h"]
    if h.ndim == 2 and h.shape[1] > 0:
        return h.min()
    return float("nan")


def run_experiment(args):
    """Unified experiment: safety, composition, steering, and homotopy.

    Sections:
      1. Representative runs: ori-only and pose tracking x CBF configs
      2. Autonomous recovery: verify u=0 matches no-action (Theorem 1)
      3. Homotopy steering: +/-u on joint 1 steers left/right of obstacle
      4. Statistical sweep: randomized scenarios (if n_sweep > 0)
    """
    print("=" * 70)
    print("REPRESENTATIVE RUNS: Safety + Composition")
    print("=" * 70)

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    system_tmp = _create_system(dt=DT)
    goal_quat = _make_goal_orientation_quat(system_tmp)
    system_tmp.close()

    obs_track_pos = OBS_TRACKING_POSITION
    obs_track_rad = OBS_TRACKING_RADIUS

    # --- Representative runs ---
    # Orientation-only and pose tracking share the same obstacle.
    # Format: (tag, goal_quat, goal_pos, cbf_config)
    runs = [
        ("ori_full", goal_quat, None, "full"),
        ("ori_no_obs", goal_quat, None, "no_obs"),
        ("pose_full", goal_quat, GOAL_POSITION, "full"),
        ("pose_no_obs", goal_quat, GOAL_POSITION, "no_obs"),
    ]

    for tag, goal_q, goal_p, cbf_cfg in runs:
        print(f"\n  {tag} (cbf={cbf_cfg})")
        data, outcome, conv_time = _run_single(
            DT,
            MAX_DURATION_TRACKING,
            goal_q,
            goal_p,
            obs_track_pos,
            obs_track_rad,
            cbf_cfg,
        )
        config = {
            "tag": tag,
            "cbf_config": cbf_cfg,
            "outcome": outcome,
            "convergence_time": conv_time if conv_time else -1.0,
            "dt": DT,
            "obstacle_pos": obs_track_pos.numpy(),
            "obstacle_radius": obs_track_rad,
            "goal_quat": goal_q.numpy(),
        }
        if goal_p is not None:
            config["goal_pos"] = goal_p.numpy()
        save_run_data(data, config, os.path.join(out_dir, f"{tag}.npz"))

        min_h_obs = _get_min_h_obs(data)
        min_h_jl = data["joint_limit_h"].min()
        print(
            f"    outcome={outcome}, min_h_obs={min_h_obs:.4f}, min_h_jl={min_h_jl:.4f}"
        )

    # ---- Autonomous recovery (Theorem 1) ----
    # Compare ori_full (no action task) against steered system with u=0.
    print("\n" + "=" * 70)
    print("AUTONOMOUS RECOVERY (Theorem 1)")
    print("=" * 70)

    shared_ori_config = {
        "dt": DT,
        "goal_quat": goal_quat.numpy(),
        "obstacle_pos": obs_track_pos.numpy(),
        "obstacle_radius": obs_track_rad,
    }

    # Load ori_full as the no-action baseline (already saved above)
    data_a = load_run_data(os.path.join(out_dir, "ori_full.npz"))[0]

    def zero_action(step, sigma, dot_sigma):
        u = np.zeros((1, 1))
        return {"NullSpaceSteer": u}, u.flatten()

    data_b, out_b, _ = _run_single(
        DT,
        MAX_DURATION_TRACKING,
        goal_quat,
        None,
        obs_track_pos,
        obs_track_rad,
        "full",
        with_action=True,
        action_weight=ACTION_WEIGHT,
        action_fn=zero_action,
    )

    n_common = min(len(data_a["ddot_sigma"]), len(data_b["ddot_sigma"]))
    ddot_diff = data_a["ddot_sigma"][:n_common] - data_b["ddot_sigma"][:n_common]
    max_diff = np.max(np.linalg.norm(ddot_diff.reshape(n_common, -1), axis=1))
    print(f"  max ||ddot_sigma_A - ddot_sigma_B|| = {max_diff:.2e}")

    save_run_data(
        data_b,
        {
            **shared_ori_config,
            "experiment": "auto_u0",
            "outcome": out_b,
            "max_accel_diff": float(max_diff),
        },
        os.path.join(out_dir, "auto_u0.npz"),
    )

    # ---- Homotopy steering (position-only R^3 tracking) ----
    # Position-only (3-DOF) on a 7-DOF arm gives 4 redundant DOFs.
    # The obstacle is placed in the forearm workspace so different arm
    # configurations (homotopy classes) navigate around it while the EE
    # converges to the same position goal.
    print("\n" + "=" * 70)
    print("HOMOTOPY STEERING (position-only R^3)")
    print("=" * 70)

    homotopy_config = {
        "dt": DT,
        "goal_quat": goal_quat.numpy(),
        "goal_pos": GOAL_POSITION.numpy(),
        "obstacle_pos": OBS_HOMOTOPY_POSITION.numpy(),
        "obstacle_radius": OBS_HOMOTOPY_RADIUS,
        "position_only": True,
    }

    print("\n  autonomous (position-only, u=0)")
    data_auto, out_auto, _ = _run_single(
        DT,
        MAX_DURATION_HOMOTOPY,
        goal_quat,
        GOAL_POSITION,
        OBS_HOMOTOPY_POSITION,
        OBS_HOMOTOPY_RADIUS,
        "full",
        position_only=True,
    )
    save_run_data(
        data_auto,
        {
            **homotopy_config,
            "tag": "homotopy_auto",
            "outcome": out_auto,
        },
        os.path.join(out_dir, "homotopy_auto.npz"),
    )
    print(f"    min_h_obs={_get_min_h_obs(data_auto):.4f}")

    for label, sign in [("left", +1), ("right", -1)]:
        print(
            f"\n  {label} (u[{HOMOTOPY_STEER_JOINT}] = "
            f"{sign * HOMOTOPY_STEER_MAGNITUDE:.0f})"
        )

        steer_steps = int(HOMOTOPY_STEER_DURATION_S / DT)

        def make_action(s=sign, m=HOMOTOPY_STEER_MAGNITUDE, n_steer=steer_steps):
            def fn(step, sigma, dot_sigma):
                u = np.zeros((1, 1))
                if step < n_steer:
                    u[0] = s * m
                return {"NullSpaceSteer": u}, u.flatten()

            return fn

        data_h, out_h, _ = _run_single(
            DT,
            MAX_DURATION_HOMOTOPY,
            goal_quat,
            GOAL_POSITION,
            OBS_HOMOTOPY_POSITION,
            OBS_HOMOTOPY_RADIUS,
            "full",
            with_action=True,
            action_weight=ACTION_WEIGHT,
            action_fn=make_action(),
            position_only=True,
        )

        min_h_obs = _get_min_h_obs(data_h)
        print(f"    min_h_obs={min_h_obs:.4f}")

        save_run_data(
            data_h,
            {
                **homotopy_config,
                "tag": f"homotopy_{label}",
                "outcome": out_h,
                "steer_joint": HOMOTOPY_STEER_JOINT,
                "steer_magnitude": float(sign * HOMOTOPY_STEER_MAGNITUDE),
            },
            os.path.join(out_dir, f"homotopy_{label}.npz"),
        )

    # --- Statistical sweep (ori-only, full vs no_obs) ---
    n_sweep = args.n_sweep
    if n_sweep > 0:
        sweep_dir = os.path.join(out_dir, "sweep")
        os.makedirs(sweep_dir, exist_ok=True)

        # Build list of (seed, cbf_cfg) jobs
        jobs = []
        for cbf_cfg in ["full", "no_obs"]:
            for i in range(n_sweep):
                jobs.append((1000 + i, cbf_cfg, DT, MAX_DURATION_TRACKING, sweep_dir))

        n_workers = (
            args.n_workers if args.n_workers > 0 else multiprocessing.cpu_count()
        )
        n_workers = min(n_workers, len(jobs))
        print(f"\n--- Sweep: {len(jobs)} jobs on {n_workers} workers ---")
        with multiprocessing.Pool(n_workers) as pool:
            results = pool.map(_run_sweep_job, jobs)

        for seed, cbf_cfg, outcome, min_h_obs in results:
            print(f"  seed={seed} {cbf_cfg}: {outcome}, min_h_obs={min_h_obs:.4f}")

        _print_sweep_table(sweep_dir)


def _run_sweep_job(args_tuple):
    """Worker function for parallel sweep. Must be top-level for pickling."""
    seed, cbf_cfg, dt, max_dur, sweep_dir = args_tuple
    sys_tmp = _create_system(dt=dt)
    sc = sample_random_scenario(sys_tmp, seed, include_obstacle=True)
    sys_tmp.close()

    data, outcome, conv_time = _run_single(
        dt,
        max_dur,
        sc["goal_quat"],
        None,
        sc["obstacle_pos"],
        sc["obstacle_radius"],
        cbf_cfg,
    )
    config = {
        "cbf_config": cbf_cfg,
        "outcome": outcome,
        "convergence_time": conv_time if conv_time else -1.0,
        "dt": dt,
        "seed": seed,
        "obstacle_pos": sc["obstacle_pos"].numpy(),
        "obstacle_radius": sc["obstacle_radius"],
        "goal_quat": sc["goal_quat"].numpy(),
    }
    filepath = os.path.join(sweep_dir, f"sweep_{cbf_cfg}_seed{seed}.npz")
    save_run_data(data, config, filepath)
    min_h_obs = _get_min_h_obs(data)
    return (seed, cbf_cfg, outcome, min_h_obs)


def _print_sweep_table(sweep_dir):
    """Print aggregate sweep statistics."""
    results = {}
    for fname in sorted(os.listdir(sweep_dir)):
        if not fname.endswith(".npz"):
            continue
        data, config = load_run_data(os.path.join(sweep_dir, fname))
        cbf_cfg = str(config["cbf_config"])
        if cbf_cfg not in results:
            results[cbf_cfg] = []
        min_h_obs = _get_min_h_obs(data)
        results[cbf_cfg].append(
            {
                "min_h_obs": min_h_obs,
                "violated": not np.isnan(min_h_obs) and min_h_obs < -1e-4,
                "converged": config["outcome"] == "converged",
                "conv_time": float(config["convergence_time"]),
                "mean_qp_ms": float(np.mean(data["qp_solve_time"])) * 1000,
            }
        )

    print("\n--- Sweep Summary ---")
    header = f"{'Config':<12} {'min h_obs':>10} {'#viol':>6} {'conv%':>6} {'mean conv(s)':>12} {'QP(ms)':>8}"
    print(header)
    print("-" * len(header))
    for cfg in ["full", "no_obs"]:
        rs = results.get(cfg, [])
        if not rs:
            continue
        n = len(rs)
        vals = [r["min_h_obs"] for r in rs if not np.isnan(r["min_h_obs"])]
        min_h = min(vals) if vals else float("nan")
        viol = sum(r["violated"] for r in rs)
        conv = sum(r["converged"] for r in rs) / n * 100
        ct = [r["conv_time"] for r in rs if r["converged"]]
        mc = np.mean(ct) if ct else float("nan")
        qp = np.mean([r["mean_qp_ms"] for r in rs])
        label = "Full CBFs" if cfg == "full" else "No obs CBF"
        print(
            f"{label:<12} {min_h:>10.4f} {viol:>6d} {conv:>5.1f}% {mc:>12.3f} {qp:>8.2f}"
        )


# ============================================================================
# Interactive viewer: replay saved .npz trajectories
# ============================================================================


def _make_axis_mat(direction):
    """Create a 3x3 rotation matrix where Z points along direction."""
    z = np.array(direction, dtype=np.float64)
    z = z / (np.linalg.norm(z) + 1e-12)
    # Pick an orthogonal vector for x
    if abs(z[0]) < 0.9:
        x = np.cross([1, 0, 0], z)
    else:
        x = np.cross([0, 1, 0], z)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def run_viewer(args):
    """Replay a saved .npz trajectory in the MuJoCo interactive viewer."""
    import mujoco as mj
    from mujoco import viewer as mj_viewer

    data, config = load_run_data(args.data_file)
    dt = float(config.get("dt", 0.002))

    joint_traj = data["joint_pos"]
    n_steps = len(joint_traj)
    print(f"Loaded {n_steps} steps from {args.data_file}")
    print(f"  dt={dt}, duration={n_steps * dt:.2f}s")
    print(f"  config: {config}")

    obs_pos = config.get("obstacle_pos", None)
    obs_rad = float(config.get("obstacle_radius", 0.1))
    has_obstacle = obs_pos is not None and not isinstance(obs_pos, str)
    if has_obstacle:
        obs_pos = np.array(obs_pos).flatten()

    # Goal orientation/position for coordinate axes visualization
    goal_quat = config.get("goal_quat", None)
    goal_pos = config.get("goal_pos", None)
    has_goal_quat = goal_quat is not None
    if has_goal_quat:
        goal_quat = np.array(goal_quat).flatten()  # wxyz
        # Convert wxyz to scipy rotation matrix
        R_goal = R.from_quat([goal_quat[1], goal_quat[2], goal_quat[3], goal_quat[0]])
        goal_rot_mat = R_goal.as_matrix()
    if goal_pos is not None:
        goal_pos = np.array(goal_pos).flatten()

    # Steering action info for visualization
    steer_joint = config.get("steer_joint", None)
    steer_magnitude = config.get("steer_magnitude", None)
    has_action = steer_joint is not None and steer_magnitude is not None
    if has_action:
        steer_joint = int(steer_joint)
        steer_magnitude = float(steer_magnitude)
        steer_duration = HOMOTOPY_STEER_DURATION_S
        steer_steps = int(steer_duration / dt)
        # Joint body IDs: joint k actuates panda-link(k+1), body id = k+3
        steer_joint + 3
        print(
            f"  Action: u[{steer_joint}] = {steer_magnitude:.1f} for {steer_duration}s"
        )

    safety_bodies = SAFETY_BODIES if has_obstacle else []
    system = MuJoCoPandaPose(
        dt=dt,
        render_mode=None,
        safety_body_names=safety_bodies,
        dtype=DTYPE,
    )
    if has_obstacle:
        system.set_obstacle(obs_pos, obs_rad)
    system.reset(qpos=joint_traj[0])

    # Track task type for visualization
    is_ori_only = has_goal_quat and goal_pos is None
    is_pos_only = bool(config.get("position_only", False))

    step_idx = [0]
    paused = [True]
    playback_speed = [1.0]

    def key_callback(key):
        if key == 32:  # SPACE
            paused[0] = not paused[0]
            print(
                f"  {'Paused' if paused[0] else 'Playing'} at step {step_idx[0]}/{n_steps}"
            )
        elif key == 259:  # BACKSPACE
            step_idx[0] = 0
            system.reset(qpos=joint_traj[0])
            print("  Reset to step 0")
        elif key == 262:  # RIGHT
            step_idx[0] = min(step_idx[0] + 50, n_steps - 1)
            system.reset(qpos=joint_traj[step_idx[0]])
        elif key == 263:  # LEFT
            step_idx[0] = max(step_idx[0] - 50, 0)
            system.reset(qpos=joint_traj[step_idx[0]])
        elif key == 46:  # PERIOD — speed up
            playback_speed[0] = min(playback_speed[0] * 2.0, 8.0)
            print(f"  Speed: {playback_speed[0]}x")
        elif key == 44:  # COMMA — slow down
            playback_speed[0] = max(playback_speed[0] / 2.0, 0.125)
            print(f"  Speed: {playback_speed[0]}x")

    print("\nControls: SPACE=play/pause  BACKSPACE=reset  LEFT/RIGHT=step  ,/.=speed")

    with mj_viewer.launch_passive(
        system.model, system.data, key_callback=key_callback
    ) as viewer:
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 135
        viewer.cam.lookat[:] = [0.3, 0, 0.4]

        # Hide default site visualization (yellow EE marker)
        # sitegroup controls visibility of site groups 0-5
        viewer.opt.sitegroup[:] = 0

        last_print = time.time()
        ee_pos_data = data.get("ee_pos")

        while viewer.is_running():
            step_start = time.time()

            if not paused[0] and step_idx[0] < n_steps - 1:
                step_idx[0] += 1
                system.reset(qpos=joint_traj[step_idx[0]])

            # Draw obstacle + trajectory trace
            viewer.user_scn.ngeom = 0
            idx = 0
            if has_obstacle and idx < len(viewer.user_scn.geoms):
                mj.mjv_initGeom(
                    viewer.user_scn.geoms[idx],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([obs_rad, 0, 0]),
                    obs_pos,
                    np.eye(3).flatten(),
                    np.array([1.0, 0.2, 0.2, 0.3]),
                )
                idx += 1

            if ee_pos_data is not None:
                trace_color = np.array([0.2, 0.4, 1.0, 0.5])
                for t in range(0, step_idx[0], 20):
                    if idx >= len(viewer.user_scn.geoms):
                        break
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.005, 0, 0]),
                        ee_pos_data[t],
                        np.eye(3).flatten(),
                        trace_color,
                    )
                    idx += 1

            # Draw coordinate axes for target and current EE orientation
            axis_len = 0.12
            axis_width = 0.006
            # Target: solid colors; Current EE: darker/muted colors
            target_colors = [
                np.array([1.0, 0.2, 0.2, 0.9]),  # X: red
                np.array([0.2, 1.0, 0.2, 0.9]),  # Y: green
                np.array([0.2, 0.2, 1.0, 0.9]),  # Z: blue
            ]
            ee_colors = [
                np.array([0.7, 0.0, 0.0, 0.7]),  # X: dark red
                np.array([0.0, 0.7, 0.0, 0.7]),  # Y: dark green
                np.array([0.0, 0.0, 0.7, 0.7]),  # Z: dark blue
            ]

            # Current EE position
            ee_pos_curr = system.get_ee_position().detach().numpy()

            if is_pos_only:
                # Position-only: just draw goal as a sphere
                if goal_pos is not None and idx < len(viewer.user_scn.geoms):
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.02, 0, 0]),
                        goal_pos,
                        np.eye(3).flatten(),
                        np.array([0.2, 1.0, 0.2, 0.8]),
                    )
                    idx += 1
            else:
                # Target orientation axes
                # For ori-only tasks, draw at current EE pos for comparison
                if has_goal_quat:
                    target_pos = ee_pos_curr if is_ori_only else goal_pos
                    for axis_idx in range(3):
                        if idx >= len(viewer.user_scn.geoms):
                            break
                        axis_dir = goal_rot_mat[:, axis_idx]
                        axis_mat = _make_axis_mat(axis_dir)
                        mj.mjv_initGeom(
                            viewer.user_scn.geoms[idx],
                            mj.mjtGeom.mjGEOM_ARROW,
                            np.array([axis_width, axis_width, axis_len]),
                            target_pos,
                            axis_mat.flatten(),
                            target_colors[axis_idx],
                        )
                        idx += 1

                # Current EE orientation axes
                ee_quat_curr = system.get_ee_orientation_quat().detach().numpy()
                R_ee = R.from_quat(
                    [ee_quat_curr[1], ee_quat_curr[2], ee_quat_curr[3], ee_quat_curr[0]]
                )
                ee_rot_mat = R_ee.as_matrix()
                for axis_idx in range(3):
                    if idx >= len(viewer.user_scn.geoms):
                        break
                    axis_dir = ee_rot_mat[:, axis_idx]
                    axis_mat = _make_axis_mat(axis_dir)
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_ARROW,
                        np.array([axis_width, axis_width, axis_len]),
                        ee_pos_curr,
                        axis_mat.flatten(),
                        ee_colors[axis_idx],
                    )
                    idx += 1

            # Action visualization: draw a curved arrow (arc of capsules)
            # around the joint axis to indicate torque, visible only while
            # the action is active.
            if has_action and step_idx[0] < steer_steps:
                joint_id = mj.mj_name2id(
                    system.model, mj.mjtObj.mjOBJ_JOINT, f"panda-joint{steer_joint + 1}"
                )
                joint_axis_local = system.model.jnt_axis[joint_id]
                body_id = system.model.jnt_bodyid[joint_id]
                body_rot = system.data.xmat[body_id].reshape(3, 3)
                axis_w = body_rot @ joint_axis_local
                axis_w = axis_w / np.linalg.norm(axis_w)
                # Place the arc between the joint body and its parent
                parent_bid = max(0, body_id - 1)
                parent_pos = system.data.xpos[parent_bid].copy()
                body_pos = system.data.xpos[body_id].copy()
                center = 0.6 * body_pos + 0.4 * parent_pos

                # Fixed world-frame basis perpendicular to joint axis.
                # The torque is constant in joint space, so the arc
                # doesn't rotate with the arm.
                up = np.array([0, 0, 1.0])
                if abs(np.dot(axis_w, up)) > 0.9:
                    up = np.array([1.0, 0, 0])
                u = np.cross(axis_w, up)
                u /= np.linalg.norm(u)
                v = np.cross(axis_w, u)

                sign = 1.0 if steer_magnitude > 0 else -1.0
                if steer_magnitude > 0:
                    action_color = np.array([0.2, 0.5, 1.0, 0.9])
                else:
                    action_color = np.array([1.0, 0.5, 0.0, 0.9])

                arc_radius = 0.12
                arc_sweep = sign * np.pi * 1.2  # ~215 degrees
                n_pts = 40
                bead_radius = 0.006
                angles = np.linspace(0, arc_sweep, n_pts)

                # Taper: beads grow toward the arrowhead
                for k, a in enumerate(angles):
                    if idx >= len(viewer.user_scn.geoms):
                        break
                    pt = center + arc_radius * (np.cos(a) * u + np.sin(a) * v)
                    r = bead_radius * (0.5 + 0.5 * k / (n_pts - 1))
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_SPHERE,
                        np.array([r, 0, 0]),
                        pt,
                        np.eye(3).flatten(),
                        action_color,
                    )
                    idx += 1

                # Arrowhead (cone) at the tip
                if idx < len(viewer.user_scn.geoms):
                    a_end = angles[-1]
                    p_end = center + arc_radius * (
                        np.cos(a_end) * u + np.sin(a_end) * v
                    )
                    tangent = (-np.sin(a_end) * u + np.cos(a_end) * v) * sign
                    arrow_mat = _make_axis_mat(tangent)
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_ARROW1,
                        np.array([0.018, 0.018, 0.05]),
                        p_end,
                        arrow_mat.flatten(),
                        action_color,
                    )
                    idx += 1

            viewer.user_scn.ngeom = idx
            viewer.sync()

            if time.time() - last_print > 0.5:
                t_sec = step_idx[0] * dt
                parts = [f"t={t_sec:.2f}s ({step_idx[0]}/{n_steps})"]
                if has_action:
                    active = "ON" if step_idx[0] < steer_steps else "off"
                    parts.append(f"action={active}")
                if "quat_dist" in data:
                    parts.append(f"quat_err={data['quat_dist'][step_idx[0]]:.4f}")
                if "pos_err" in data:
                    parts.append(f"pos_err={data['pos_err'][step_idx[0]]:.4f}")
                if (
                    "obstacle_h" in data
                    and data["obstacle_h"].ndim == 2
                    and data["obstacle_h"].shape[1] > 0
                ):
                    parts.append(f"h_obs={data['obstacle_h'][step_idx[0]].min():.4f}")
                print(f"  {' | '.join(parts)}")
                last_print = time.time()

            elapsed = time.time() - step_start
            target_dt = dt / playback_speed[0]
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    system.close()


# ============================================================================
# Interactive mode: real-time simulation with keyboard controls
# ============================================================================


def run_interactive(args):
    """Run an interactive MuJoCo simulation with keyboard controls.

    Supports orientation (s3), position (r3), and pose (r3+s3) tracking modes.
    Uses the same system, obstacle, and CBF configuration as the paper
    experiments, with dynamic goals and obstacle.
    """
    import mujoco as mj
    from mujoco import viewer as mj_viewer

    dt = args.dt
    task = args.task

    system = _create_system(dt=dt)
    q_min, q_max = system.get_joint_limits()
    init_qpos = system.data.qpos[: system.nq].copy()

    # Mutable obstacle state (initialized from the tracking-run obstacle)
    obstacle_state = {
        "pos": OBS_TRACKING_POSITION.numpy().copy(),
        "radius": float(OBS_TRACKING_RADIUS),
    }
    obstacle_init = {
        "pos": obstacle_state["pos"].copy(),
        "radius": obstacle_state["radius"],
    }
    system.set_obstacle(obstacle_state["pos"], obstacle_state["radius"])

    # Mutable goal state (initialized to the paper-experiment goal pose)
    system.get_ee_position().detach().numpy().copy()
    q_init = system.get_ee_orientation_quat()
    R_init = R.from_quat(
        [
            q_init[1].item(),
            q_init[2].item(),
            q_init[3].item(),
            q_init[0].item(),
        ]
    )
    R_goal_init = (
        R.from_euler("xyz", GOAL_ORIENTATION_EULER_XYZ_DEG, degrees=True) * R_init
    )
    goal_pos_init = GOAL_POSITION.numpy().copy()

    goal_state = {
        "R": R_goal_init,
        "pos": goal_pos_init.copy(),
    }

    has_ori = task in ("s3", "pose")
    has_pos = task in ("r3", "pose")

    def _goal_quat_wxyz():
        q_xyzw = goal_state["R"].as_quat()
        return torch.tensor(
            [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
            dtype=DTYPE,
        )

    def _goal_rot_matrix():
        return goal_state["R"].as_matrix()

    # Dynamic attractors
    def dynamic_s3_attractor_f(q):
        gn = _goal_quat_wxyz()
        gn = gn / torch.norm(gn)
        q_flat = q.flatten()
        if torch.dot(q_flat, gn) < 0:
            q_flat = -q_flat
        return torch.norm(q_flat - gn).view(1)

    def dynamic_r3_attractor_f(x):
        gn = torch.tensor(goal_state["pos"], dtype=DTYPE)
        return torch.norm(x.flatten() - gn).view(1)

    # Build PBDS
    obs_pos_t = torch.tensor(obstacle_state["pos"], dtype=DTYPE)
    action_w = args.action_weight
    goal_pos_t = torch.tensor(goal_state["pos"], dtype=DTYPE) if has_pos else None
    pbds = _build_full_pbds(
        system,
        _goal_quat_wxyz(),
        goal_pos=goal_pos_t,
        obstacle_pos=obs_pos_t,
        obstacle_radius=obstacle_state["radius"],
        with_action=True,
        action_weight=action_w,
    )

    # Replace static attractors with dynamic ones
    for i, t in enumerate(pbds.pbds_tasks_list):
        if t.name == "OrientationAttractor" and has_ori:
            pbds.pbds_tasks_list[i] = AttractorPBDSTask(
                f=dynamic_s3_attractor_f,
                name="OrientationAttractor",
                parent_manifold=PandaPoseManifoldType.S3_ORIENTATION_SPACE,
                w_scale=t.w_scale,
            )
        elif t.name == "PositionAttractor" and has_pos:
            pbds.pbds_tasks_list[i] = AttractorPBDSTask(
                f=_scaled_r3_attractor_f_dynamic(goal_state),
                name="PositionAttractor",
                parent_manifold=PandaPoseManifoldType.R3_EE_POSITION_SPACE,
                w_scale=t.w_scale,
            )

    acc_limit = 50.0 * np.ones(system.nq)
    step_count = 0
    paused = False
    last_print = time.time()
    rot_delta = 5.0
    goal_move_step = 0.02
    steer_magnitude = 50.0
    steer_action = np.zeros(1)
    obs_move_step = 0.02
    # For pose mode: backtick toggles arrow keys between pos and ori
    arrow_mode = "pos" if has_pos else "ori"

    def key_callback(key):
        nonlocal paused, step_count, arrow_mode
        KEY_LEFT = 263
        KEY_RIGHT = 262
        KEY_UP = 265
        KEY_DOWN = 264
        KEY_SPACE = 32
        KEY_BACKSPACE = 259
        KEY_BACKTICK = 96
        KEY_SEMICOLON = 59
        KEY_SLASH = 47
        KEY_MINUS = 45
        KEY_EQUAL = 61
        # Obstacle: keys that don't conflict with MuJoCo viewer
        KEY_Z = 90
        KEY_X = 88
        KEY_N = 78
        KEY_B = 66
        KEY_COMMA = 44
        KEY_PERIOD = 46
        KEY_LEFT_BRACKET = 91
        KEY_RIGHT_BRACKET = 93

        # Mode toggle (pose only)
        if key == KEY_BACKTICK and task == "pose":
            arrow_mode = "ori" if arrow_mode == "pos" else "pos"
            print(f"Arrow keys now control: {arrow_mode}")
            return

        # Arrow keys: position or orientation depending on mode
        if arrow_mode == "pos" and has_pos:
            if key == KEY_LEFT:
                goal_state["pos"][1] += goal_move_step
            elif key == KEY_RIGHT:
                goal_state["pos"][1] -= goal_move_step
            elif key == KEY_UP:
                goal_state["pos"][2] += goal_move_step
            elif key == KEY_DOWN:
                goal_state["pos"][2] -= goal_move_step
            elif key == KEY_SEMICOLON:
                goal_state["pos"][0] += goal_move_step
            elif key == KEY_SLASH:
                goal_state["pos"][0] -= goal_move_step
        elif arrow_mode == "ori" and has_ori:
            if key == KEY_LEFT:
                goal_state["R"] = (
                    R.from_euler("z", rot_delta, degrees=True) * goal_state["R"]
                )
            elif key == KEY_RIGHT:
                goal_state["R"] = (
                    R.from_euler("z", -rot_delta, degrees=True) * goal_state["R"]
                )
            elif key == KEY_UP:
                goal_state["R"] = (
                    R.from_euler("x", rot_delta, degrees=True) * goal_state["R"]
                )
            elif key == KEY_DOWN:
                goal_state["R"] = (
                    R.from_euler("x", -rot_delta, degrees=True) * goal_state["R"]
                )
            elif key == KEY_SEMICOLON:
                goal_state["R"] = (
                    R.from_euler("y", rot_delta, degrees=True) * goal_state["R"]
                )
            elif key == KEY_SLASH:
                goal_state["R"] = (
                    R.from_euler("y", -rot_delta, degrees=True) * goal_state["R"]
                )

        # Null-space steering
        if key == KEY_MINUS:
            steer_action[0] = -steer_magnitude
        elif key == KEY_EQUAL:
            steer_action[0] = steer_magnitude
        # Obstacle movement
        elif key == KEY_Z:
            obstacle_state["pos"][0] -= obs_move_step
        elif key == KEY_X:
            obstacle_state["pos"][0] += obs_move_step
        elif key == KEY_N:
            obstacle_state["pos"][1] += obs_move_step
        elif key == KEY_B:
            obstacle_state["pos"][1] -= obs_move_step
        elif key == KEY_COMMA:
            obstacle_state["pos"][2] += obs_move_step
        elif key == KEY_PERIOD:
            obstacle_state["pos"][2] -= obs_move_step
        # Obstacle radius
        elif key == KEY_LEFT_BRACKET:
            obstacle_state["radius"] = max(0.02, obstacle_state["radius"] - 0.01)
        elif key == KEY_RIGHT_BRACKET:
            obstacle_state["radius"] = min(0.5, obstacle_state["radius"] + 0.01)
        # Pause / reset
        elif key == KEY_SPACE:
            paused = not paused
            print(f"{'Paused' if paused else 'Resumed'}")
        elif key == KEY_BACKSPACE:
            system.reset(qpos=init_qpos)
            goal_state["R"] = R_goal_init
            goal_state["pos"][:] = goal_pos_init
            obstacle_state["pos"][:] = obstacle_init["pos"]
            obstacle_state["radius"] = obstacle_init["radius"]
            system.set_obstacle(obstacle_state["pos"], obstacle_state["radius"])
            arrow_mode = "pos" if has_pos else "ori"
            step_count = 0
            print("Reset to initial state")

    mode_label = {
        "s3": "Orientation (S3)",
        "r3": "Position (R3)",
        "pose": "Pose (R3+S3)",
    }[task]
    print(f"\nInteractive simulation: {mode_label} (dt={dt})")
    print(f"  Obstacle: pos={obstacle_state['pos']}, radius={obstacle_state['radius']}")
    print("\nKeyboard controls:")
    if task == "pose":
        print("  ` (backtick)  Toggle arrow keys between position/orientation")
        print("  [pos mode]  Left/Right=+/-Y  Up/Down=+/-Z  ;/ =+/-X")
        print("  [ori mode]  Left/Right=rot Z  Up/Down=rot X  ;/ =rot Y")
    elif task == "r3":
        print("  Left/Right    Move goal +/-Y")
        print("  Up/Down       Move goal +/-Z")
        print("  ; /           Move goal +/-X")
    else:
        print("  Left/Right    Rotate goal about world Z")
        print("  Up/Down       Rotate goal about world X")
        print("  ; /           Rotate goal about world Y (+/-)")
    print("  - =           Null-space steer joint 1 (negative/positive)")
    print("  Z/X           Move obstacle -/+X")
    print("  N/B           Move obstacle +/-Y")
    print("  , .           Move obstacle +/-Z")
    print("  [ ]           Shrink/grow obstacle radius")
    print("  SPACE         Pause/resume")
    print("  BACKSPACE     Reset")
    print()

    with mj_viewer.launch_passive(
        system.model, system.data, key_callback=key_callback
    ) as viewer:
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 135
        viewer.cam.lookat[:] = [0.3, 0, 0.4]

        while viewer.is_running():
            step_start = time.time()

            if not paused:
                system.set_obstacle(obstacle_state["pos"], obstacle_state["radius"])

                sigma = system.get_sigma()
                dot_sigma = system.get_sigma_dot()

                actions_dict = {}
                if np.any(steer_action != 0):
                    actions_dict["NullSpaceSteer"] = steer_action.reshape(-1, 1)

                ddot_sigma = pbds.compute_ddot_sigma_via_qp(
                    sigma,
                    dot_sigma,
                    suppress_qp_failure=True,
                    ddot_sigma_max=acc_limit,
                    ddot_sigma_min=-acc_limit,
                    use_direct_qp=True,
                    actions_dict=actions_dict,
                )

                if ddot_sigma is None:
                    ddot_sigma = torch.zeros(system.nq, dtype=DTYPE)

                system.step(ddot_sigma.detach().numpy(), use_inverse_dynamics=True)
                pbds.clear_cache()
                steer_action *= 0.95
                step_count += 1

            # Visualization
            viewer.user_scn.ngeom = 0
            idx = 0

            # Obstacle sphere
            if idx < len(viewer.user_scn.geoms):
                mj.mjv_initGeom(
                    viewer.user_scn.geoms[idx],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([obstacle_state["radius"], 0, 0]),
                    obstacle_state["pos"],
                    np.eye(3).flatten(),
                    np.array([1.0, 0.2, 0.2, 0.3]),
                )
                idx += 1

            ee_pos_curr = system.get_ee_position().detach().numpy()

            # Goal position marker (green sphere)
            if has_pos and idx < len(viewer.user_scn.geoms):
                mj.mjv_initGeom(
                    viewer.user_scn.geoms[idx],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.015, 0, 0]),
                    goal_state["pos"],
                    np.eye(3).flatten(),
                    np.array([0.2, 1.0, 0.2, 0.5]),
                )
                idx += 1

            # Orientation axes
            if has_ori:
                axis_len = 0.12
                axis_width = 0.006
                target_colors = [
                    np.array([1.0, 0.2, 0.2, 0.9]),
                    np.array([0.2, 1.0, 0.2, 0.9]),
                    np.array([0.2, 0.2, 1.0, 0.9]),
                ]
                ee_colors = [
                    np.array([0.7, 0.0, 0.0, 0.7]),
                    np.array([0.0, 0.7, 0.0, 0.7]),
                    np.array([0.0, 0.0, 0.7, 0.7]),
                ]

                # Target axes: at goal_pos if tracking position, else at EE
                target_pos = goal_state["pos"] if has_pos else ee_pos_curr
                goal_rot_mat = _goal_rot_matrix()
                for axis_idx in range(3):
                    if idx >= len(viewer.user_scn.geoms):
                        break
                    axis_mat = _make_axis_mat(goal_rot_mat[:, axis_idx])
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_ARROW,
                        np.array([axis_width, axis_width, axis_len]),
                        target_pos,
                        axis_mat.flatten(),
                        target_colors[axis_idx],
                    )
                    idx += 1

                # Current EE axes
                R_ee = system.data.xmat[system.ee_body_id].reshape(3, 3).copy()
                for axis_idx in range(3):
                    if idx >= len(viewer.user_scn.geoms):
                        break
                    axis_mat = _make_axis_mat(R_ee[:, axis_idx])
                    mj.mjv_initGeom(
                        viewer.user_scn.geoms[idx],
                        mj.mjtGeom.mjGEOM_ARROW,
                        np.array([axis_width, axis_width, axis_len]),
                        ee_pos_curr,
                        axis_mat.flatten(),
                        ee_colors[axis_idx],
                    )
                    idx += 1

            viewer.user_scn.ngeom = idx
            viewer.sync()

            if time.time() - last_print > 0.5:
                parts = [f"Step {step_count:5d}"]
                if has_ori:
                    q_ee = system.get_ee_orientation_quat()
                    qd = s3_geodesic_distance_torch(q_ee, _goal_quat_wxyz()).item()
                    parts.append(f"quat={qd:.4f}")
                if has_pos:
                    pe = np.linalg.norm(ee_pos_curr - goal_state["pos"])
                    parts.append(f"pos={pe:.4f}")
                h_obs = compute_obstacle_h(system)
                min_h_obs = h_obs.min() if len(h_obs) > 0 else float("nan")
                op = obstacle_state["pos"]
                parts.append(f"h_obs={min_h_obs:.4f}")
                parts.append(
                    f"obs=({op[0]:.2f},{op[1]:.2f},{op[2]:.2f}) "
                    f"r={obstacle_state['radius']:.2f}"
                )
                print("  " + " | ".join(parts))
                last_print = time.time()

            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    system.close()


# ============================================================================
# Render homotopy figure from MuJoCo
# ============================================================================


def run_render_homotopy(args):
    """Render arm silhouettes for the homotopy figure using MuJoCo.

    Captures screenshots at key timepoints for each trajectory with the
    obstacle and goal visible, then creates a color-tinted composite.
    """
    import mujoco as mj
    from PIL import Image

    data_dir = args.data_dir
    out_path = args.output
    # Render at 2x resolution for anti-aliasing, then downsample
    ss = 2  # supersampling factor
    out_height, out_width = 720, 960
    height, width = out_height * ss, out_width * ss

    # Load trajectories
    d_auto, c_auto = load_run_data(os.path.join(data_dir, "homotopy_auto.npz"))
    d_left, c_left = load_run_data(os.path.join(data_dir, "homotopy_left.npz"))
    d_right, c_right = load_run_data(os.path.join(data_dir, "homotopy_right.npz"))

    obs_pos = np.array(c_auto["obstacle_pos"])
    obs_rad = float(c_auto["obstacle_radius"])
    goal_pos = np.array(c_auto["goal_pos"])

    system = _create_system(dt=DT)
    system.set_obstacle(obs_pos, obs_rad)
    # Increase offscreen framebuffer
    system.model.vis.global_.offwidth = max(width, system.model.vis.global_.offwidth)
    system.model.vis.global_.offheight = max(height, system.model.vis.global_.offheight)
    renderer = mj.Renderer(system.model, height=height, width=width)

    # Camera
    camera = mj.MjvCamera()
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.distance
    camera.lookat[:] = [0.3, 0.05, 0.4]

    scene_option = mj.MjvOption()
    # Hide floor/ground plane for cleaner figure
    for gid in range(system.model.ngeom):
        if system.model.geom_type[gid] == mj.mjtGeom.mjGEOM_PLANE:
            system.model.geom_rgba[gid, 3] = 0  # fully transparent

    obs_alpha = args.obs_alpha if hasattr(args, "obs_alpha") else 0.15

    def _add_obstacle_goal():
        """Add obstacle and goal spheres to the scene."""
        scene = renderer._scene
        idx = scene.ngeom
        if idx < scene.maxgeom:
            mj.mjv_initGeom(
                scene.geoms[idx],
                mj.mjtGeom.mjGEOM_SPHERE,
                np.array([obs_rad, 0, 0]),
                obs_pos,
                np.eye(3).flatten(),
                np.array([1.0, 0.3, 0.3, obs_alpha]),
            )
            idx += 1
        if idx < scene.maxgeom:
            mj.mjv_initGeom(
                scene.geoms[idx],
                mj.mjtGeom.mjGEOM_SPHERE,
                np.array([0.018, 0, 0]),
                goal_pos,
                np.eye(3).flatten(),
                np.array([0.2, 0.9, 0.2, 0.9]),
            )
            idx += 1
        scene.ngeom = idx

    def _render_config(joint_pos):
        """Render a joint configuration, return (rgb, depth)."""
        system.data.qpos[: system.nq] = joint_pos
        mj.mj_forward(system.model, system.data)
        # Depth
        renderer.enable_depth_rendering()
        renderer.update_scene(system.data, camera, scene_option)
        _add_obstacle_goal()
        depth = renderer.render().copy()
        # RGB
        renderer.disable_depth_rendering()
        renderer.update_scene(system.data, camera, scene_option)
        _add_obstacle_goal()
        rgb = renderer.render().copy()
        return rgb, depth

    from scipy.ndimage import gaussian_filter

    # Find per-trajectory timepoint with max forearm divergence
    best_fracs = {}
    for name, d in [("left", d_left), ("right", d_right)]:
        jp = d["joint_pos"]
        jp_other = (d_right if name == "left" else d_left)["joint_pos"]
        best_spread, best_f = 0, 0.4
        for f in np.linspace(0.25, 0.55, 20):
            idx = int(f * (len(jp) - 1))
            system.data.qpos[: system.nq] = jp[idx]
            mj.mj_forward(system.model, system.data)
            l5 = system.data.xpos[7].copy()
            idx2 = min(idx, len(jp_other) - 1)
            system.data.qpos[: system.nq] = jp_other[idx2]
            mj.mj_forward(system.model, system.data)
            l5_other = system.data.xpos[7].copy()
            spread = np.linalg.norm(l5 - l5_other)
            if spread > best_spread:
                best_spread = spread
                best_f = f
        best_fracs[name] = best_f
        print(f"  Best frac for {name}: {best_f:.3f} (spread={best_spread:.3f}m)")

    # Render a "no-robot" background by hiding all visual geoms.
    # We approximate this with the initial config render.
    rgb_init, depth_init = _render_config(d_auto["joint_pos"][0])

    # Build composite: clean background with faint initial robot pose.
    # Only lighten robot pixels; keep the MuJoCo background as-is.
    init_opacity = args.init_opacity if hasattr(args, "init_opacity") else 0.35
    composite = rgb_init.astype(np.float64)

    # Mask robot pixels in the initial config using depth
    renderer.enable_depth_rendering()
    renderer.update_scene(system.data, camera, scene_option)
    _add_obstacle_goal()
    depth_bg_check = renderer.render().copy()
    renderer.disable_depth_rendering()
    far_plane = depth_bg_check.max() * 0.5
    init_robot_mask = (depth_bg_check < far_plane).astype(np.float64)
    init_robot_mask = gaussian_filter(init_robot_mask, sigma=1.0)
    init_robot_mask = np.clip(init_robot_mask, 0, 1)
    # Don't fade here; the initial pose is stamped on top at the end.

    tints = {
        "left": np.array([0.30, 0.50, 1.0]),  # blue
        "right": np.array([0.70, 0.20, 0.90]),  # purple
    }

    def _get_rgb_diff_mask(rgb_a, rgb_b, threshold=30):
        """Mask of pixels that visually changed between two renders.

        Uses per-pixel RGB L2 distance. This correctly handles occlusion
        changes (unlike depth comparison which triggers on any depth shift
        even when the same link is still visible).
        """
        diff = np.linalg.norm(
            rgb_a.astype(np.float64) - rgb_b.astype(np.float64), axis=2
        )
        # Exclude pixels that are dark in BOTH (background in both)
        bright_in_new = rgb_b.astype(np.float64).max(axis=2) > 20
        mask = ((diff > threshold) & bright_in_new).astype(np.float64)
        mask = gaussian_filter(mask, sigma=1.5)
        return np.clip(mask, 0, 1)

    def _overlay_config(composite, joint_pos, tint, alpha):
        """Overlay a tinted arm configuration onto the composite."""
        rgb, _ = _render_config(joint_pos)
        robot_mask = _get_rgb_diff_mask(rgb_init, rgb, threshold=30)
        tinted = rgb.astype(np.float64) * tint[np.newaxis, np.newaxis, :]
        mask3 = robot_mask[:, :, np.newaxis]
        return composite * (1 - alpha * mask3) + tinted * alpha * mask3

    # 1) Faint final configurations
    for name in ["right", "left"]:
        d = d_left if name == "left" else d_right
        rgb_f, _ = _render_config(d["joint_pos"][-1])
        mask_f = _get_rgb_diff_mask(rgb_init, rgb_f, threshold=30)
        tinted = rgb_f.astype(np.float64) * tints[name][np.newaxis, np.newaxis, :]
        m3 = mask_f[:, :, np.newaxis]
        composite = composite * (1 - 0.3 * m3) + tinted * 0.3 * m3

    # 2) Strong mid-trajectory configurations (peak divergence)
    arm_alpha = args.arm_alpha if hasattr(args, "arm_alpha") else 0.85
    for name in ["right", "left"]:
        d = d_left if name == "left" else d_right
        idx = int(best_fracs[name] * (len(d["joint_pos"]) - 1))
        composite = _overlay_config(
            composite, d["joint_pos"][idx], tints[name], arm_alpha
        )

    # 3) Restore initial pose where it is IN FRONT of the colored arms.
    #    Use depth: where the initial arm is closer to camera than both
    #    colored configs, stamp the initial pose (proper depth ordering).
    init_closer = np.ones((height, width), dtype=np.float64)
    for name in ["left", "right"]:
        d = d_left if name == "left" else d_right
        idx = int(best_fracs[name] * (len(d["joint_pos"]) - 1))
        _, depth_cfg = _render_config(d["joint_pos"][idx])
        # Initial is closer where its depth < colored arm's depth
        # (smaller depth = closer to camera)
        init_in_front = (depth_init < depth_cfg - 0.01).astype(np.float64)
        init_closer = init_closer * init_in_front
    init_closer = gaussian_filter(init_closer, sigma=1.0)
    init_closer = np.clip(init_closer, 0, 1)

    # Stamp initial pose where it's both a robot pixel AND in front
    restore_mask = init_robot_mask * init_closer
    restore_mask = np.clip(restore_mask, 0, 1)
    init_fg = rgb_init.astype(np.float64)
    init_fg = init_fg * init_opacity + 255 * (1 - init_opacity)
    m3 = restore_mask[:, :, np.newaxis]
    composite = composite * (1 - m3) + init_fg * m3

    # 4) Add EE trajectory as scene geom dots on a final render pass
    # Re-render the initial config but with EE trace dots for both trajs
    def _add_ee_traces():
        scene = renderer._scene
        idx = scene.ngeom
        for d, color in [
            (d_left, [0.2, 0.4, 1.0, 0.8]),
            (d_right, [0.6, 0.1, 0.9, 0.8]),
        ]:
            ee = d["ee_pos"]
            for t in range(0, len(ee), 25):
                if idx >= scene.maxgeom:
                    break
                mj.mjv_initGeom(
                    scene.geoms[idx],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.005, 0, 0]),
                    ee[t],
                    np.eye(3).flatten(),
                    np.array(color),
                )
                idx += 1
        scene.ngeom = idx

    system.data.qpos[: system.nq] = d_auto["joint_pos"][0]
    mj.mj_forward(system.model, system.data)
    renderer.disable_depth_rendering()
    renderer.update_scene(system.data, camera, scene_option)
    _add_obstacle_goal()
    _add_ee_traces()
    trace_rgb = renderer.render().astype(np.float64)
    # Extract just the dots (compare to a render without dots)
    renderer.update_scene(system.data, camera, scene_option)
    _add_obstacle_goal()
    no_trace_rgb = renderer.render().astype(np.float64)
    trace_diff = np.abs(trace_rgb - no_trace_rgb).mean(axis=2)
    trace_mask = (trace_diff > 5).astype(np.float64)
    trace_mask = gaussian_filter(trace_mask, sigma=0.5)
    trace_mask3 = trace_mask[:, :, np.newaxis]
    composite = composite * (1 - trace_mask3) + trace_rgb * trace_mask3

    composite = np.clip(composite, 0, 255).astype(np.uint8)
    # Downsample from supersampled resolution
    img_out = Image.fromarray(composite).resize((out_width, out_height), Image.LANCZOS)

    # Auto-crop to content (remove black borders)
    img_arr = np.array(img_out)
    non_black = img_arr.max(axis=2) > 15
    rows = np.any(non_black, axis=1)
    cols = np.any(non_black, axis=0)
    if rows.any() and cols.any():
        r0, r1 = np.where(rows)[0][[0, -1]]
        c0, c1 = np.where(cols)[0][[0, -1]]
        pad = 10
        r0, c0 = max(0, r0 - pad), max(0, c0 - pad)
        r1 = min(img_arr.shape[0], r1 + pad)
        c1 = min(img_arr.shape[1], c1 + pad)
        img_out = img_out.crop((c0, r0, c1, r1))

    img_out.save(out_path)
    print(f"\nComposite saved to {out_path}")

    renderer.close()
    system.close()


# ============================================================================
# CLI
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="TRO25 paper experiments for 7-DOF Panda arm.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Mode")
    subparsers.required = True

    # --- run ---
    # Note: physics and goal parameters (dt, durations, goal pose, obstacles,
    # steering action) are FIXED module constants at the top of this file and
    # cannot be overridden from the CLI.  Editing those constants is the only
    # way to change the saved .npz outputs.
    rp = subparsers.add_parser("run", help="Run experiments (headless).")
    default_out = os.path.join(os.path.dirname(__file__), "..", "..", "sim_results")
    rp.add_argument("--output-dir", default=default_out)
    rp.add_argument("--n-sweep", type=int, default=50)
    rp.add_argument(
        "--n-workers",
        type=int,
        default=0,
        help="Workers for parallel sweep (0 = all CPUs).",
    )

    # --- interact ---
    ip = subparsers.add_parser("interact", help="Interactive real-time simulation.")
    ip.add_argument(
        "--task",
        type=str,
        default="s3",
        choices=["s3", "r3", "pose"],
        help="Tracking mode: s3 (orientation), r3 (position), "
        "pose (position+orientation).",
    )
    ip.add_argument("--dt", type=float, default=0.002)
    ip.add_argument(
        "--action-weight",
        type=float,
        default=2.0,
        help="Weight for null-space steering action task.",
    )

    # --- view ---
    vp = subparsers.add_parser("view", help="Replay .npz in MuJoCo viewer.")
    vp.add_argument("data_file", help="Path to .npz file.")

    # --- render-homotopy ---
    rhp = subparsers.add_parser(
        "render-homotopy", help="Render homotopy figure from MuJoCo."
    )
    rhp.add_argument(
        "--data-dir",
        default=default_out,
        help="Directory containing homotopy_*.npz files.",
    )
    rhp.add_argument(
        "--output", default="fig_7dof_homotopy_3d.png", help="Output image path."
    )
    rhp.add_argument(
        "--fracs",
        default="0.20,0.50",
        help="Comma-separated trajectory fractions to render.",
    )
    rhp.add_argument("--azimuth", type=float, default=165.0)
    rhp.add_argument("--elevation", type=float, default=-25.0)
    rhp.add_argument("--distance", type=float, default=1.5)
    rhp.add_argument(
        "--obs-alpha",
        type=float,
        default=0.65,
        help="Obstacle sphere opacity (0=invisible, 1=solid)",
    )
    rhp.add_argument(
        "--init-opacity",
        type=float,
        default=0.90,
        help="Initial pose opacity (0=invisible, 1=solid)",
    )
    rhp.add_argument(
        "--arm-alpha", type=float, default=0.85, help="Colored arm overlay opacity"
    )

    args = parser.parse_args()

    if args.command == "view":
        run_viewer(args)
        return
    elif args.command == "interact":
        run_interactive(args)
        return
    elif args.command == "render-homotopy":
        run_render_homotopy(args)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    run_experiment(args)


if __name__ == "__main__":
    main()
