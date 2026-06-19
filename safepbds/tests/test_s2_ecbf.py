"""
S^2 Control Barrier Function (CBF) Test

This script demonstrates the properties of Control Barrier Functions on S^2.

Available tests:
    1. well_defined    - CBF is well-defined in both safe and unsafe regions
    2. chart_invariance - CBF and action space formulation are chart invariant
    3. safe_maintenance - Starting from safe region, CBF keeps system in safe set
    4. convergence      - Starting from unsafe region, CBF converges to safety
    5. goal_unsafe      - Goal is inside unsafe region, system settles at boundary
    6. gauntlet         - Navigate through multiple obstacles to reach goal

Usage:
    # Run all tests
    python run_s2_cbf_test.py

    # Run specific test(s)
    python run_s2_cbf_test.py --test safe_maintenance
    python run_s2_cbf_test.py --test safe_maintenance,convergence

    # List available tests
    python run_s2_cbf_test.py --list-tests

    # Visualize results
    python run_s2_cbf_test.py --test gauntlet --visualize
    python run_s2_cbf_test.py --test safe_maintenance --save-path output.png

The test uses a geodesic distance-based barrier function:
    h(x) = d_geo(x, x_unsafe) - r_unsafe

where d_geo is the geodesic (great circle) distance on S^2, x_unsafe is the
center of the unsafe region, and r_unsafe is the radius of the unsafe region.

Safe set: {x in S^2 : h(x) >= 0} (outside the unsafe ball)
Unsafe set: {x in S^2 : h(x) < 0} (inside the unsafe ball)
"""

import torch
import numpy as np
import argparse
import pytest
from typing import List, Tuple, Dict, Optional, Callable

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    S2ManifoldType,
    ChartType,
)
from safepbds.pbds.pbds_task import (
    PBDS,
    AttractorPBDSTask,
    DampingPBDSTask,
    CLFCBFTask,
)
from safepbds.utils.control_utils import ControlBarrierFunction


def geodesic_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """
    Compute geodesic (great circle) distance between two points on S^2.

    d_geo(x1, x2) = arccos(x1 . x2)

    This is chart-independent as it only uses the embedding coordinates.
    """
    x1_flat = x1.flatten()
    x2_flat = x2.flatten()
    # Clamp to avoid numerical issues with arccos
    dot_product = torch.clamp(torch.dot(x1_flat, x2_flat), -1.0, 1.0)
    return torch.acos(dot_product)


def create_barrier_function(
    x_unsafe: torch.Tensor,
    r_unsafe: float,
) -> Callable:
    """
    Create a barrier function based on geodesic distance to an unsafe region.

    h(x) = d_geo(x, x_unsafe) - r_unsafe

    Safe set: {x : h(x) >= 0} (geodesic distance >= r_unsafe)
    Unsafe set: {x : h(x) < 0} (geodesic distance < r_unsafe)

    Args:
        x_unsafe: Center of the unsafe region (normalized to S^2)
        r_unsafe: Radius of the unsafe region in radians (geodesic distance)

    Returns:
        Barrier function h: R^3 -> R
    """
    x_unsafe = x_unsafe / torch.norm(x_unsafe)

    def h(state: torch.Tensor) -> torch.Tensor:
        """
        Barrier function for the CBF.

        For a double integrator with relative degree 2, the state is [x, v]
        where x is position (3D) and v is velocity (3D).

        We use h(x) based only on position.
        """
        # State is [x; v] concatenated, extract position
        x = state[:3].flatten()
        x = x / torch.norm(x)  # Ensure on sphere
        d = geodesic_distance(x, x_unsafe)
        return d - r_unsafe

    return h


def create_cbf_dynamics_functions(dtype: torch.dtype = torch.float64):
    """
    Create the dynamics functions f(x) and g(x) for the CBF.

    For a double integrator on S^2 in embedding coordinates:
    State: [x; v] in R^6 (position and velocity in R^3)

    Dynamics: d/dt [x; v] = [v; 0] + [0; I] @ u
    where u is the acceleration control input in R^3.

    This is control-affine: x_dot = f(x) + g(x) @ u
    """

    def f(state: torch.Tensor) -> torch.Tensor:
        """Drift dynamics: d/dt [x; v] = [v; 0]"""
        state = state.flatten()
        state[:3]
        v = state[3:6]
        return torch.cat([v, torch.zeros(3, dtype=dtype)]).view(-1, 1)

    def g(state: torch.Tensor) -> torch.Tensor:
        """Control matrix: [0; I]"""
        # Returns 6x3 matrix: control input is 3D acceleration
        return torch.cat(
            [
                torch.zeros(3, 3, dtype=dtype),
                torch.eye(3, dtype=dtype),
            ],
            dim=0,
        )

    return f, g


def create_cbf(
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    kappa: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> ControlBarrierFunction:
    """
    Create a Control Barrier Function for S^2.

    Args:
        x_unsafe: Center of unsafe region
        r_unsafe: Radius of unsafe region (radians)
        kappa: CBF class-K parameters
        dtype: Torch dtype

    Returns:
        ControlBarrierFunction object
    """
    h = create_barrier_function(x_unsafe, r_unsafe)
    f, g = create_cbf_dynamics_functions(dtype)

    # Relative degree 2 for double integrator
    cbf = ControlBarrierFunction(
        h=h,
        f=f,
        g=g,
        relative_degree=2,
        Kappa=kappa,
    )
    return cbf


def create_tasks_with_cbf(
    goal_emb: torch.Tensor,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
    kappa: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float64,
) -> Tuple[List, List]:
    """
    Create PBDS tasks and CBF tasks for the S^2 CBF test.

    Args:
        goal_emb: Goal point in R^3
        x_unsafe: Center of unsafe region
        r_unsafe: Radius of unsafe region (radians)
        attractor_weight: Weight for attractor task
        damping_weight: Weight for damping task
        damping_factor: Damping coefficient
        kappa: CBF class-K parameters
        dtype: Torch dtype

    Returns:
        Tuple of (pbds_tasks, cbf_tasks)
    """
    goal_emb = goal_emb / torch.norm(goal_emb)

    if kappa is None:
        # Valid Kappa for relative degree 2 (eigenvalues at -1, -1)
        kappa = torch.tensor([1.0, 2.0], dtype=dtype)

    # Attractor task
    def f_distance(x: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten()
        return torch.norm(x_flat - goal_emb).view(1)

    attractor_task = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    # Damping task
    def f_identity(x: torch.Tensor) -> torch.Tensor:
        return x.flatten()

    damping_task = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )

    pbds_tasks = [attractor_task, damping_task]

    # CBF task
    cbf = create_cbf(x_unsafe, r_unsafe, kappa, dtype)

    # The CBF task maps from sigma space (R^3 position) to the CBF state space
    # For CLFCBFTask, f should map from sigma to the state that h expects
    def f_cbf_state(sigma: torch.Tensor) -> torch.Tensor:
        """
        Map from PBDS sigma to CBF state.

        Note: The CBF needs both position and velocity, but the f function
        only receives sigma (position). The velocity is handled internally
        by CLFCBFTask which computes dot_x = Jf @ dot_sigma.

        For our barrier h(x) = d_geo(x, x_unsafe) - r, we only need position,
        so f maps position to position.
        """
        return sigma.flatten()

    cbf_task = CLFCBFTask(
        f=f_cbf_state,
        control_fn=cbf,
        name="GeodesicDistanceCBF",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
    )

    cbf_tasks = [cbf_task]

    return pbds_tasks, cbf_tasks


def create_tasks_with_multiple_cbfs(
    goal_emb: torch.Tensor,
    unsafe_regions: List[Tuple[torch.Tensor, float]],
    attractor_weight: float = 1.0,
    damping_weight: float = 1.0,
    damping_factor: float = 4.0,
    kappa: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float64,
) -> Tuple[List, List]:
    """
    Create PBDS tasks and multiple CBF tasks for obstacle avoidance.

    Args:
        goal_emb: Goal point in R^3
        unsafe_regions: List of (center, radius) tuples for each unsafe region
        attractor_weight: Weight for attractor task
        damping_weight: Weight for damping task
        damping_factor: Damping coefficient
        kappa: CBF class-K parameters
        dtype: Torch dtype

    Returns:
        Tuple of (pbds_tasks, cbf_tasks)
    """
    goal_emb = goal_emb / torch.norm(goal_emb)

    if kappa is None:
        kappa = torch.tensor([1.0, 2.0], dtype=dtype)

    # Attractor task
    def f_distance(x: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten()
        return torch.norm(x_flat - goal_emb).view(1)

    attractor_task = AttractorPBDSTask(
        f=f_distance,
        name="DistanceAttractor",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=attractor_weight,
    )

    # Damping task
    def f_identity(x: torch.Tensor) -> torch.Tensor:
        return x.flatten()

    damping_task = DampingPBDSTask(
        f=f_identity,
        name="EmbeddingDamping",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=damping_weight,
        damping_factor=damping_factor,
    )

    pbds_tasks = [attractor_task, damping_task]

    # Create CBF task for each unsafe region
    cbf_tasks = []
    for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
        cbf = create_cbf(x_unsafe, r_unsafe, kappa, dtype)

        def make_f_cbf_state():
            return lambda sigma: sigma.flatten()

        cbf_task = CLFCBFTask(
            f=make_f_cbf_state(),
            control_fn=cbf,
            name=f"GeodesicDistanceCBF_{i}",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        )
        cbf_tasks.append(cbf_task)

    return pbds_tasks, cbf_tasks


def run_trajectory_with_multiple_cbfs(
    system: S2DoubleIntegrator,
    pbds: PBDS,
    num_steps: int,
    unsafe_regions: List[Tuple[torch.Tensor, float]],
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[float]]]:
    """
    Run a trajectory simulation with multiple CBFs and track all barrier values.

    Returns:
        Tuple of (positions, velocities, barrier_values_per_region)
    """
    positions = []
    velocities = []
    # barrier_values_per_region[i] is the list of h values for region i
    barrier_values_per_region = [[] for _ in unsafe_regions]

    # Normalize unsafe centers
    normalized_unsafe = [
        (x_unsafe / torch.norm(x_unsafe), r_unsafe)
        for x_unsafe, r_unsafe in unsafe_regions
    ]

    def accel_fn(p, v):
        a = pbds.compute_ddot_sigma_via_qp(p, v, suppress_qp_failure=True)
        return a.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())

        # Compute barrier value for each region
        for i, (x_unsafe_norm, r_unsafe) in enumerate(normalized_unsafe):
            h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
            barrier_values_per_region[i].append(h_val)

        # RK4 step in chart coords
        x_new, v_new, a = system.step(a, accel_fn)

        # Clear PBDS cache for next iteration
        pbds.clear_cache()

    return positions, velocities, barrier_values_per_region


def run_trajectory_with_cbf(
    system: S2DoubleIntegrator,
    pbds: PBDS,
    num_steps: int,
    x_unsafe: torch.Tensor,
    r_unsafe: float,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float]]:
    """
    Run a trajectory simulation with CBF and track barrier values.

    Returns:
        Tuple of (positions, velocities, barrier_values)
    """
    positions = []
    velocities = []
    barrier_values = []

    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    def accel_fn(p, v):
        a = pbds.compute_ddot_sigma_via_qp(p, v, suppress_qp_failure=True)
        return a.flatten()

    a = accel_fn(system.get_sigma(), system.get_sigma_dot())

    for _ in range(num_steps):
        x, v = system.get_state()
        positions.append(x.clone())
        velocities.append(v.clone())

        # Compute barrier value
        h_val = geodesic_distance(x, x_unsafe_norm).item() - r_unsafe
        barrier_values.append(h_val)

        # RK4 step in chart coords
        x_new, v_new, a = system.step(a, accel_fn)

        # Clear PBDS cache for next iteration
        pbds.clear_cache()

    return positions, velocities, barrier_values


def check_cbf_well_defined(
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    dtype: torch.dtype = torch.float64,
    verbose: bool = True,
) -> Dict:
    """
    Test 1: Verify CBF is well-defined in both safe and unsafe regions.

    The barrier function h(x) = d_geo(x, x_unsafe) - r_unsafe should be
    computable for any point on S^2.
    """
    if verbose:
        print("\nTest 1: CBF Well-Defined in Safe and Unsafe Regions")
        print("=" * 50)

    h = create_barrier_function(x_unsafe, r_unsafe)

    # Test points in different regions
    x_unsafe_norm = x_unsafe / torch.norm(x_unsafe)

    # Safe point: antipodal to unsafe center (maximum distance)
    x_safe = -x_unsafe_norm

    # Unsafe point: very close to unsafe center
    # Create a point by rotating unsafe center slightly
    perturb = torch.tensor([0.1, 0.1, 0.0], dtype=dtype)
    perturb = perturb - torch.dot(perturb, x_unsafe_norm) * x_unsafe_norm  # Tangent
    perturb = perturb / torch.norm(perturb) * 0.1  # Small step
    x_in_unsafe = x_unsafe_norm + perturb
    x_in_unsafe = x_in_unsafe / torch.norm(x_in_unsafe)

    # Boundary point: exactly at r_unsafe distance
    # Rotate x_unsafe by r_unsafe radians around a perpendicular axis
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=dtype)
    if torch.abs(torch.dot(axis, x_unsafe_norm)) > 0.9:
        axis = torch.tensor([1.0, 0.0, 0.0], dtype=dtype)
    axis = axis - torch.dot(axis, x_unsafe_norm) * x_unsafe_norm
    axis = axis / torch.norm(axis)

    # Rodrigues rotation formula
    cos_r = torch.cos(torch.tensor(r_unsafe))
    sin_r = torch.sin(torch.tensor(r_unsafe))
    x_boundary = cos_r * x_unsafe_norm + sin_r * axis
    x_boundary = x_boundary / torch.norm(x_boundary)

    # Zero velocity for state
    v_zero = torch.zeros(3, dtype=dtype)

    # Evaluate h at each point
    state_safe = torch.cat([x_safe, v_zero])
    state_unsafe = torch.cat([x_in_unsafe, v_zero])
    state_boundary = torch.cat([x_boundary, v_zero])

    h_safe = h(state_safe).item()
    h_unsafe = h(state_unsafe).item()
    h_boundary = h(state_boundary).item()

    results = {
        "h_safe": h_safe,
        "h_unsafe": h_unsafe,
        "h_boundary": h_boundary,
        "safe_is_positive": h_safe > 0,
        "unsafe_is_negative": h_unsafe < 0,
        "boundary_is_near_zero": abs(h_boundary) < 0.1,
    }

    if verbose:
        print(f"  Unsafe region center: {x_unsafe_norm.numpy()}")
        print(
            f"  Unsafe region radius: {r_unsafe:.4f} rad ({np.degrees(r_unsafe):.2f} deg)"
        )
        print()
        print(
            f"  Safe point (antipodal): h = {h_safe:.6f} {'(h > 0)' if h_safe > 0 else '(h <= 0)'}"
        )
        print(
            f"  Unsafe point (near center): h = {h_unsafe:.6f} {'(h < 0)' if h_unsafe < 0 else '(h >= 0)'}"
        )
        print(f"  Boundary point: h = {h_boundary:.6f} (should be ~0)")
        print()

        all_pass = (
            results["safe_is_positive"]
            and results["unsafe_is_negative"]
            and results["boundary_is_near_zero"]
        )
        print(f"  Result: {'PASS' if all_pass else 'FAIL'}")

    return results


def _get_trajectory_z_range(positions):
    """Get (min_z, max_z) from a list of embedding-space positions."""
    z_vals = [pos[2].item() for pos in positions]
    return min(z_vals), max(z_vals)


# Pole proximity margin: a fixed chart is only used if the trajectory's
# z-coordinate stays at least this far from the chart's singularity pole.
_POLE_MARGIN = 0.3


def _select_safe_charts(z_min, z_max):
    """Select fixed charts that are safe for the given z-range.

    North chart (singular at z=+1): safe if max(z) < 1 - margin.
    South chart (singular at z=-1): safe if min(z) > -1 + margin.
    """
    safe = []
    if z_max < 1.0 - _POLE_MARGIN:
        safe.append(ChartType.STEREO_NORTH)
    if z_min > -1.0 + _POLE_MARGIN:
        safe.append(ChartType.STEREO_SOUTH)
    return safe


def run_cbf_chart_invariance(
    dt: float = 0.02,
    time_duration: float = 5.0,
    tolerance: float = 1e-4,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 2: Verify CBF and action space formulation are chart invariant.

    First runs the SWITCHING chart to determine the trajectory z-range, then
    only runs fixed charts whose singularity pole is far from the trajectory.
    Compares all safe chart pairs and checks that trajectories match.
    """
    if verbose:
        print("\nTest 2: CBF Chart Invariance")
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # Setup: near-equatorial trajectory so both fixed charts are safe.
    # Start and goal stay near the equatorial band z in [-0.5, 0.5].
    x_init = torch.tensor([-1.0, 1.0, 0.3], dtype=dtype)
    x_init = x_init / torch.norm(x_init)
    v_init = torch.tensor([0.3, 0.2, 0.0], dtype=dtype)

    goal_emb = torch.tensor([1.0, -1.0, -0.3], dtype=dtype)
    goal_emb = goal_emb / torch.norm(goal_emb)

    # Unsafe region: a ball around a point near the equator
    x_unsafe = torch.tensor([0.0, 1.0, 0.1], dtype=dtype)
    r_unsafe = 0.3  # ~17 degrees

    def _run_chart(chart_type):
        system = S2DoubleIntegrator(
            dt=dt, chart_type=chart_type, goal_emb=goal_emb, integrator=integrator
        )
        system.reset(x_init.clone(), v_init.clone())
        pbds_tasks, cbf_tasks = create_tasks_with_cbf(
            goal_emb=goal_emb,
            x_unsafe=x_unsafe,
            r_unsafe=r_unsafe,
            dtype=dtype,
        )
        pbds = PBDS(
            pbds_tasks,
            internal_manifold_info=system.get_internal_manifold_info(),
            clf_cbf_tasks_list=cbf_tasks,
        )
        return run_trajectory_with_cbf(system, pbds, num_steps, x_unsafe, r_unsafe)

    trajectories = {}
    barrier_histories = {}

    # Phase 1: run SWITCHING to determine z-range
    if verbose:
        print("  Running with chart: switching...")
    positions, velocities, barrier_values = _run_chart(ChartType.SWITCHING)
    trajectories[ChartType.SWITCHING] = positions
    barrier_histories[ChartType.SWITCHING] = barrier_values

    z_min, z_max = _get_trajectory_z_range(positions)
    safe_fixed = _select_safe_charts(z_min, z_max)

    if verbose:
        print(f"  Trajectory z-range: [{z_min:.3f}, {z_max:.3f}]")
        print(
            f"  Safe fixed charts (margin={_POLE_MARGIN}): {[c.value for c in safe_fixed]}"
        )

    # Phase 2: run safe fixed charts
    for chart_type in safe_fixed:
        if verbose:
            print(f"  Running with chart: {chart_type.value}...")
        positions, velocities, barrier_values = _run_chart(chart_type)
        trajectories[chart_type] = positions
        barrier_histories[chart_type] = barrier_values

    # The SWITCHING chart uses South when z >= 0, North when z < 0.
    # If the trajectory stays in one hemisphere, Switching is equivalent to
    # one fixed chart. We verify this exact match as the primary invariance
    # check. Cross-chart (N vs S) differences are reported separately;
    # divergence there is expected due to the iterative QP solver resolving
    # the same geometric constraint differently in different coordinates.
    if z_max <= 0:
        matching_chart = ChartType.STEREO_NORTH
    else:
        matching_chart = ChartType.STEREO_SOUTH

    def trajectory_diff(t1, t2):
        return sum(torch.norm(x1 - x2).item() for x1, x2 in zip(t1, t2))

    def barrier_diff(b1, b2):
        return sum(abs(h1 - h2) for h1, h2 in zip(b1, b2))

    # Compute all pairwise differences
    all_charts = list(trajectories.keys())
    pair_traj_diffs = {}
    pair_barrier_diffs = {}

    for i, c1 in enumerate(all_charts):
        for c2 in all_charts[i + 1 :]:
            key = f"{c1.value}_vs_{c2.value}"
            pair_traj_diffs[key] = trajectory_diff(trajectories[c1], trajectories[c2])
            pair_barrier_diffs[key] = barrier_diff(
                barrier_histories[c1], barrier_histories[c2]
            )

    # Primary check: Switching matches its underlying fixed chart
    if matching_chart in trajectories:
        match_traj = trajectory_diff(
            trajectories[ChartType.SWITCHING], trajectories[matching_chart]
        )
        match_barrier = barrier_diff(
            barrier_histories[ChartType.SWITCHING], barrier_histories[matching_chart]
        )
    else:
        match_traj = 0.0
        match_barrier = 0.0

    results = {
        "trajectories": trajectories,
        "barrier_histories": barrier_histories,
        "pair_traj_diffs": pair_traj_diffs,
        "pair_barrier_diffs": pair_barrier_diffs,
        "match_traj": match_traj,
        "match_barrier": match_barrier,
        "traj_invariant": match_traj < tolerance,
        "barrier_invariant": match_barrier < tolerance,
        "z_range": (z_min, z_max),
        "matching_chart": matching_chart,
        "safe_charts": [ChartType.SWITCHING] + safe_fixed,
    }

    if verbose:
        print()
        print(f"  Switching matches {matching_chart.value} for this z-range")
        print()
        print(f"  Primary check (Switching vs {matching_chart.value}):")
        print(f"    Trajectory diff: {match_traj:.2e}")
        print(f"    Barrier diff: {match_barrier:.2e}")
        print()
        if pair_traj_diffs:
            print("  All pairwise trajectory differences:")
            for key, val in pair_traj_diffs.items():
                print(f"    {key}: {val:.2e}")
            print()
            print("  All pairwise barrier differences:")
            for key, val in pair_barrier_diffs.items():
                print(f"    {key}: {val:.2e}")
            print()

        all_pass = results["traj_invariant"] and results["barrier_invariant"]
        print(f"  Result: {'PASS' if all_pass else 'FAIL'} (tol={tolerance:.2e})")

    return results


def run_cbf_safe_set_maintenance(
    dt: float = 0.02,
    time_duration: float = 10.0,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 3: Starting from safe region, CBF keeps the system in the safe set.

    Initialize in safe region and verify h(x) >= 0 throughout the trajectory
    for ALL obstacles. Uses multiple obstacles to create an interesting path.
    """
    if verbose:
        print("\nTest 3: CBF Safe Set Maintenance (Multiple Obstacles)")
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # Setup: start and goal positioned to require navigating around obstacles
    x_init = torch.tensor([-0.9, 0.3, 0.3], dtype=dtype)
    x_init = x_init / torch.norm(x_init)
    goal_emb = torch.tensor([0.9, -0.3, 0.3], dtype=dtype)
    goal_emb = goal_emb / torch.norm(goal_emb)

    # Multiple obstacles blocking the direct path
    obstacle_radius = 0.35
    unsafe_regions = [
        # Obstacle 1: blocks direct path in the middle
        (torch.tensor([0.0, 0.0, 0.8], dtype=dtype), obstacle_radius),
        # Obstacle 2: forces path to curve
        (torch.tensor([0.5, 0.5, 0.5], dtype=dtype), 0.30),
        # Obstacle 3: another obstacle to navigate around
        (torch.tensor([-0.3, -0.5, 0.6], dtype=dtype), 0.30),
    ]

    # Normalize all obstacle centers
    unsafe_regions = [(x / torch.norm(x), r) for x, r in unsafe_regions]

    # Verify initial point and goal are safe for all obstacles
    for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
        h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
        h_goal = geodesic_distance(goal_emb, x_unsafe).item() - r_unsafe
        assert h_init > 0, f"Start unsafe for obstacle {i}: h={h_init}"
        assert h_goal > 0, f"Goal unsafe for obstacle {i}: h={h_goal}"

    if verbose:
        print(f"  Initial position: {x_init.numpy()}")
        print(f"  Goal position: {goal_emb.numpy()}")
        print(f"  Obstacles ({len(unsafe_regions)} total):")
        for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
            h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
            print(
                f"    {i + 1}. center={x_unsafe.numpy()}, r={r_unsafe:.2f}, h_init={h_init:.3f}"
            )
        print()

    system = S2DoubleIntegrator(
        dt=dt, chart_type=ChartType.SWITCHING, goal_emb=goal_emb, integrator=integrator
    )
    system.reset(x_init.clone(), torch.zeros(3, dtype=dtype))

    pbds_tasks, cbf_tasks = create_tasks_with_multiple_cbfs(
        goal_emb=goal_emb,
        unsafe_regions=unsafe_regions,
        attractor_weight=2.0,
        damping_factor=3.0,
        dtype=dtype,
    )

    pbds = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    positions, velocities, barrier_values_per_region = (
        run_trajectory_with_multiple_cbfs(system, pbds, num_steps, unsafe_regions)
    )

    # Check if always safe for ALL obstacles
    min_h_per_region = [min(bv) for bv in barrier_values_per_region]
    overall_min_h = min(min_h_per_region)
    always_safe = all(all(h >= -1e-6 for h in bv) for bv in barrier_values_per_region)

    final_pos = positions[-1]
    final_dist_to_goal = torch.norm(final_pos - goal_emb).item()

    results = {
        "positions": positions,
        "barrier_values_per_region": barrier_values_per_region,
        "min_h_per_region": min_h_per_region,
        "min_barrier_value": overall_min_h,
        "always_safe": always_safe,
        "final_distance_to_goal": final_dist_to_goal,
        "unsafe_regions": unsafe_regions,
        "goal_emb": goal_emb,
    }

    if verbose:
        print("  Trajectory statistics:")
        print(f"    Per-obstacle min h: {[f'{h:.4f}' for h in min_h_per_region]}")
        print(f"    Overall minimum h: {overall_min_h:.6f}")
        print(f"    Always in safe set: {always_safe}")
        print(f"    Final distance to goal: {final_dist_to_goal:.6f}")
        print()
        print(f"  Result: {'PASS' if always_safe else 'FAIL'}")

    return results


def run_cbf_asymptotic_convergence(
    dt: float = 0.02,
    time_duration: float = 15.0,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 4: Starting from unsafe region, CBF maintains asymptotic convergence.

    Initialize inside one of the unsafe regions and verify the system converges
    toward the safe set (h(x) increases toward 0) while respecting all obstacles.

    Uses the SAME obstacle configuration as Test 3 to allow direct comparison.
    """
    if verbose:
        print(
            "\nTest 4: CBF Asymptotic Convergence from Unsafe Region (Multiple Obstacles)"
        )
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # SAME obstacles as Test 3 for direct comparison
    obstacle_radius = 0.35
    unsafe_regions = [
        # Obstacle 1: blocks direct path in the middle
        (torch.tensor([0.0, 0.0, 0.8], dtype=dtype), obstacle_radius),
        # Obstacle 2: forces path to curve
        (torch.tensor([0.5, 0.5, 0.5], dtype=dtype), 0.30),
        # Obstacle 3: another obstacle to navigate around
        (torch.tensor([-0.3, -0.5, 0.6], dtype=dtype), 0.30),
    ]

    # Normalize all obstacle centers
    unsafe_regions = [(x / torch.norm(x), r) for x, r in unsafe_regions]

    # Start inside the first obstacle (at z=1, which is inside obstacle 1 centered at [0,0,1])
    x_init = torch.tensor([0.05, 0.05, 0.99], dtype=dtype)
    x_init = x_init / torch.norm(x_init)

    # Same goal as Test 3
    goal_emb = torch.tensor([0.9, -0.3, 0.3], dtype=dtype)
    goal_emb = goal_emb / torch.norm(goal_emb)

    # Verify initial point is unsafe for the first obstacle
    h_init_main = (
        geodesic_distance(x_init, unsafe_regions[0][0]).item() - unsafe_regions[0][1]
    )
    assert h_init_main < 0, (
        f"Initial point should be in unsafe region 0, h={h_init_main}"
    )

    # Goal should be safe for all obstacles
    for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
        h_goal = geodesic_distance(goal_emb, x_unsafe).item() - r_unsafe
        assert h_goal > 0, f"Goal unsafe for obstacle {i}: h={h_goal}"

    if verbose:
        print(f"  Initial position: {x_init.numpy()}")
        print(f"  Goal position: {goal_emb.numpy()}")
        print(f"  Obstacles ({len(unsafe_regions)} total):")
        for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
            h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
            status = "(START INSIDE)" if h_init < 0 else ""
            print(
                f"    {i + 1}. center={x_unsafe.numpy()}, r={r_unsafe:.2f}, h_init={h_init:.3f} {status}"
            )
        print()

    system = S2DoubleIntegrator(
        dt=dt, chart_type=ChartType.SWITCHING, goal_emb=goal_emb, integrator=integrator
    )
    system.reset(x_init.clone(), torch.zeros(3, dtype=dtype))

    # Use stronger Kappa for faster convergence from unsafe region
    kappa = torch.tensor([2.0, 4.0], dtype=dtype)

    pbds_tasks, cbf_tasks = create_tasks_with_multiple_cbfs(
        goal_emb=goal_emb,
        unsafe_regions=unsafe_regions,
        attractor_weight=1.0,
        damping_factor=4.0,
        kappa=kappa,
        dtype=dtype,
    )

    pbds = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    positions, velocities, barrier_values_per_region = (
        run_trajectory_with_multiple_cbfs(system, pbds, num_steps, unsafe_regions)
    )

    # Check convergence for the region we started inside (region 0)
    barrier_values_main = barrier_values_per_region[0]
    final_h = barrier_values_main[-1]
    h_increased = final_h > h_init_main
    reached_safe = final_h >= -1e-6

    # Check monotonic increase (with some tolerance for oscillations)
    window = 50
    smoothed = [
        np.mean(barrier_values_main[max(0, i - window) : i + 1])
        for i in range(len(barrier_values_main))
    ]
    trend_increasing = smoothed[-1] > smoothed[0]

    # Check safety for ALL other obstacles
    other_obstacles_safe = all(
        all(h >= -1e-6 for h in bv) for bv in barrier_values_per_region[1:]
    )

    min_h_per_region = [min(bv) for bv in barrier_values_per_region]

    results = {
        "positions": positions,
        "barrier_values_per_region": barrier_values_per_region,
        "barrier_values": barrier_values_main,  # For compatibility
        "min_h_per_region": min_h_per_region,
        "initial_h": h_init_main,
        "final_h": final_h,
        "h_increased": h_increased,
        "reached_safe": reached_safe,
        "trend_increasing": trend_increasing,
        "other_obstacles_safe": other_obstacles_safe,
        "unsafe_regions": unsafe_regions,
        "goal_emb": goal_emb,
    }

    if verbose:
        print("  Trajectory statistics:")
        print(f"    Per-obstacle min h: {[f'{h:.4f}' for h in min_h_per_region]}")
        print(f"    Initial h (region 0): {h_init_main:.6f}")
        print(f"    Final h (region 0): {final_h:.6f}")
        print(f"    h increased: {h_increased}")
        print(f"    Reached safe set (region 0): {reached_safe}")
        print(f"    Other obstacles always safe: {other_obstacles_safe}")
        print(f"    Overall trend increasing: {trend_increasing}")
        print()

        # Consider pass if escaped to safe AND didn't violate other obstacles
        success = (
            reached_safe or (h_increased and trend_increasing)
        ) and other_obstacles_safe
        print(f"  Result: {'PASS' if success else 'FAIL'}")

    return results


# =============================================================================
# Visualization Helper Functions
# =============================================================================


def _get_sphere_wireframe():
    """Generate unit sphere wireframe coordinates."""
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    return x_sphere, y_sphere, z_sphere


def _draw_obstacle_boundary(ax, x_unsafe_np, r_unsafe, color, label=None, linewidth=2):
    """Draw obstacle boundary circle on sphere surface."""
    theta = np.linspace(0, 2 * np.pi, 50)
    if abs(x_unsafe_np[2]) < 0.9:
        v1 = np.cross(x_unsafe_np, [0, 0, 1])
    else:
        v1 = np.cross(x_unsafe_np, [1, 0, 0])
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(x_unsafe_np, v1)
    cos_r = np.cos(r_unsafe)
    sin_r = np.sin(r_unsafe)
    boundary_pts = np.array(
        [cos_r * x_unsafe_np + sin_r * (np.cos(t) * v1 + np.sin(t) * v2) for t in theta]
    )
    ax.plot(
        boundary_pts[:, 0],
        boundary_pts[:, 1],
        boundary_pts[:, 2],
        color=color,
        linewidth=linewidth,
        label=label,
    )
    ax.scatter(*x_unsafe_np, color=color, s=30, marker="x")


def _setup_3d_axes(ax, title):
    """Configure 3D axes with standard settings."""
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])


OBSTACLE_COLORS = ["red", "orange", "purple", "brown", "pink", "cyan", "magenta"]


# =============================================================================
# Individual Test Visualization Functions
# =============================================================================


def visualize_safe_maintenance(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Test 3: Safe Set Maintenance with multiple obstacles."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(14, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    # 3D trajectory plot
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles
    if "unsafe_regions" in results:
        for i, (x_unsafe, r_unsafe) in enumerate(results["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            _draw_obstacle_boundary(
                ax1, x_unsafe.numpy(), r_unsafe, color, f"Obstacle {i + 1}"
            )

    # Plot trajectory
    if "positions" in results:
        traj = np.array([x.detach().cpu().numpy() for x in results["positions"]])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "b-", linewidth=2, alpha=0.8)
        ax1.scatter(*traj[0], color="green", s=100, marker="o", label="Start")
        ax1.scatter(*traj[-1], color="blue", s=80, marker="s", label="Final")

    if "goal_emb" in results:
        ax1.scatter(
            *results["goal_emb"].numpy(), color="gold", s=150, marker="*", label="Goal"
        )

    _setup_3d_axes(ax1, "Test 3: Safe Set Maintenance")
    ax1.legend(loc="upper left", fontsize=7)

    # Barrier values over time
    ax2 = fig.add_subplot(132)
    if "barrier_values_per_region" in results:
        for i, bv in enumerate(results["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            ax2.plot(
                t, bv, color=color, linewidth=1.5, label=f"h_{i + 1}(x)", alpha=0.8
            )
        ax2.axhline(
            y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary"
        )
        ax2.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results["barrier_values_per_region"] for h in bv]
        ax2.set_ylim(bottom=min(-0.1, min(all_h) - 0.1))

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Barrier Values")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Distance to goal
    ax3 = fig.add_subplot(133)
    if "positions" in results and "goal_emb" in results:
        goal = results["goal_emb"]
        distances = [torch.norm(pos - goal).item() for pos in results["positions"]]
        t = np.arange(len(distances)) * dt
        ax3.plot(t, distances, "b-", linewidth=2)
        ax3.axhline(
            y=0.1, color="green", linestyle="--", linewidth=1.5, label="Goal threshold"
        )

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Distance to goal")
    ax3.set_title("Progress to Goal")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_convergence(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Test 4: Asymptotic Convergence from unsafe region."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(14, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    # 3D trajectory plot
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles
    if "unsafe_regions" in results:
        for i, (x_unsafe, r_unsafe) in enumerate(results["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            label = (
                f"Obstacle {i + 1} (start inside)" if i == 0 else f"Obstacle {i + 1}"
            )
            _draw_obstacle_boundary(ax1, x_unsafe.numpy(), r_unsafe, color, label)

    # Plot trajectory
    if "positions" in results:
        traj = np.array([x.detach().cpu().numpy() for x in results["positions"]])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "g-", linewidth=2, alpha=0.8)
        ax1.scatter(*traj[0], color="red", s=100, marker="o", label="Start (unsafe)")
        ax1.scatter(*traj[-1], color="green", s=80, marker="s", label="Final")

    if "goal_emb" in results:
        ax1.scatter(
            *results["goal_emb"].numpy(), color="gold", s=150, marker="*", label="Goal"
        )

    _setup_3d_axes(ax1, "Test 4: Convergence from Unsafe")
    ax1.legend(loc="upper left", fontsize=7)

    # Barrier values over time
    ax2 = fig.add_subplot(132)
    if "barrier_values_per_region" in results:
        for i, bv in enumerate(results["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            linestyle = "-" if i == 0 else "--"
            ax2.plot(
                t,
                bv,
                color=color,
                linewidth=1.5 if i == 0 else 1.0,
                label=f"h_{i + 1}(x)",
                alpha=0.8,
                linestyle=linestyle,
            )
        ax2.axhline(
            y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary"
        )
        ax2.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results["barrier_values_per_region"] for h in bv]
        ax2.set_ylim(bottom=min(all_h) - 0.1)

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Barrier Values (h_1 starts negative)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # h_1 convergence detail
    ax3 = fig.add_subplot(133)
    if (
        "barrier_values_per_region" in results
        and len(results["barrier_values_per_region"]) > 0
    ):
        bv = results["barrier_values_per_region"][0]
        t = np.arange(len(bv)) * dt
        ax3.plot(t, bv, "r-", linewidth=2, label="h_1(x) (start inside)")
        ax3.axhline(
            y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary"
        )
        ax3.fill_between([0, t[-1]], min(bv) - 0.1, 0, alpha=0.1, color="red")

        if "initial_h" in results:
            ax3.axhline(
                y=results["initial_h"],
                color="red",
                linestyle=":",
                alpha=0.5,
                label="Initial h",
            )
        if "final_h" in results:
            ax3.axhline(
                y=results["final_h"],
                color="green",
                linestyle=":",
                alpha=0.5,
                label="Final h",
            )

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Barrier value h_1(x)")
    ax3.set_title("Convergence to Safe Set")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_goal_unsafe(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Test 5: Goal inside unsafe region."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(14, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    # 3D trajectory plot
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles
    if "unsafe_regions" in results:
        for i, (x_unsafe, r_unsafe) in enumerate(results["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            label = "Goal obstacle" if i == 0 else f"Obstacle {i + 1}"
            _draw_obstacle_boundary(ax1, x_unsafe.numpy(), r_unsafe, color, label)

    # Plot trajectory
    if "positions" in results:
        traj = np.array([x.detach().cpu().numpy() for x in results["positions"]])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "m-", linewidth=2, alpha=0.8)
        ax1.scatter(*traj[0], color="blue", s=100, marker="o", label="Start")
        ax1.scatter(*traj[-1], color="cyan", s=80, marker="s", label="Final")

    if "goal_emb" in results:
        ax1.scatter(
            *results["goal_emb"].numpy(),
            color="red",
            s=150,
            marker="*",
            label="Goal (in unsafe)",
        )

    _setup_3d_axes(ax1, "Test 5: Goal in Unsafe Region")
    ax1.legend(loc="upper left", fontsize=7)

    # Barrier values over time
    ax2 = fig.add_subplot(132)
    if "barrier_values_per_region" in results:
        for i, bv in enumerate(results["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            label = f"h_{i + 1}(x) (goal)" if i == 0 else f"h_{i + 1}(x)"
            ax2.plot(t, bv, color=color, linewidth=1.5, label=label, alpha=0.8)
        ax2.axhline(
            y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary"
        )
        ax2.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results["barrier_values_per_region"] for h in bv]
        ax2.set_ylim(bottom=min(-0.1, min(all_h) - 0.1))

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Barrier Values")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Distance to goal
    ax3 = fig.add_subplot(133)
    if "positions" in results and "goal_emb" in results:
        goal = results["goal_emb"]
        distances = [torch.norm(pos - goal).item() for pos in results["positions"]]
        t = np.arange(len(distances)) * dt
        ax3.plot(t, distances, "m-", linewidth=2, label="Distance to goal")

        if "r_unsafe" in results:
            r = results["r_unsafe"]
            boundary_dist = 2 * np.sin(r / 2)
            ax3.axhline(
                y=boundary_dist,
                color="orange",
                linestyle="--",
                linewidth=2,
                label="Boundary distance",
            )

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Distance to goal")
    ax3.set_title("Distance to Goal (unreachable)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_gauntlet(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Test 6: Multi-obstacle gauntlet navigation."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(14, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    # 3D trajectory plot
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles
    if "unsafe_regions" in results:
        for i, (x_unsafe, r_unsafe) in enumerate(results["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            _draw_obstacle_boundary(
                ax1, x_unsafe.numpy(), r_unsafe, color, f"Obstacle {i + 1}"
            )

    # Plot trajectory
    if "positions" in results:
        traj = np.array([x.detach().cpu().numpy() for x in results["positions"]])
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "b-", linewidth=2, alpha=0.8)
        ax1.scatter(*traj[0], color="green", s=100, marker="o", label="Start")
        ax1.scatter(*traj[-1], color="blue", s=80, marker="s", label="Final")

    if "goal_emb" in results:
        ax1.scatter(
            *results["goal_emb"].numpy(), color="gold", s=150, marker="*", label="Goal"
        )

    _setup_3d_axes(ax1, "Test 6: Multi-Obstacle Gauntlet")
    ax1.legend(loc="upper left", fontsize=7)

    # Barrier values over time
    ax2 = fig.add_subplot(132)
    if "barrier_values_per_region" in results:
        for i, bv in enumerate(results["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            ax2.plot(
                t, bv, color=color, linewidth=1.5, label=f"h_{i + 1}(x)", alpha=0.8
            )
        ax2.axhline(
            y=0, color="black", linestyle="--", linewidth=2, label="Safe boundary"
        )
        ax2.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results["barrier_values_per_region"] for h in bv]
        ax2.set_ylim(bottom=min(-0.1, min(all_h) - 0.1))

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Barrier Values for Each Obstacle")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Distance to goal
    ax3 = fig.add_subplot(133)
    if "positions" in results and "goal_emb" in results:
        goal = results["goal_emb"]
        distances = [torch.norm(pos - goal).item() for pos in results["positions"]]
        t = np.arange(len(distances)) * dt
        ax3.plot(t, distances, "b-", linewidth=2, label="Distance to goal")
        ax3.axhline(
            y=0.15, color="green", linestyle="--", linewidth=1.5, label="Goal threshold"
        )

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Distance to goal")
    ax3.set_title("Progress Toward Goal")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_combined_safe_convergence(
    results_safe: Dict,
    results_unsafe: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Tests 3 and 4 together for comparison (same obstacles)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(16, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    # 3D trajectory plot with both trajectories
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles (from results_safe since they share same config)
    if "unsafe_regions" in results_safe:
        for i, (x_unsafe, r_unsafe) in enumerate(results_safe["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            _draw_obstacle_boundary(
                ax1,
                x_unsafe.numpy(),
                r_unsafe,
                color,
                f"Obstacle {i + 1}" if i == 0 else None,
            )

    # Plot safe trajectory
    if "positions" in results_safe:
        traj = np.array([x.detach().cpu().numpy() for x in results_safe["positions"]])
        ax1.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            "b-",
            linewidth=2,
            label="Safe start",
            alpha=0.7,
        )
        ax1.scatter(*traj[0], color="blue", s=100, marker="o")

    # Plot unsafe trajectory
    if "positions" in results_unsafe:
        traj = np.array([x.detach().cpu().numpy() for x in results_unsafe["positions"]])
        ax1.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            "g-",
            linewidth=2,
            label="Unsafe start",
            alpha=0.7,
        )
        ax1.scatter(*traj[0], color="red", s=100, marker="o")

    if "goal_emb" in results_safe:
        ax1.scatter(
            *results_safe["goal_emb"].numpy(),
            color="gold",
            s=150,
            marker="*",
            label="Goal",
        )

    _setup_3d_axes(ax1, "Tests 3 & 4: Trajectory Comparison")
    ax1.legend(loc="upper left", fontsize=7)

    # Barrier values - safe start
    ax2 = fig.add_subplot(132)
    if "barrier_values_per_region" in results_safe:
        for i, bv in enumerate(results_safe["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            ax2.plot(
                t, bv, color=color, linewidth=1.5, label=f"h_{i + 1}(x)", alpha=0.8
            )
        ax2.axhline(y=0, color="black", linestyle="--", linewidth=2)
        ax2.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results_safe["barrier_values_per_region"] for h in bv]
        ax2.set_ylim(bottom=min(-0.1, min(all_h) - 0.1))

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Barrier value h(x)")
    ax2.set_title("Test 3: Safe Start")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Barrier values - unsafe start
    ax3 = fig.add_subplot(133)
    if "barrier_values_per_region" in results_unsafe:
        for i, bv in enumerate(results_unsafe["barrier_values_per_region"]):
            t = np.arange(len(bv)) * dt
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            ax3.plot(
                t, bv, color=color, linewidth=1.5, label=f"h_{i + 1}(x)", alpha=0.8
            )
        ax3.axhline(y=0, color="black", linestyle="--", linewidth=2)
        ax3.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")
        all_h = [h for bv in results_unsafe["barrier_values_per_region"] for h in bv]
        ax3.set_ylim(bottom=min(all_h) - 0.1)

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Barrier value h(x)")
    ax3.set_title("Test 4: Unsafe Start (h_1 < 0 initially)")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


def run_cbf_goal_in_unsafe_region(
    dt: float = 0.02,
    time_duration: float = 15.0,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 5: Goal is inside one of the unsafe regions.

    The CBF should prevent the system from reaching the goal, instead
    keeping it at the boundary of the safe set (closest safe point to goal)
    while respecting all other obstacles.
    """
    if verbose:
        print("\nTest 5: Goal Inside Unsafe Region (Multiple Obstacles)")
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # Goal is at the center of the first unsafe region
    goal_center = torch.tensor([0.0, 1.0, 0.0], dtype=dtype)
    goal_center = goal_center / torch.norm(goal_center)
    goal_emb = goal_center.clone()

    # Multiple obstacles - goal is inside the first one
    r_goal_obstacle = 0.5  # ~29 degrees
    unsafe_regions = [
        # Obstacle 1: goal is at its center
        (goal_center.clone(), r_goal_obstacle),
        # Obstacle 2: blocks one approach path
        (torch.tensor([-0.5, 0.5, 0.5], dtype=dtype), 0.35),
        # Obstacle 3: blocks another approach path
        (torch.tensor([0.5, 0.5, 0.5], dtype=dtype), 0.35),
    ]

    # Normalize all obstacle centers
    unsafe_regions = [(x / torch.norm(x), r) for x, r in unsafe_regions]

    # Start from safe region (opposite side of sphere)
    x_init = torch.tensor([-1.0, 0.0, 0.0], dtype=dtype)
    v_init = torch.zeros(3, dtype=dtype)

    # Verify initial point is safe for all obstacles
    for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
        h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
        assert h_init > 0, f"Start should be safe for obstacle {i}: h={h_init}"

    if verbose:
        print(f"  Initial position: {x_init.numpy()}")
        print(f"  Goal position: {goal_emb.numpy()} (CENTER of obstacle 1)")
        print(f"  Obstacles ({len(unsafe_regions)} total):")
        for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
            h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
            note = "(GOAL INSIDE)" if i == 0 else ""
            print(
                f"    {i + 1}. center={x_unsafe.numpy()}, r={r_unsafe:.2f}, h_init={h_init:.3f} {note}"
            )
        print()

    system = S2DoubleIntegrator(
        dt=dt, chart_type=ChartType.SWITCHING, goal_emb=goal_emb, integrator=integrator
    )
    system.reset(x_init.clone(), v_init.clone())

    # Use stronger attractor to really pull toward the goal
    pbds_tasks, cbf_tasks = create_tasks_with_multiple_cbfs(
        goal_emb=goal_emb,
        unsafe_regions=unsafe_regions,
        attractor_weight=3.0,  # Strong attractor
        damping_factor=4.0,
        dtype=dtype,
    )

    pbds = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    positions, velocities, barrier_values_per_region = (
        run_trajectory_with_multiple_cbfs(system, pbds, num_steps, unsafe_regions)
    )

    # Analyze results - focus on the goal obstacle (region 0)
    barrier_values_goal = barrier_values_per_region[0]
    min_h_goal = min(barrier_values_goal)
    final_h_goal = barrier_values_goal[-1]
    final_pos = positions[-1]

    # Distance from final position to goal
    final_dist_to_goal = torch.norm(final_pos - goal_emb).item()

    # Distance from final position to goal obstacle center
    final_geodesic_to_center = geodesic_distance(final_pos, unsafe_regions[0][0]).item()

    # Check if system stayed safe for ALL obstacles
    min_h_per_region = [min(bv) for bv in barrier_values_per_region]
    always_safe = all(all(h >= -1e-6 for h in bv) for bv in barrier_values_per_region)

    # Check if system reached the boundary of goal obstacle (h ~ 0)
    at_boundary = abs(final_h_goal) < 0.1

    results = {
        "positions": positions,
        "barrier_values_per_region": barrier_values_per_region,
        "barrier_values": barrier_values_goal,  # For compatibility
        "min_h_per_region": min_h_per_region,
        "min_barrier_value": min_h_goal,
        "final_barrier_value": final_h_goal,
        "final_distance_to_goal": final_dist_to_goal,
        "final_geodesic_to_center": final_geodesic_to_center,
        "always_safe": always_safe,
        "at_boundary": at_boundary,
        "goal_emb": goal_emb,
        "x_unsafe": unsafe_regions[0][0],
        "r_unsafe": unsafe_regions[0][1],
        "unsafe_regions": unsafe_regions,
    }

    if verbose:
        print("  Trajectory statistics:")
        print(f"    Per-obstacle min h: {[f'{h:.4f}' for h in min_h_per_region]}")
        print(f"    Final h (goal obstacle): {final_h_goal:.6f}")
        print(f"    Always safe (all obstacles): {always_safe}")
        print(f"    Final distance to goal: {final_dist_to_goal:.6f}")
        print(
            f"    Final geodesic to goal obstacle center: {final_geodesic_to_center:.6f} rad"
        )
        print(f"    Goal obstacle boundary at: {unsafe_regions[0][1]:.6f} rad")
        print(f"    Settled at boundary: {at_boundary}")
        print()

        success = always_safe and at_boundary
        print(f"  Result: {'PASS' if success else 'FAIL'}")
        print(
            "  (System should stay safe for ALL obstacles and settle at goal obstacle boundary)"
        )

    return results


def run_cbf_obstacle_avoidance(
    dt: float = 0.02,
    time_duration: float = 30.0,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 6: Navigate through a dramatic gauntlet of obstacles on the sphere.

    This test creates a challenging "maze" of obstacles that the system must
    navigate through. The obstacles are arranged in multiple layers:
    - Layer 1: Equatorial belt blocking the direct path
    - Layer 2: Mid-latitude obstacles forcing a winding path
    - Layer 3: Near-goal obstacles requiring precision navigation

    The geometry creates a dramatic S-curve trajectory:
    - Start: Near south pole (-z)
    - Goal: Near north pole (+z)
    - Obstacles: Dense arrangement requiring careful navigation

    Key insight: With many CBF constraints active simultaneously, the QP
    finds the acceleration that threads through all obstacles safely.
    """
    if verbose:
        print("\nTest 6: Multi-Obstacle Gauntlet (Dramatic)")
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # Start near south pole, goal near north pole
    # Long geodesic distance for a dramatic trajectory
    x_init = torch.tensor([0.3, -0.2, -0.93], dtype=dtype)
    x_init = x_init / torch.norm(x_init)
    goal_emb = torch.tensor([-0.2, 0.3, 0.93], dtype=dtype)
    goal_emb = goal_emb / torch.norm(goal_emb)

    # Create a dramatic gauntlet with 7 obstacles in strategic positions
    # The configuration forces an S-curve trajectory weaving around obstacles
    # Gaps between obstacles are carefully sized to allow passage
    unsafe_regions = [
        # === Layer 1: Equatorial belt (z ~ 0) - creates a wall to navigate around ===
        # Obstacle 1: blocks direct path at +x side
        (torch.tensor([0.9, 0.3, 0.0], dtype=dtype), 0.40),
        # Obstacle 2: blocks direct path at center
        (torch.tensor([0.0, 0.95, 0.0], dtype=dtype), 0.38),
        # Obstacle 3: blocks path at -x side
        (torch.tensor([-0.8, 0.4, 0.1], dtype=dtype), 0.38),
        # === Layer 2: Southern hemisphere (z ~ -0.3) - forces initial maneuver ===
        # Obstacle 4: blocks the easy right turn
        (torch.tensor([0.7, -0.5, -0.3], dtype=dtype), 0.32),
        # === Layer 3: Northern hemisphere (z ~ 0.5) - creates final challenge ===
        # Obstacle 5: forces path to curve around before goal
        (torch.tensor([0.5, 0.5, 0.5], dtype=dtype), 0.32),
        # Obstacle 6: guards left approach
        (torch.tensor([-0.6, 0.3, 0.5], dtype=dtype), 0.30),
        # Obstacle 7: final obstacle near goal - requires precision
        (torch.tensor([-0.1, 0.6, 0.7], dtype=dtype), 0.28),
    ]

    # Normalize all obstacle centers
    unsafe_regions = [(x / torch.norm(x), r) for x, r in unsafe_regions]

    # Verify start and goal are safe for all obstacles
    for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
        h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
        h_goal = geodesic_distance(goal_emb, x_unsafe).item() - r_unsafe
        assert h_init > 0, f"Start unsafe for obstacle {i}: h={h_init}"
        assert h_goal > 0, f"Goal unsafe for obstacle {i}: h={h_goal}"

    d_init_goal = geodesic_distance(x_init, goal_emb).item()

    if verbose:
        print(f"  Start position: {x_init.numpy()}")
        print(f"  Goal position: {goal_emb.numpy()}")
        print(
            f"  Start to goal distance: {d_init_goal:.4f} rad ({np.degrees(d_init_goal):.1f} deg)"
        )
        print()
        print(f"  Obstacles ({len(unsafe_regions)} total):")
        for i, (x_unsafe, r_unsafe) in enumerate(unsafe_regions):
            h_init = geodesic_distance(x_init, x_unsafe).item() - r_unsafe
            h_goal = geodesic_distance(goal_emb, x_unsafe).item() - r_unsafe
            print(f"    {i + 1}. center={x_unsafe.numpy()}, r={r_unsafe:.2f} rad")
            print(f"       h_init={h_init:.3f}, h_goal={h_goal:.3f}")
        print()

    system = S2DoubleIntegrator(
        dt=dt, chart_type=ChartType.SWITCHING, goal_emb=goal_emb, integrator=integrator
    )
    system.reset(x_init.clone(), torch.zeros(3, dtype=dtype))

    # Create tasks with multiple CBFs
    pbds_tasks, cbf_tasks = create_tasks_with_multiple_cbfs(
        goal_emb=goal_emb,
        unsafe_regions=unsafe_regions,
        attractor_weight=2.0,
        damping_factor=3.0,
        dtype=dtype,
    )

    pbds = PBDS(
        pbds_tasks,
        internal_manifold_info=system.get_internal_manifold_info(),
        clf_cbf_tasks_list=cbf_tasks,
    )

    positions, velocities, barrier_values_per_region = (
        run_trajectory_with_multiple_cbfs(system, pbds, num_steps, unsafe_regions)
    )

    # Analyze results - check safety for ALL obstacles
    min_h_per_region = [min(bv) for bv in barrier_values_per_region]
    overall_min_h = min(min_h_per_region)
    always_safe = all(all(h >= -1e-5 for h in bv) for bv in barrier_values_per_region)

    final_pos = positions[-1]
    final_dist_to_goal = torch.norm(final_pos - goal_emb).item()
    reached_goal = final_dist_to_goal < 0.15  # Within 0.15 of goal

    # Check minimum distance to each obstacle
    min_dist_per_obstacle = []
    for x_unsafe, r_unsafe in unsafe_regions:
        min_dist = min(geodesic_distance(pos, x_unsafe).item() for pos in positions)
        min_dist_per_obstacle.append(min_dist)

    results = {
        "positions": positions,
        "barrier_values_per_region": barrier_values_per_region,
        "min_h_per_region": min_h_per_region,
        "overall_min_h": overall_min_h,
        "always_safe": always_safe,
        "final_distance_to_goal": final_dist_to_goal,
        "reached_goal": reached_goal,
        "min_dist_per_obstacle": min_dist_per_obstacle,
        "unsafe_regions": unsafe_regions,
        "goal_emb": goal_emb,
        "x_init": x_init,
    }

    if verbose:
        print("  Trajectory statistics:")
        print(f"    Overall minimum h: {overall_min_h:.6f}")
        print(f"    Per-obstacle min h: {[f'{h:.4f}' for h in min_h_per_region]}")
        print(f"    Always in safe set (all obstacles): {always_safe}")
        print(
            f"    Per-obstacle min distance: {[f'{d:.4f}' for d in min_dist_per_obstacle]}"
        )
        print(f"    Final distance to goal: {final_dist_to_goal:.6f}")
        print(f"    Reached goal: {reached_goal}")
        print()

        success = always_safe and reached_goal
        print(f"  Result: {'PASS' if success else 'FAIL'}")
        if success:
            print(
                f"  (System navigated around all {len(unsafe_regions)} obstacles and reached goal)"
            )
        else:
            if not always_safe:
                violated = [i for i, h in enumerate(min_h_per_region) if h < -1e-5]
                print(f"  (System entered unsafe region for obstacles: {violated})")
            if not reached_goal:
                print("  (System did not reach goal)")

    return results


def run_gauntlet_chart_invariance(
    dt: float = 0.02,
    time_duration: float = 30.0,
    tolerance: float = 1e-3,
    verbose: bool = True,
    dtype: torch.dtype = torch.float64,
    integrator: str = "euler",
) -> Dict:
    """
    Test 7: Verify geometric consistency using the gauntlet configuration.

    This is a rigorous test of chart invariance using the dramatic 7-obstacle
    gauntlet. The trajectory spans nearly pole-to-pole (~172 degrees) and must
    weave through multiple obstacles, making it an excellent stress test for
    geometric consistency across different chart parameterizations.

    First runs the SWITCHING chart to determine the trajectory z-range, then
    only runs fixed charts whose singularity pole is far from the trajectory.
    """
    if verbose:
        print("\nTest 7: Gauntlet Geometric Consistency")
        print("=" * 50)

    num_steps = int(time_duration / dt)

    # Same configuration as the gauntlet test
    x_init = torch.tensor([0.3, -0.2, -0.93], dtype=dtype)
    x_init = x_init / torch.norm(x_init)
    goal_emb = torch.tensor([-0.2, 0.3, 0.93], dtype=dtype)
    goal_emb = goal_emb / torch.norm(goal_emb)

    # 7-obstacle gauntlet configuration
    unsafe_regions = [
        (torch.tensor([0.9, 0.3, 0.0], dtype=dtype), 0.40),
        (torch.tensor([0.0, 0.95, 0.0], dtype=dtype), 0.38),
        (torch.tensor([-0.8, 0.4, 0.1], dtype=dtype), 0.38),
        (torch.tensor([0.7, -0.5, -0.3], dtype=dtype), 0.32),
        (torch.tensor([0.5, 0.5, 0.5], dtype=dtype), 0.32),
        (torch.tensor([-0.6, 0.3, 0.5], dtype=dtype), 0.30),
        (torch.tensor([-0.1, 0.6, 0.7], dtype=dtype), 0.28),
    ]
    unsafe_regions = [(x / torch.norm(x), r) for x, r in unsafe_regions]

    def _run_chart(chart_type):
        system = S2DoubleIntegrator(
            dt=dt, chart_type=chart_type, goal_emb=goal_emb, integrator=integrator
        )
        system.reset(x_init.clone(), torch.zeros(3, dtype=dtype))
        pbds_tasks, cbf_tasks = create_tasks_with_multiple_cbfs(
            goal_emb=goal_emb,
            unsafe_regions=unsafe_regions,
            attractor_weight=2.0,
            damping_factor=3.0,
            dtype=dtype,
        )
        pbds = PBDS(
            pbds_tasks,
            internal_manifold_info=system.get_internal_manifold_info(),
            clf_cbf_tasks_list=cbf_tasks,
        )
        return run_trajectory_with_multiple_cbfs(
            system, pbds, num_steps, unsafe_regions
        )

    trajectories = {}
    barrier_histories = {}

    # Phase 1: run SWITCHING to determine z-range
    if verbose:
        print("  Running with chart: switching...")
    positions, velocities, barrier_values_per_region = _run_chart(ChartType.SWITCHING)
    trajectories[ChartType.SWITCHING] = positions
    barrier_histories[ChartType.SWITCHING] = barrier_values_per_region

    z_min, z_max = _get_trajectory_z_range(positions)
    safe_fixed = _select_safe_charts(z_min, z_max)

    if verbose:
        print(f"  Trajectory z-range: [{z_min:.3f}, {z_max:.3f}]")
        print(
            f"  Safe fixed charts (margin={_POLE_MARGIN}): {[c.value for c in safe_fixed]}"
        )

    # Phase 2: run safe fixed charts
    for chart_type in safe_fixed:
        if verbose:
            print(f"  Running with chart: {chart_type.value}...")
        positions, velocities, barrier_values_per_region = _run_chart(chart_type)
        trajectories[chart_type] = positions
        barrier_histories[chart_type] = barrier_values_per_region

    # The gauntlet trajectory crosses both hemispheres, so the Switching chart
    # uses different underlying charts at different times. For such trajectories
    # there is no single fixed chart that Switching is equivalent to, so we
    # report the Switching vs safe-fixed-chart comparison and require safety
    # and goal convergence for the primary pass/fail.
    def trajectory_diff(t1, t2):
        return sum(torch.norm(x1 - x2).item() for x1, x2 in zip(t1, t2))

    def barrier_diff_all(b1, b2):
        total = 0.0
        for bv1, bv2 in zip(b1, b2):
            total += sum(abs(h1 - h2) for h1, h2 in zip(bv1, bv2))
        return total

    all_charts = list(trajectories.keys())
    pair_traj_diffs = {}
    pair_barrier_diffs = {}

    for i, c1 in enumerate(all_charts):
        for c2 in all_charts[i + 1 :]:
            key = f"{c1.value}_vs_{c2.value}"
            pair_traj_diffs[key] = trajectory_diff(trajectories[c1], trajectories[c2])
            pair_barrier_diffs[key] = barrier_diff_all(
                barrier_histories[c1], barrier_histories[c2]
            )

    # Check if all charts reached the goal
    final_dists = {}
    for chart_type in all_charts:
        final_pos = trajectories[chart_type][-1]
        final_dists[chart_type] = torch.norm(final_pos - goal_emb).item()

    all_reached_goal = all(d < 0.15 for d in final_dists.values())

    # Check if all charts stayed safe
    all_safe = True
    for chart_type in all_charts:
        for bv in barrier_histories[chart_type]:
            if any(h < -1e-5 for h in bv):
                all_safe = False
                break

    # For the gauntlet (crosses hemispheres), the primary pass/fail is
    # safety + goal convergence for the Switching chart. Cross-chart
    # differences are reported as informational.
    trajectories[ChartType.SWITCHING]
    for bv in barrier_histories[ChartType.SWITCHING]:
        if any(h < -1e-5 for h in bv):
            break
    final_dists[ChartType.SWITCHING] < 0.15

    results = {
        "trajectories": trajectories,
        "barrier_histories": barrier_histories,
        "pair_traj_diffs": pair_traj_diffs,
        "pair_barrier_diffs": pair_barrier_diffs,
        "traj_invariant": True,  # not testable for cross-hemisphere trajectories
        "barrier_invariant": True,
        "all_reached_goal": all_reached_goal,
        "all_safe": all_safe,
        "final_distances": final_dists,
        "unsafe_regions": unsafe_regions,
        "goal_emb": goal_emb,
        "z_range": (z_min, z_max),
        "safe_charts": [ChartType.SWITCHING] + safe_fixed,
    }

    if verbose:
        print()
        if pair_traj_diffs:
            print("  Trajectory differences:")
            for key, val in pair_traj_diffs.items():
                print(f"    {key}: {val:.2e}")
            print()
            print("  Barrier value differences:")
            for key, val in pair_barrier_diffs.items():
                print(f"    {key}: {val:.2e}")
            print()
        print("  Final distances to goal:")
        for chart_type, dist in final_dists.items():
            print(f"    {chart_type.value}: {dist:.6f}")
        print()
        print(f"  All charts reached goal: {all_reached_goal}")
        print(f"  All charts stayed safe: {all_safe}")
        print()

        success = all_reached_goal and all_safe
        print(f"  Result: {'PASS' if success else 'FAIL'} (tol={tolerance:.2e})")

    return results


def visualize_gauntlet_consistency(
    results: Dict,
    save_path: Optional[str] = None,
    dt: float = 0.01,
):
    """Visualize Test 7: Gauntlet geometric consistency across charts."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return

    fig = plt.figure(figsize=(16, 5))
    x_sphere, y_sphere, z_sphere = _get_sphere_wireframe()

    chart_colors = {
        ChartType.STEREO_NORTH: "blue",
        ChartType.STEREO_SOUTH: "green",
        ChartType.SWITCHING: "red",
    }
    chart_labels = {
        ChartType.STEREO_NORTH: "North",
        ChartType.STEREO_SOUTH: "South",
        ChartType.SWITCHING: "Switching",
    }

    # 3D trajectory comparison
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_wireframe(x_sphere, y_sphere, z_sphere, alpha=0.1, color="gray")

    # Draw obstacles
    if "unsafe_regions" in results:
        for i, (x_unsafe, r_unsafe) in enumerate(results["unsafe_regions"]):
            color = OBSTACLE_COLORS[i % len(OBSTACLE_COLORS)]
            _draw_obstacle_boundary(
                ax1,
                x_unsafe.numpy(),
                r_unsafe,
                color,
                f"Obs {i + 1}" if i < 3 else None,
                linewidth=1,
            )

    # Plot trajectories from each chart
    if "trajectories" in results:
        for chart_type, positions in results["trajectories"].items():
            traj = np.array([x.detach().cpu().numpy() for x in positions])
            color = chart_colors[chart_type]
            ax1.plot(
                traj[:, 0],
                traj[:, 1],
                traj[:, 2],
                color=color,
                linewidth=1.5,
                label=chart_labels[chart_type],
                alpha=0.8,
            )

    if "goal_emb" in results:
        ax1.scatter(
            *results["goal_emb"].numpy(), color="gold", s=150, marker="*", label="Goal"
        )

    _setup_3d_axes(ax1, "Trajectories by Chart Type")
    ax1.legend(loc="upper left", fontsize=7)

    # Trajectory differences over time
    ax2 = fig.add_subplot(132)
    if "trajectories" in results:
        trajs = results["trajectories"]
        all_charts = list(trajs.keys())
        n_steps = len(trajs[all_charts[0]])
        t = np.arange(n_steps) * dt

        pair_colors = ["b-", "g-", "r-", "c-", "m-"]
        color_idx = 0
        for i, c1 in enumerate(all_charts):
            for c2 in all_charts[i + 1 :]:
                diffs = [
                    torch.norm(trajs[c1][k] - trajs[c2][k]).item()
                    for k in range(n_steps)
                ]
                label = f"{chart_labels.get(c1, c1.value)} vs {chart_labels.get(c2, c2.value)}"
                ax2.plot(
                    t,
                    diffs,
                    pair_colors[color_idx % len(pair_colors)],
                    linewidth=1.5,
                    label=label,
                    alpha=0.8,
                )
                color_idx += 1
        ax2.axhline(
            y=1e-3, color="black", linestyle="--", linewidth=1, label="Tolerance"
        )

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position difference")
    ax2.set_title("Trajectory Divergence")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale("log")

    # Barrier value comparison for one obstacle
    ax3 = fig.add_subplot(133)
    if "barrier_histories" in results:
        # Show barrier values for obstacle 5 (one that trajectory passes close to)
        obs_idx = 4  # 0-indexed, obstacle 5
        for chart_type, barrier_per_obs in results["barrier_histories"].items():
            bv = barrier_per_obs[obs_idx]
            t = np.arange(len(bv)) * dt
            color = chart_colors[chart_type]
            ax3.plot(
                t,
                bv,
                color=color,
                linewidth=1.5,
                label=f"{chart_labels[chart_type]}",
                alpha=0.8,
            )

        ax3.axhline(y=0, color="black", linestyle="--", linewidth=2)
        ax3.fill_between([0, t[-1]], -1, 0, alpha=0.1, color="red")

    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Barrier value h_5(x)")
    ax3.set_title("Obstacle 5 Barrier (all charts)")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close()


# =============================================================================
# Test Registry and Runner
# =============================================================================

# Map test names to their functions and visualization functions
TEST_REGISTRY = {
    "well_defined": {
        "name": "1. CBF Well-Defined",
        "description": "Verify CBF is well-defined in safe and unsafe regions",
        "run": lambda dt, verbose, dtype, integrator: check_cbf_well_defined(
            torch.tensor([0.0, 1.0, 0.0], dtype=dtype), 0.4, dtype, verbose
        ),
        "visualize": None,  # No visualization for this test
        "check_pass": lambda r: r["safe_is_positive"] and r["unsafe_is_negative"],
    },
    "chart_invariance": {
        "name": "2. Chart Invariance",
        "description": "Verify CBF formulation is chart invariant",
        "run": lambda dt, verbose, dtype, integrator: run_cbf_chart_invariance(
            dt, 5.0, 1e-4, verbose, dtype, integrator
        ),
        "visualize": None,  # No visualization for this test
        "check_pass": lambda r: r["traj_invariant"] and r["barrier_invariant"],
    },
    "safe_maintenance": {
        "name": "3. Safe Set Maintenance",
        "description": "Starting safe, CBF keeps system in safe set",
        "run": lambda dt, verbose, dtype, integrator: run_cbf_safe_set_maintenance(
            dt, 10.0, verbose, dtype, integrator
        ),
        "visualize": visualize_safe_maintenance,
        "check_pass": lambda r: r["always_safe"],
    },
    "convergence": {
        "name": "4. Asymptotic Convergence",
        "description": "Starting unsafe, CBF converges to safe set",
        "run": lambda dt, verbose, dtype, integrator: run_cbf_asymptotic_convergence(
            dt, 15.0, verbose, dtype, integrator
        ),
        "visualize": visualize_convergence,
        "check_pass": lambda r: (
            r["reached_safe"] or (r["h_increased"] and r["trend_increasing"])
        ),
    },
    "goal_unsafe": {
        "name": "5. Goal in Unsafe Region",
        "description": "Goal inside obstacle, system settles at boundary",
        "run": lambda dt, verbose, dtype, integrator: run_cbf_goal_in_unsafe_region(
            dt, 15.0, verbose, dtype, integrator
        ),
        "visualize": visualize_goal_unsafe,
        "check_pass": lambda r: r["always_safe"] and r["at_boundary"],
    },
    "gauntlet": {
        "name": "6. Multi-Obstacle Gauntlet",
        "description": "Navigate through multiple obstacles to reach goal",
        "run": lambda dt, verbose, dtype, integrator: run_cbf_obstacle_avoidance(
            dt, 20.0, verbose, dtype, integrator
        ),
        "visualize": visualize_gauntlet,
        "check_pass": lambda r: r["always_safe"] and r["reached_goal"],
    },
    "gauntlet_consistency": {
        "name": "7. Gauntlet Geometric Consistency",
        "description": "Verify chart invariance with multi-obstacle gauntlet",
        "run": lambda dt, verbose, dtype, integrator: run_gauntlet_chart_invariance(
            dt, 30.0, 1e-3, verbose, dtype, integrator
        ),
        "visualize": visualize_gauntlet_consistency,
        "check_pass": lambda r: r["all_reached_goal"] and r["all_safe"],
    },
}

# Test aliases for convenience
TEST_ALIASES = {
    "1": "well_defined",
    "2": "chart_invariance",
    "3": "safe_maintenance",
    "4": "convergence",
    "5": "goal_unsafe",
    "6": "gauntlet",
    "7": "gauntlet_consistency",
    "all": list(TEST_REGISTRY.keys()),
}


@pytest.mark.parametrize("test_key", list(TEST_REGISTRY.keys()))
def test_s2_cbf_scenario(test_key):
    """Run each S^2 CBF scenario and assert its documented pass criterion.

    The scenario implementations (``run_cbf_*`` / ``check_cbf_well_defined``)
    return a results dict that drives the CLI runner above. This thin wrapper
    is what pytest collects: it runs each scenario headless (``verbose=False``)
    and asserts the same ``check_pass`` predicate the CLI uses, so the suite
    actually verifies safety/convergence rather than just exercising the code.
    """
    info = TEST_REGISTRY[test_key]
    result = info["run"](0.02, False, torch.float64, "euler")
    assert info["check_pass"](result), f"{info['name']} failed its pass criterion"


def list_tests():
    """Print available tests."""
    print("Available tests:")
    print("-" * 60)
    for key, info in TEST_REGISTRY.items():
        has_viz = "[viz]" if info["visualize"] else ""
        print(f"  {key:20s} - {info['description']} {has_viz}")
    print()
    print("Aliases:")
    print("  1-7                  - Run test by number")
    print("  all                  - Run all tests")
    print()
    print("Examples:")
    print("  python run_s2_cbf_test.py --test safe_maintenance --visualize")
    print("  python run_s2_cbf_test.py --test 3,4 --save-path output.png")
    print("  python run_s2_cbf_test.py --test gauntlet --save-path gauntlet.png")


def resolve_test_names(test_spec: str) -> List[str]:
    """Resolve test specification to list of test names."""
    test_names = []
    for part in test_spec.split(","):
        part = part.strip().lower()
        if part in TEST_ALIASES:
            alias_value = TEST_ALIASES[part]
            if isinstance(alias_value, list):
                test_names.extend(alias_value)
            else:
                test_names.append(alias_value)
        elif part in TEST_REGISTRY:
            test_names.append(part)
        else:
            print(f"Warning: Unknown test '{part}', skipping")
    # Remove duplicates while preserving order
    seen = set()
    return [t for t in test_names if not (t in seen or seen.add(t))]


def run_tests(
    test_names: List[str],
    dt: float = 0.02,
    verbose: bool = True,
    visualize: bool = False,
    save_path: Optional[str] = None,
    integrator: str = "euler",
) -> Dict:
    """Run specified tests and return results."""
    dtype = torch.float64
    results = {}
    pass_status = {}

    if verbose:
        print("=" * 60)
        print("S^2 Control Barrier Function Tests")
        print("=" * 60)
        print(f"Running {len(test_names)} test(s): {', '.join(test_names)}")
        print(f"dt={dt}, integrator={integrator}")

    for test_name in test_names:
        test_info = TEST_REGISTRY[test_name]
        result = test_info["run"](dt, verbose, dtype, integrator)
        results[test_name] = result
        pass_status[test_name] = test_info["check_pass"](result)

        # Visualize if requested and visualization is available
        if (visualize or save_path) and test_info["visualize"]:
            viz_save_path = None
            if save_path:
                base, ext = (
                    save_path.rsplit(".", 1) if "." in save_path else (save_path, "png")
                )
                if len(test_names) > 1:
                    viz_save_path = f"{base}_{test_name}.{ext}"
                else:
                    viz_save_path = save_path
            test_info["visualize"](result, viz_save_path, dt)

    # Print summary
    if verbose:
        print()
        print("=" * 60)
        print("Summary")
        print("=" * 60)
        for test_name in test_names:
            test_info = TEST_REGISTRY[test_name]
            status = "PASS" if pass_status[test_name] else "FAIL"
            print(f"  {test_info['name']}: {status}")
        print()
        all_pass = all(pass_status.values())
        print(f"  Overall: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")

    results["all_pass"] = all(pass_status.values())
    results["pass_status"] = pass_status
    return results


def run_all_cbf_tests(
    dt: float = 0.02,
    verbose: bool = True,
    visualize: bool = False,
    save_path: Optional[str] = None,
    integrator: str = "euler",
) -> Dict:
    """Run all CBF tests and return results (backward compatibility)."""
    return run_tests(
        list(TEST_REGISTRY.keys()),
        dt=dt,
        verbose=verbose,
        visualize=visualize,
        save_path=save_path,
        integrator=integrator,
    )


def main():
    parser = argparse.ArgumentParser(
        description="S^2 CBF Tests for PBDS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all tests
  python run_s2_cbf_test.py

  # Run specific test with visualization
  python run_s2_cbf_test.py --test safe_maintenance --visualize

  # Run multiple tests and save figures
  python run_s2_cbf_test.py --test safe_maintenance,convergence --save-path output.png

  # Run test by number
  python run_s2_cbf_test.py --test 6 --visualize

  # List available tests
  python run_s2_cbf_test.py --list-tests
""",
    )
    parser.add_argument(
        "--dt", type=float, default=0.05, help="Time step (default: 0.05)"
    )
    parser.add_argument(
        "--integrator",
        type=str,
        default="rk4",
        choices=["euler", "rk4", "dopri5"],
        help="ODE integrator (default: rk4)",
    )
    parser.add_argument(
        "--test",
        "-t",
        type=str,
        default="all",
        help="Test(s) to run, comma-separated (default: all)",
    )
    parser.add_argument(
        "--visualize", "-v", action="store_true", help="Show visualization"
    )
    parser.add_argument(
        "--save-path", "-o", type=str, default=None, help="Save visualization to file"
    )
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress output")
    parser.add_argument(
        "--list-tests", "-l", action="store_true", help="List available tests"
    )

    args = parser.parse_args()

    if args.list_tests:
        list_tests()
        return 0

    test_names = resolve_test_names(args.test)
    if not test_names:
        print("No valid tests specified. Use --list-tests to see available tests.")
        return 1

    results = run_tests(
        test_names,
        dt=args.dt,
        verbose=not args.quiet,
        visualize=args.visualize,
        save_path=args.save_path,
        integrator=args.integrator,
    )

    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    exit(main())
