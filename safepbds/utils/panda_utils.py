"""
Shared utilities for Panda arm experiments (pointing on S^2, pose on S^3).

Provides:
- Double-integrator CBF dynamics for arbitrary dimension
- Common PBDS task creation (attractor, damping, joint damping)
- Joint limit ECBF construction
- Workspace obstacle ECBF construction
- PBDS control step
"""

import torch
import numpy as np

from safepbds.pbds.pbds_task import (
    AttractorPBDSTask,
    DampingPBDSTask,
    CLFCBFTask,
)
from safepbds.utils.control_utils import (
    ControlBarrierFunction,
    BacksteppingControlBarrierFunction,
)


# ============================================================================
# Double-integrator CBF dynamics
# ============================================================================


def make_double_integrator_dynamics(n_dims: int, dtype: torch.dtype = torch.float64):
    """
    Create drift f(x) and control g(x) for a double-integrator on R^n.

    State: [position (n_dims), velocity (n_dims)]
    Dynamics: d/dt [pos; vel] = [vel; 0] + [0; I] * u

    Used by ECBF constraints on task spaces (pointing R^3, joint R^1, etc.).

    Args:
        n_dims: Dimension of the position space.
        dtype: Torch dtype.

    Returns:
        (f, g) callables for ControlBarrierFunction.
    """

    def f(state: torch.Tensor) -> torch.Tensor:
        state = state.flatten()
        v = state[n_dims : 2 * n_dims]
        return torch.cat([v, torch.zeros(n_dims, dtype=dtype)]).view(-1, 1)

    def g(state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                torch.zeros(n_dims, n_dims, dtype=dtype),
                torch.eye(n_dims, dtype=dtype),
            ],
            dim=0,
        )

    return f, g


# ============================================================================
# Joint limit ECBF
# ============================================================================


def make_joint_limit_ecbf_task(
    k: int,
    q_min: float,
    q_max: float,
    parent_manifold,
    poles: torch.Tensor,
    margin: float = 0.05,
    dtype: torch.dtype = torch.float64,
) -> CLFCBFTask:
    """
    Create a CLFCBFTask for joint limit avoidance on the k-th joint.

    Safety function: h(state) = (q_k - q_min_m)(q_max_m - q_k)
    where q_min_m = q_min + margin, q_max_m = q_max - margin.

    Args:
        k: Joint index.
        q_min: Lower joint limit.
        q_max: Upper joint limit.
        parent_manifold: SIGMA_SPACE enum value.
        poles: CBF pole placement (2,) tensor.
        margin: Safety margin inside limits (radians).
        dtype: Torch dtype.
    """
    q_min_m = q_min + margin
    q_max_m = q_max - margin

    def h(state: torch.Tensor) -> torch.Tensor:
        return (state[0] - q_min_m) * (q_max_m - state[0])

    f_dyn, g_dyn = make_double_integrator_dynamics(1, dtype)

    ecbf = ControlBarrierFunction(
        h=h,
        f=f_dyn,
        g=g_dyn,
        relative_degree=2,
        Kappa=poles.view(1, -1),
    )

    return CLFCBFTask(
        f=lambda sigma, _k=k: sigma.flatten()[_k : _k + 1],
        control_fn=ecbf,
        name=f"JointLimit_{k}",
        parent_manifold=parent_manifold,
    )


# ============================================================================
# Joint limit BCBF
# ============================================================================


def make_joint_limit_bcbf_task(
    k: int,
    q_min: float,
    q_max: float,
    parent_manifold,
    epsilon: float = 1.0,
    delta: float = 0.1,
    margin: float = 0.05,
    dtype: torch.dtype = torch.float64,
) -> CLFCBFTask:
    """
    Create a CLFCBFTask for joint limit avoidance on the k-th joint using BCBF.

    Position barrier: h0(q_k) = (q_k - q_min_m)(q_max_m - q_k)
    Uses BacksteppingControlBarrierFunction with identity metric (flat R^1).

    Args:
        k: Joint index.
        q_min: Lower joint limit.
        q_max: Upper joint limit.
        parent_manifold: SIGMA_SPACE enum value.
        epsilon: BCBF velocity error gain.
        delta: BCBF half-Sontag constant.
        margin: Safety margin inside limits (radians).
        dtype: Torch dtype.
    """
    q_min_m = q_min + margin
    q_max_m = q_max - margin

    def h0(pos: torch.Tensor) -> torch.Tensor:
        return (pos[0] - q_min_m) * (q_max_m - pos[0])

    bcbf = BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=None,
        christoffel_fn=None,
        n_dims=1,
        epsilon=epsilon,
        delta=delta,
    )

    return CLFCBFTask(
        f=lambda sigma, _k=k: sigma.flatten()[_k : _k + 1],
        control_fn=bcbf,
        name=f"JointLimit_{k}",
        parent_manifold=parent_manifold,
    )


# ============================================================================
# Workspace obstacle ECBF (DEPRECATED: uses body COM, not collision geometry)
# ============================================================================


def make_workspace_obstacle_ecbf_task(
    obstacle_pos: torch.Tensor,
    obstacle_radius: float,
    parent_manifold,
    name: str,
    poles: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> CLFCBFTask:
    """
    DEPRECATED: Uses body COM distance, which does not account for link
    collision geometry. Use make_collision_obstacle_cbf_task() instead.
    """
    x_obs = obstacle_pos.to(dtype).flatten()

    def h(state: torch.Tensor) -> torch.Tensor:
        return torch.norm(state[:3] - x_obs) - obstacle_radius

    f_dyn, g_dyn = make_double_integrator_dynamics(3, dtype)

    ecbf = ControlBarrierFunction(
        h=h,
        f=f_dyn,
        g=g_dyn,
        relative_degree=2,
        Kappa=poles.view(1, -1),
    )

    return CLFCBFTask(
        f=lambda sigma: sigma.flatten(),
        control_fn=ecbf,
        name=name,
        parent_manifold=parent_manifold,
    )


# ============================================================================
# Collision-geometry obstacle CBF (uses mj_geomDistance)
# ============================================================================


class MuJoCoCollisionCBF:
    """Per-geom CBF constraints using mj_geomDistance for collision geometry.

    For relative-degree-2 with double-integrator dynamics in R^7 joint space,
    one CBF constraint per collision geom:
        h_i(q) = mj_geomDistance(geom_i, obstacle) - safety_margin

    Using per-geom constraints (rather than a single min-over-geoms constraint)
    avoids non-smooth gradient issues when multiple geoms are equidistant from
    the obstacle: the min function's gradient switches discontinuously at tie
    points, producing incoherent finite-difference estimates.

    The CBF constraints are computed via finite differences since
    mj_geomDistance is a C function (not differentiable through autograd).

    Returns multi-row constraint matrices (num_geoms, nq) that the QP
    assembly handles as independent inequality rows.
    """

    def __init__(self, system, poles, fd_eps=1e-6, safety_margin=0.01):
        """
        Args:
            system: MuJoCoPandaPose instance (must have obstacle already set).
            poles: (2,) array [kappa1, kappa2] for the ECBF gains.
            fd_eps: Finite-difference step size.
            safety_margin: Buffer added to the CBF boundary so the constraint
                activates before true contact (compensates for discrete-time
                integration overshoot).
        """
        self.system = system
        self.kappa1 = float(poles[0])
        self.kappa2 = float(poles[1])
        self.fd_eps = fd_eps
        self.nq = system.nq
        self.safety_margin = safety_margin

    def h_per_geom(self, q):
        """Per-geom barrier values: distances minus safety margin.

        Returns (num_collision_geoms,) array.
        """
        _, per_geom_distances = self.system.compute_min_geom_distance(q)
        return per_geom_distances - self.safety_margin

    def compute_constraint_matrices(self, x):
        """Compute per-geom constraints: A @ u <= b.

        x = [q(7), v(7)] is the joint-space state (torch tensor).

        Returns:
            A: (num_geoms, nq) constraint matrix.
            b: (num_geoms,) upper bound vector.

        Each row enforces the relative-degree-2 CBF for one collision geom:
            grad_h_i @ qddot >= -kappa1*h_i - kappa2*hdot_i - v^T H_i v
        In standard form:
            -grad_h_i @ qddot <= kappa1*h_i + kappa2*hdot_i + v^T H_i v
        """
        q = x[: self.nq].detach().cpu().numpy()
        v = x[self.nq :].detach().cpu().numpy()

        h0_vec = self.h_per_geom(q)  # (num_geoms,)
        num_geoms = len(h0_vec)

        # Per-geom central finite-difference gradient: 14 mj_forward calls
        # (same as before -- each call evaluates ALL geoms)
        eps = self.fd_eps
        grad_h = np.zeros((num_geoms, self.nq))
        for i in range(self.nq):
            q_plus = q.copy()
            q_plus[i] += eps
            q_minus = q.copy()
            q_minus[i] -= eps
            h_plus = self.h_per_geom(q_plus)
            h_minus = self.h_per_geom(q_minus)
            grad_h[:, i] = (h_plus - h_minus) / (2 * eps)

        hdot_vec = grad_h @ v  # (num_geoms,)

        # Per-geom directional Hessian-vector product v^T H_i v
        vn = np.linalg.norm(v)
        if vn > 1e-10:
            eps_h = max(eps, 1e-5)
            v_dir = v / vn
            h_plus = self.h_per_geom(q + eps_h * v_dir)
            h_minus = self.h_per_geom(q - eps_h * v_dir)
            vHv_vec = vn**2 * (h_plus - 2 * h0_vec + h_minus) / eps_h**2
        else:
            vHv_vec = np.zeros(num_geoms)

        # Per-geom standard form: -grad_h_i @ u <= kappa1*h_i + kappa2*hdot_i + vHv_i
        A = -grad_h  # (num_geoms, nq)
        b = self.kappa1 * h0_vec + self.kappa2 * hdot_vec + vHv_vec  # (num_geoms,)
        return A, b


def make_collision_obstacle_cbf_task(system, poles, dtype=torch.float64):
    """Create a CLFCBFTask for collision-geometry-based obstacle avoidance.

    Uses mj_geomDistance for true minimum signed distance between link
    collision meshes and the obstacle sphere. Operates in joint space
    (SIGMA_SPACE), requiring system.set_obstacle() to have been called.

    Args:
        system: MuJoCoPandaPose instance with obstacle already set.
        poles: (2,) tensor [kappa1, kappa2] for ECBF gains.
        dtype: Torch dtype.
    """
    from safepbds.systems.mujoco_panda_pose import PandaPoseManifoldType

    cbf = MuJoCoCollisionCBF(
        system=system,
        poles=poles.detach().cpu().numpy(),
    )

    return CLFCBFTask(
        f=lambda sigma: sigma.flatten(),
        control_fn=cbf,
        name="ObstacleCollision",
        parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
    )


# ============================================================================
# S^2 pointing ECBF
# ============================================================================


def make_s2_pointing_ecbf_task(
    h_fn,
    parent_manifold,
    name: str,
    kappa: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> CLFCBFTask:
    """
    Create a CLFCBFTask for S^2 pointing safety (geodesic or chord barrier).

    The CBF is defined in the R^3 embedding with double-integrator dynamics.

    Args:
        h_fn: Barrier function h(state) where state = [pointing(3), vel(3)].
        parent_manifold: S2_POINTING_SPACE enum value.
        name: Task name.
        kappa: CBF pole placement (2,) tensor.
        dtype: Torch dtype.
    """
    f_dyn, g_dyn = make_double_integrator_dynamics(3, dtype)

    cbf = ControlBarrierFunction(
        h=h_fn,
        f=f_dyn,
        g=g_dyn,
        relative_degree=2,
        Kappa=kappa,
    )

    return CLFCBFTask(
        f=lambda sigma: sigma.flatten(),
        control_fn=cbf,
        name=name,
        parent_manifold=parent_manifold,
    )


# ============================================================================
# S^2 pointing BCBF
# ============================================================================


def make_s2_pointing_bcbf_task(
    h0_fn,
    parent_manifold,
    name: str,
    epsilon: float,
    delta: float,
    dtype: torch.dtype = torch.float64,
) -> CLFCBFTask:
    """
    Create a CLFCBFTask for S^2 pointing safety using Backstepping CBF.

    The BCBF operates in the R^3 embedding with Euclidean (identity) metric.
    Unlike ECBF, it takes only a position barrier h0(q) and automatically
    constructs the full barrier h(q,v) = h0(q) - eps/2 ||v - kappa(q)||^2.

    Args:
        h0_fn: Position barrier function h0(q) where q is the 3D pointing vector.
        parent_manifold: S2_POINTING_SPACE enum value.
        name: Task name.
        epsilon: Velocity error gain (how strongly to penalize velocity deviations).
        delta: Positive constant in half-Sontag formula for safe velocity field.
        dtype: Torch dtype.
    """
    bcbf = BacksteppingControlBarrierFunction(
        h0=h0_fn,
        metric_fn=None,
        christoffel_fn=None,
        n_dims=3,
        epsilon=epsilon,
        delta=delta,
    )

    return CLFCBFTask(
        f=lambda sigma: sigma.flatten(),
        control_fn=bcbf,
        name=name,
        parent_manifold=parent_manifold,
    )


# ============================================================================
# Common task creation patterns
# ============================================================================


def create_pointing_attractor_task(
    goal: torch.Tensor,
    parent_manifold,
    w_scale: float = 10.0,
    dtype: torch.dtype = torch.float64,
) -> AttractorPBDSTask:
    """
    Create an attractor task for S^2 pointing direction control.

    Maps embedding point to distance-to-goal: f(x) = ||x/||x|| - goal||.
    AttractorPBDSTask applies Phi(x)=x^2 with grad_Phi=2x.

    Args:
        goal: Goal pointing direction (3,), will be normalized.
        parent_manifold: S2 pointing space enum value.
        w_scale: Task weight.
        dtype: Torch dtype.
    """
    gn = goal.to(dtype).flatten()
    gn = gn / torch.norm(gn)

    return AttractorPBDSTask(
        f=lambda sigma: (sigma.flatten() / torch.norm(sigma.flatten()) - gn).view(
            -1, 1
        ),
        name="PointingAttractor",
        parent_manifold=parent_manifold,
        w_scale=w_scale,
    )


def create_damping_task(
    parent_manifold,
    name: str,
    w_scale: float = 3.0,
    damping_factor: float = 2.0,
) -> DampingPBDSTask:
    """Create a damping task (identity map) on a given manifold."""
    return DampingPBDSTask(
        f=lambda sigma: sigma.flatten(),
        name=name,
        parent_manifold=parent_manifold,
        w_scale=w_scale,
        damping_factor=damping_factor,
    )


# ============================================================================
# R^3 position task builders
# ============================================================================


def make_r3_attractor_f(goal_pos: torch.Tensor, dtype: torch.dtype = torch.float64):
    """
    Create the attractor task map for R^3 position tracking.

    Computes the Euclidean distance to the goal:
        f(x) = ||x - x_goal||

    The standard AttractorPBDSTask then applies Phi(x) = x^2 with
    grad_Phi = 2*x, which minimizes the distance to the goal.
    """
    gn = goal_pos.to(dtype).flatten()

    def f(x):
        return torch.norm(x.flatten() - gn).view(1)

    return f


def create_r3_tasks(
    system,
    goal_pos: torch.Tensor,
    position_w: float = 10.0,
    damping_w: float = 1.0,
    damping_factor: float = 8.0,
    joint_limit_poles: torch.Tensor = None,
    obstacle_pos: torch.Tensor = None,
    obstacle_radius: float = None,
    cbf_type: str = "ecbf",
    epsilon: float = 1.0,
    delta: float = 0.1,
    dtype: torch.dtype = torch.float64,
):
    """
    Assemble PBDS tasks for R^3 position tracking on a 7-DOF arm.

    Args:
        system: MuJoCoPandaPose instance.
        goal_pos: Goal EE position (3,) tensor.
        position_w: Position attractor weight.
        damping_w: Joint damping weight.
        damping_factor: Damping coefficient.
        joint_limit_poles: CBF pole placement for ECBF (2,) tensor.
        obstacle_pos: Obstacle center (3,) tensor, or None.
        obstacle_radius: Obstacle radius, or None.

        cbf_type: "ecbf" or "bcbf" for joint limit constraints.
        epsilon: BCBF velocity error gain (used when cbf_type="bcbf").
        delta: BCBF half-Sontag constant (used when cbf_type="bcbf").
        dtype: Torch dtype.

    Returns:
        (pbds_tasks, cbf_tasks, action_tasks) tuple for PBDS constructor.
    """
    from safepbds.systems.mujoco_panda_pose import (
        PandaPoseManifoldType,
    )

    pbds_tasks = []
    cbf_tasks = []

    # Task 1: Position attractor on R^3
    pbds_tasks.append(
        AttractorPBDSTask(
            f=make_r3_attractor_f(goal_pos, dtype=dtype),
            name="PositionAttractor",
            parent_manifold=PandaPoseManifoldType.R3_EE_POSITION_SPACE,
            w_scale=position_w,
        )
    )

    # Position damping on R^3
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.R3_EE_POSITION_SPACE,
            "PositionDamping",
            w_scale=position_w * 0.5,
            damping_factor=damping_factor,
        )
    )

    # Task 2: Joint-space damping
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.R7_JOINT_SPACE,
            "JointDamping",
            w_scale=damping_w,
            damping_factor=damping_factor,
        )
    )

    # Task 3: Joint limit avoidance (7 CBF tasks)
    q_min, q_max = system.get_joint_limits()

    if cbf_type == "bcbf":
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_bcbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    epsilon=epsilon,
                    delta=delta,
                    dtype=dtype,
                )
            )
    else:
        if joint_limit_poles is None:
            joint_limit_poles = torch.tensor([4.0, 4.0], dtype=dtype)
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_ecbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    poles=joint_limit_poles,
                    dtype=dtype,
                )
            )

    # Task 4: Workspace safety via collision geometry (optional)
    if obstacle_pos is not None:
        obs_poles = torch.tensor([8.0, 12.0], dtype=dtype)
        system.set_obstacle(
            pos=obstacle_pos.numpy()
            if isinstance(obstacle_pos, torch.Tensor)
            else obstacle_pos,
            radius=obstacle_radius,
        )
        cbf_tasks.append(
            make_collision_obstacle_cbf_task(
                system=system,
                poles=obs_poles,
                dtype=dtype,
            )
        )

    return pbds_tasks, cbf_tasks, []


def create_pose_tasks(
    system,
    goal_pos: torch.Tensor,
    goal_quat: torch.Tensor,
    position_w: float = 10.0,
    orientation_w: float = 10.0,
    damping_w: float = 1.0,
    damping_factor: float = 8.0,
    joint_limit_poles: torch.Tensor = None,
    obstacle_pos: torch.Tensor = None,
    obstacle_radius: float = None,
    cbf_type: str = "ecbf",
    epsilon: float = 1.0,
    delta: float = 0.1,
    dtype: torch.dtype = torch.float64,
):
    """
    Assemble PBDS tasks for simultaneous R^3 position + S^3 orientation tracking.

    Args:
        system: MuJoCoPandaPose instance.
        goal_pos: Goal EE position (3,) tensor.
        goal_quat: Goal quaternion (wxyz).
        position_w: Position attractor weight.
        orientation_w: Orientation attractor weight.
        damping_w: Joint damping weight.
        damping_factor: Damping coefficient.
        joint_limit_poles: CBF pole placement for ECBF (2,) tensor.
        obstacle_pos: Obstacle center (3,) tensor, or None.
        obstacle_radius: Obstacle radius, or None.

        cbf_type: "ecbf" or "bcbf" for joint limit constraints.
        epsilon: BCBF velocity error gain (used when cbf_type="bcbf").
        delta: BCBF half-Sontag constant (used when cbf_type="bcbf").
        dtype: Torch dtype.

    Returns:
        (pbds_tasks, cbf_tasks, action_tasks) tuple for PBDS constructor.
    """
    from safepbds.systems.mujoco_panda_pose import (
        PandaPoseManifoldType,
    )

    pbds_tasks = []
    cbf_tasks = []

    # Task 1a: Position attractor on R^3
    pbds_tasks.append(
        AttractorPBDSTask(
            f=make_r3_attractor_f(goal_pos, dtype=dtype),
            name="PositionAttractor",
            parent_manifold=PandaPoseManifoldType.R3_EE_POSITION_SPACE,
            w_scale=position_w,
        )
    )

    # Position damping on R^3
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.R3_EE_POSITION_SPACE,
            "PositionDamping",
            w_scale=position_w * 0.5,
            damping_factor=damping_factor,
        )
    )

    # Task 1b: Orientation attractor on S^3
    pbds_tasks.append(
        AttractorPBDSTask(
            f=make_s3_attractor_f(goal_quat, dtype=dtype),
            name="OrientationAttractor",
            parent_manifold=PandaPoseManifoldType.S3_ORIENTATION_SPACE,
            w_scale=orientation_w,
        )
    )

    # Orientation damping on S^3
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.S3_ORIENTATION_SPACE,
            "OrientationDamping",
            w_scale=orientation_w * 0.5,
            damping_factor=damping_factor,
        )
    )

    # Task 2: Joint-space damping
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.R7_JOINT_SPACE,
            "JointDamping",
            w_scale=damping_w,
            damping_factor=damping_factor,
        )
    )

    # Task 3: Joint limit avoidance (7 CBF tasks)
    q_min, q_max = system.get_joint_limits()

    if cbf_type == "bcbf":
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_bcbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    epsilon=epsilon,
                    delta=delta,
                    dtype=dtype,
                )
            )
    else:
        if joint_limit_poles is None:
            joint_limit_poles = torch.tensor([4.0, 4.0], dtype=dtype)
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_ecbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    poles=joint_limit_poles,
                    dtype=dtype,
                )
            )

    # Task 4: Workspace safety via collision geometry (optional)
    if obstacle_pos is not None:
        obs_poles = torch.tensor([8.0, 12.0], dtype=dtype)
        system.set_obstacle(
            pos=obstacle_pos.numpy()
            if isinstance(obstacle_pos, torch.Tensor)
            else obstacle_pos,
            radius=obstacle_radius,
        )
        cbf_tasks.append(
            make_collision_obstacle_cbf_task(
                system=system,
                poles=obs_poles,
                dtype=dtype,
            )
        )

    return pbds_tasks, cbf_tasks, []


# ============================================================================
# S^3 orientation task builders
# ============================================================================


def make_s3_attractor_f(goal_quat: torch.Tensor, dtype: torch.dtype = torch.float64):
    """
    Create the attractor task map for S^3 orientation.

    Computes the chord distance in the R^4 embedding:
        f(q) = ||q_closest - q_goal||

    where q_closest is q or -q (whichever is closer to q_goal), handling the
    quaternion double cover (q and -q represent the same rotation).

    The standard AttractorPBDSTask then applies Phi(x) = x^2 with
    grad_Phi = 2*x, which minimizes the chord distance to the goal.
    """
    gn = goal_quat.to(dtype).flatten()
    gn = gn / torch.norm(gn)

    def f(q):
        q_flat = q.flatten()
        # Handle double cover: use whichever hemisphere is closer to goal
        if torch.dot(q_flat, gn) < 0:
            q_flat = -q_flat
        return torch.norm(q_flat - gn).view(1)

    return f


def create_s3_tasks(
    system,
    goal_quat: torch.Tensor,
    orientation_w: float = 10.0,
    damping_w: float = 1.0,
    damping_factor: float = 8.0,
    joint_limit_poles: torch.Tensor = None,
    obstacle_pos: torch.Tensor = None,
    obstacle_radius: float = None,
    cbf_type: str = "ecbf",
    epsilon: float = 1.0,
    delta: float = 0.1,
    dtype: torch.dtype = torch.float64,
):
    """
    Assemble the PBDS tasks for a 7-DOF arm S^3 orientation experiment.

    Args:
        system: MuJoCoPandaPose instance.
        goal_quat: Goal quaternion (wxyz).
        orientation_w: Orientation attractor weight.
        damping_w: Joint damping weight.
        damping_factor: Damping coefficient.
        joint_limit_poles: CBF pole placement for ECBF (2,) tensor.
        obstacle_pos: Obstacle center (3,) tensor, or None.
        obstacle_radius: Obstacle radius, or None.

        cbf_type: "ecbf" or "bcbf" for joint limit constraints.
        epsilon: BCBF velocity error gain (used when cbf_type="bcbf").
        delta: BCBF half-Sontag constant (used when cbf_type="bcbf").
        dtype: Torch dtype.

    Returns:
        (pbds_tasks, cbf_tasks, action_tasks) tuple for PBDS constructor.
    """
    from safepbds.systems.mujoco_panda_pose import (
        PandaPoseManifoldType,
    )

    pbds_tasks = []
    cbf_tasks = []

    # Task 1: Orientation attractor on S^3 (chord distance in R^4 embedding)
    pbds_tasks.append(
        AttractorPBDSTask(
            f=make_s3_attractor_f(goal_quat, dtype=dtype),
            name="OrientationAttractor",
            parent_manifold=PandaPoseManifoldType.S3_ORIENTATION_SPACE,
            w_scale=orientation_w,
        )
    )

    # Orientation damping on S^3 embedding
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.S3_ORIENTATION_SPACE,
            "OrientationDamping",
            w_scale=orientation_w * 0.5,
            damping_factor=damping_factor,
        )
    )

    # Task 2: Joint-space damping
    pbds_tasks.append(
        create_damping_task(
            PandaPoseManifoldType.R7_JOINT_SPACE,
            "JointDamping",
            w_scale=damping_w,
            damping_factor=damping_factor,
        )
    )

    # Task 3: Joint limit avoidance (7 CBF tasks)
    q_min, q_max = system.get_joint_limits()

    if cbf_type == "bcbf":
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_bcbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    epsilon=epsilon,
                    delta=delta,
                    dtype=dtype,
                )
            )
    else:
        if joint_limit_poles is None:
            joint_limit_poles = torch.tensor([4.0, 4.0], dtype=dtype)
        for k in range(system.nq):
            cbf_tasks.append(
                make_joint_limit_ecbf_task(
                    k=k,
                    q_min=q_min[k],
                    q_max=q_max[k],
                    parent_manifold=PandaPoseManifoldType.SIGMA_SPACE,
                    poles=joint_limit_poles,
                    dtype=dtype,
                )
            )

    # Task 4: Workspace safety via collision geometry (optional)
    if obstacle_pos is not None:
        obs_poles = torch.tensor([8.0, 12.0], dtype=dtype)
        system.set_obstacle(
            pos=obstacle_pos.numpy()
            if isinstance(obstacle_pos, torch.Tensor)
            else obstacle_pos,
            radius=obstacle_radius,
        )
        cbf_tasks.append(
            make_collision_obstacle_cbf_task(
                system=system,
                poles=obs_poles,
                dtype=dtype,
            )
        )

    return pbds_tasks, cbf_tasks, []
