"""
MuJoCo-based Franka Panda 7-DOF Arm for End-Effector Pose Control.

Provides all task-space manifold mappings for Panda arm experiments:

Configuration space: R^7 (joint angles)
Task spaces:
  - S^2 (EE pointing direction, z-axis on the unit sphere)
  - S^3 (EE orientation as unit quaternion)
  - R^3 (EE position)
  - R^7 (joint space, for damping)
  - R^1 x 7 (per-joint projections, for joint limit CBFs)
  - R^3 x L (per-body-point positions, for workspace safety CBFs)
"""

import enum
import os
from typing import Optional, Tuple, Dict, List

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch

from .base_system import BaseSystem
from safepbds.utils.math_utils import mat_to_quat, compute_Jw_q_world


class PandaPoseManifoldType(enum.Enum):
    """Manifold types for the Panda pose system."""

    SIGMA_SPACE = "sigma_space"  # R^7 joint angles (root)
    S2_POINTING_SPACE = (
        "s2_pointing_space"  # S^2 EE pointing direction (R^3 unit vector)
    )
    S3_ORIENTATION_SPACE = "s3_orientation"  # S^3 EE orientation (quaternion R^4)
    R3_EE_POSITION_SPACE = "r3_ee_position"  # R^3 EE Cartesian position
    R7_JOINT_SPACE = "r7_joint_space"  # R^7 identity map (for damping)
    # Body-point workspace safety manifolds (R^3 FK to link position)
    BODY_POINT_LINK4 = "body_point_panda-link4"
    BODY_POINT_LINK5 = "body_point_panda-link5"
    BODY_POINT_LINK6 = "body_point_panda-link6"


def joint_limit_manifold_type(k: int) -> str:
    """Return a unique manifold key for the k-th joint limit projection."""
    return f"joint_limit_{k}"


def body_point_manifold_type(body_name: str) -> PandaPoseManifoldType:
    """Return the enum member for a body-point workspace safety manifold."""
    return PandaPoseManifoldType(f"body_point_{body_name}")


class MuJoCoPandaPose(BaseSystem):
    """
    MuJoCo-based 7-DOF Franka Panda arm for end-effector pose control.

    Provides manifold mappings for:
    - EE pointing direction on S^2 (z-axis unit vector)
    - EE orientation on S^3 (unit quaternion)
    - EE position in R^3
    - Per-joint coordinate projections (for joint limit CBFs)
    - Body-point positions in R^3 (for workspace obstacle avoidance)
    - Joint-space identity (for damping)
    """

    def __init__(
        self,
        dt: float = 0.002,
        render_mode: Optional[str] = None,
        safety_body_names: Optional[List[str]] = None,
        dtype: torch.dtype = torch.float64,
    ):
        """
        Args:
            dt: Simulation timestep.
            render_mode: "human" for viewer, None for headless.
            safety_body_names: List of body names whose Cartesian positions
                should be exposed as workspace safety manifolds.
            dtype: Torch dtype for computations.
        """
        self.dt = dt
        self.render_mode = render_mode
        self.dtype = dtype

        # Load MuJoCo model
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "models",
            "robot",
            "panda_pointing.xml",
        )
        self.model = mj.MjModel.from_xml_path(model_path)
        self.data = mj.MjData(self.model)

        # Configure timestep
        self.model.opt.timestep = dt

        # Get body and site IDs - use flange (panda-link7) directly
        self.ee_body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "panda-link7")
        self.ee_site_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "flange_site")

        # Joint info
        self.nq = 7
        self.nv = 7
        self.nu = 7

        # Joint limits from MuJoCo model
        self.joint_limits_lower = self.model.jnt_range[: self.nq, 0].copy()
        self.joint_limits_upper = self.model.jnt_range[: self.nq, 1].copy()

        # FK cache: avoids redundant mj_forward calls when f and Jf are
        # called with the same sigma (which PBDS always does)
        self._last_fk_sigma = None
        self._qpos_backup = None
        self._qvel_backup = None

        # Workspace safety body IDs
        self.safety_body_names = safety_body_names or []
        self.safety_body_ids = {}
        for name in self.safety_body_names:
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
            assert bid >= 0, f"Body '{name}' not found in MuJoCo model"
            self.safety_body_ids[name] = bid

        # Collision distance queries via mj_geomDistance
        self.obstacle_geom_id = mj.mj_name2id(
            self.model, mj.mjtObj.mjOBJ_GEOM, "obstacle_sphere"
        )
        self.obstacle_body_id = mj.mj_name2id(
            self.model, mj.mjtObj.mjOBJ_BODY, "obstacle"
        )
        self.distance_query_data = mj.MjData(self.model)
        # Build collision geom list: all group-3 (collision class) geoms
        # belonging to links 3-7 and endeffector (skip base links 0-2)
        skip_bodies = {"world", "obstacle", "panda-link0", "panda-link1", "panda-link2"}
        self.collision_geom_ids = []
        for gid in range(self.model.ngeom):
            body_id = self.model.geom_bodyid[gid]
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, body_id)
            if body_name in skip_bodies:
                continue
            if self.model.geom_group[gid] == 3:  # collision class
                self.collision_geom_ids.append(gid)

        # Viewer
        self.viewer = None
        if render_mode == "human":
            self._init_viewer()

    def _init_viewer(self):
        self.viewer = mj.viewer.launch_passive(self.model, self.data)
        self.viewer.cam.distance = 2.0
        self.viewer.cam.elevation = -30
        self.viewer.cam.azimuth = 135
        self.viewer.cam.lookat[:] = [0, 0, 0.5]

    # ==================== State Management ====================

    def reset(
        self,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
        keyframe: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mj.mj_resetData(self.model, self.data)

        if keyframe is not None:
            key_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_KEY, keyframe)
            if key_id >= 0:
                mj.mj_resetDataKeyframe(self.model, self.data, key_id)

        if qpos is not None:
            self.data.qpos[: self.nq] = qpos
        if qvel is not None:
            self.data.qvel[: self.nv] = qvel

        mj.mj_forward(self.model, self.data)
        self._last_fk_sigma = None  # Invalidate FK cache
        return self.get_sigma(), self.get_sigma_dot()

    def step(
        self, ctrl: np.ndarray, use_inverse_dynamics: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Restore simulation state if FK evaluations left it modified
        self._finish_fk()

        ctrl = np.asarray(ctrl).flatten()
        assert ctrl.shape[0] == self.nu

        if use_inverse_dynamics:
            self.data.qacc[: self.nv] = ctrl
            mj.mj_inverse(self.model, self.data)
            self.data.ctrl[: self.nu] = self.data.qfrc_inverse[: self.nv].copy()
        else:
            self.data.ctrl[: self.nu] = ctrl

        mj.mj_step(self.model, self.data)
        self._last_fk_sigma = None  # Invalidate FK cache

        if self.viewer is not None:
            self.viewer.sync()

        return self.get_sigma(), self.get_sigma_dot()

    def get_sigma(self) -> torch.Tensor:
        return torch.from_numpy(self.data.qpos[: self.nq].copy()).to(self.dtype)

    def get_sigma_dot(self) -> torch.Tensor:
        return torch.from_numpy(self.data.qvel[: self.nv].copy()).to(self.dtype)

    def get_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_sigma(), self.get_sigma_dot()

    # ==================== Forward Kinematics ====================

    def get_pointing_direction(self) -> torch.Tensor:
        """Get the end-effector pointing direction (z-axis on S^2).

        Returns:
            3D unit vector representing pointing direction.
        """
        R_ee = self.data.xmat[self.ee_body_id].reshape(3, 3)
        z_axis = R_ee[:, 2].copy()
        z_axis = z_axis / np.linalg.norm(z_axis)
        return torch.from_numpy(z_axis).to(self.dtype)

    def get_pointing_jacobian(self) -> np.ndarray:
        """Compute the Jacobian of pointing direction w.r.t. joint angles.

        Uses d(z)/dt = omega x z = -[z]_x @ omega, so J = -[z]_x @ jacr.

        Returns:
            (3, 7) Jacobian matrix: d(pointing)/d(qpos).
        """
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mj.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)

        z_axis = self.get_pointing_direction().numpy()
        z_skew = np.array(
            [
                [0, -z_axis[2], z_axis[1]],
                [z_axis[2], 0, -z_axis[0]],
                [-z_axis[1], z_axis[0], 0],
            ]
        )
        return (-z_skew @ jacr)[:, : self.nq]

    def get_ee_orientation_quat(self) -> torch.Tensor:
        """Get EE orientation as unit quaternion (w, x, y, z)."""
        R_ee = self.data.xmat[self.ee_body_id].reshape(3, 3)
        q = mat_to_quat(R_ee, order="wxyz")
        q = q / np.linalg.norm(q)
        return torch.from_numpy(q).to(self.dtype)

    def get_ee_orientation_jacobian(self) -> np.ndarray:
        """
        Compute Jacobian of quaternion orientation w.r.t. joint angles.

        J_quat = compute_Jw_q_world(q) @ jacr, where:
          compute_Jw_q_world (4x3): maps world-frame angular velocity to qdot
          jacr (3x7): MuJoCo world-frame rotational Jacobian

        Returns:
            (4, 7) Jacobian matrix: d(quat)/d(qpos).
        """
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mj.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)

        q = self.get_ee_orientation_quat().numpy()
        J_w2q = compute_Jw_q_world(q)  # (4, 3)
        return J_w2q @ jacr[:, : self.nq]  # (4, 7)

    def get_ee_position(self) -> torch.Tensor:
        """Get EE Cartesian position (3,), from the ee_site for consistency
        with get_ee_position_jacobian (which uses mj_jacSite)."""
        pos = self.data.site_xpos[self.ee_site_id].copy()
        return torch.from_numpy(pos).to(self.dtype)

    def get_ee_position_jacobian(self) -> np.ndarray:
        """Position Jacobian (3, 7)."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mj.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        return jacp[:, : self.nq]

    def get_joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (q_min, q_max) arrays of shape (7,)."""
        return self.joint_limits_lower.copy(), self.joint_limits_upper.copy()

    def get_body_point_position(self, body_id: int) -> torch.Tensor:
        """Get world-frame position of a body (3,)."""
        pos = self.data.xpos[body_id].copy()
        return torch.from_numpy(pos).to(self.dtype)

    def get_body_point_jacobian(self, body_id: int) -> np.ndarray:
        """Position Jacobian of a body point (3, 7)."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mj.mj_jacBodyCom(self.model, self.data, jacp, jacr, body_id)
        return jacp[:, : self.nq]

    # ==================== Collision Distance Queries ====================

    def set_obstacle(self, pos: np.ndarray, radius: float):
        """Set obstacle sphere position and radius for distance queries."""
        self.model.body_pos[self.obstacle_body_id] = np.asarray(pos).flatten()
        self.model.geom_size[self.obstacle_geom_id, 0] = radius

    def compute_min_geom_distance(self, q: np.ndarray) -> Tuple[float, np.ndarray]:
        """Compute minimum signed distance from any link collision geom to obstacle.

        Uses a separate MjData (distance_query_data) to avoid disturbing
        simulation state.

        Args:
            q: Joint angles (7,).

        Returns:
            (min_distance, per_geom_distances): min_distance is a scalar,
                per_geom_distances is array of shape (num_collision_geoms,).
        """
        self.distance_query_data.qpos[: self.nq] = np.asarray(q).flatten()
        self.distance_query_data.qvel[:] = 0
        mj.mj_forward(self.model, self.distance_query_data)

        fromto = np.zeros(6)
        distances = np.empty(len(self.collision_geom_ids))
        for i, gid in enumerate(self.collision_geom_ids):
            distances[i] = mj.mj_geomDistance(
                self.model,
                self.distance_query_data,
                gid,
                self.obstacle_geom_id,
                10.0,
                fromto,
            )
        return float(distances.min()), distances

    # ==================== Manifold Info for PBDS ====================

    def _ensure_fk_at(self, sigma: np.ndarray):
        """
        Temporarily set MuJoCo qpos to sigma and run mj_forward for FK,
        saving and restoring the full simulation state around it.

        Caches the last sigma to skip redundant mj_forward calls when PBDS
        evaluates f(sigma) then Jf(sigma) with the same sigma.
        """
        sigma_flat = sigma.flatten()[: self.nq]
        if self._last_fk_sigma is not None and np.array_equal(
            sigma_flat, self._last_fk_sigma
        ):
            return  # Already at this configuration

        # Save current simulation state (positions + velocities)
        if self._qpos_backup is None:
            self._qpos_backup = self.data.qpos.copy()
            self._qvel_backup = self.data.qvel.copy()

        self.data.qpos[: self.nq] = sigma_flat
        self.data.qvel[:] = 0
        mj.mj_forward(self.model, self.data)
        self._last_fk_sigma = sigma_flat.copy()

    def _finish_fk(self):
        """Restore simulation state after FK evaluations are done."""
        if self._qpos_backup is not None:
            self.data.qpos[:] = self._qpos_backup
            self.data.qvel[:] = self._qvel_backup
            mj.mj_forward(self.model, self.data)
            self._qpos_backup = None
            self._qvel_backup = None
            self._last_fk_sigma = None

    def save_state(self):
        """Save current MuJoCo state for later restoration."""
        self._saved_qpos = self.data.qpos.copy()
        self._saved_qvel = self.data.qvel.copy()

    def _make_fk_map(self, fk_fn, jac_fn):
        """
        Create f and Jf closures that use cached FK state.

        The PBDS framework always calls f(sigma) then Jf(sigma) with the
        same sigma. _ensure_fk_at caches the last sigma so the second call
        skips mj_forward entirely. The simulation state (qpos, qvel) is
        saved before the first FK call and restored after all evaluations.

        Args:
            fk_fn: Callable() -> np.ndarray of shape (n,).
            jac_fn: Callable() -> np.ndarray of shape (n, 7).

        Returns:
            (f, Jf) tuple for use in internal_manifold_info.
        """

        def f(sigma: np.ndarray) -> np.ndarray:
            self._ensure_fk_at(sigma)
            return fk_fn().reshape(-1, 1)

        def Jf(sigma: np.ndarray) -> np.ndarray:
            self._ensure_fk_at(sigma)
            return jac_fn()

        return f, Jf

    def get_internal_manifold_info(self) -> Dict:
        """
        Build the manifold tree for PBDS integration.

        Tree structure:
          SIGMA_SPACE (R^7, root)
            +-- S2_POINTING_SPACE (R^3 pointing direction via FK)
            +-- S3_ORIENTATION_SPACE (R^4 quaternion via FK)
            +-- R3_EE_POSITION_SPACE (R^3 via FK)
            +-- R7_JOINT_SPACE (R^7 identity, for damping)
            +-- joint_limit_0 ... joint_limit_6 (R^1 projections)
            +-- body_point_<name> (R^3 via FK, for workspace safety)
        """
        info = {}

        # Root: SIGMA_SPACE (R^7 joint angles, identity)
        def _sigma_f(x):
            if isinstance(x, np.ndarray):
                return x.reshape(-1, 1)
            return x.view(-1, 1)

        info[PandaPoseManifoldType.SIGMA_SPACE] = {
            "parent_manifold": None,
            "f": _sigma_f,
            "Jf": lambda x: np.eye(self.nq),
        }

        # S^2 EE pointing direction (z-axis on unit sphere)
        def _get_pointing():
            R_ee = self.data.xmat[self.ee_body_id].reshape(3, 3)
            z = R_ee[:, 2].copy()
            return z / np.linalg.norm(z)

        def _get_pointing_jac():
            return self.get_pointing_jacobian()

        f_point, Jf_point = self._make_fk_map(_get_pointing, _get_pointing_jac)
        info[PandaPoseManifoldType.S2_POINTING_SPACE] = {
            "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
            "f": f_point,
            "Jf": Jf_point,
        }

        # S^3 EE orientation (quaternion)
        def _get_quat():
            R_ee = self.data.xmat[self.ee_body_id].reshape(3, 3)
            q = mat_to_quat(R_ee, order="wxyz")
            return q / np.linalg.norm(q)

        def _get_quat_jac():
            return self.get_ee_orientation_jacobian()

        f_quat, Jf_quat = self._make_fk_map(_get_quat, _get_quat_jac)
        info[PandaPoseManifoldType.S3_ORIENTATION_SPACE] = {
            "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
            "f": f_quat,
            "Jf": Jf_quat,
        }

        # R^3 EE position (from site, consistent with mj_jacSite)
        def _get_pos():
            return self.data.site_xpos[self.ee_site_id].copy()

        def _get_pos_jac():
            return self.get_ee_position_jacobian()

        f_pos, Jf_pos = self._make_fk_map(_get_pos, _get_pos_jac)
        info[PandaPoseManifoldType.R3_EE_POSITION_SPACE] = {
            "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
            "f": f_pos,
            "Jf": Jf_pos,
        }

        # R^7 joint space (identity, for damping task)
        info[PandaPoseManifoldType.R7_JOINT_SPACE] = {
            "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
            "f": lambda x: (
                x.reshape(-1, 1) if isinstance(x, np.ndarray) else x.view(-1, 1)
            ),
            "Jf": lambda x: np.eye(self.nq),
        }

        # Per-joint coordinate projections (for joint limit CBFs)
        for k in range(self.nq):
            key = joint_limit_manifold_type(k)
            # Capture k by value via default argument
            info[key] = {
                "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
                "f": lambda x, _k=k: (
                    np.array([[x.flatten()[_k]]])
                    if isinstance(x, np.ndarray)
                    else x.flatten()[_k].view(1, 1)
                ),
                "Jf": lambda x, _k=k: np.eye(1, self.nq, _k),  # 1x7 with 1 at column k
            }

        # Body-point manifolds (for workspace safety)
        for name, bid in self.safety_body_ids.items():
            key = body_point_manifold_type(name)

            def _get_body_pos(_bid=bid):
                return self.data.xpos[_bid].copy()

            def _get_body_jac(_bid=bid):
                return self.get_body_point_jacobian(_bid)

            f_body, Jf_body = self._make_fk_map(_get_body_pos, _get_body_jac)
            info[key] = {
                "parent_manifold": PandaPoseManifoldType.SIGMA_SPACE,
                "f": f_body,
                "Jf": Jf_body,
            }

        return info

    # ==================== Utilities ====================

    def forward(self):
        mj.mj_forward(self.model, self.data)

    def render(self):
        if self.viewer is not None:
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    @staticmethod
    def geodesic_distance(p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        """Geodesic distance between two points on S^2: arccos(p1 . p2)."""
        dot = torch.clamp(torch.dot(p1.flatten(), p2.flatten()), -1.0, 1.0)
        return torch.acos(dot)

    @staticmethod
    def chord_distance(p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        """Chord (Euclidean) distance between two points on S^2: ||p1 - p2||."""
        return torch.norm(p1.flatten() - p2.flatten())


# ==================== S^2 Barrier Helper Functions ====================


def create_geodesic_barrier(
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    dtype: torch.dtype = torch.float64,
):
    """
    Create a geodesic distance barrier function on S^2.

    h(p) = arccos(p . x_unsafe) - r_unsafe
    Safe set: {p in S^2 : h(p) >= 0}
    """
    x_unsafe = x_unsafe.to(dtype)
    x_unsafe = x_unsafe / torch.norm(x_unsafe)

    def h(state: torch.Tensor) -> torch.Tensor:
        p = state[:3].flatten()
        p = p / torch.norm(p)
        dot_product = torch.clamp(torch.dot(p, x_unsafe), -1.0, 1.0)
        return torch.acos(dot_product) - r_unsafe

    return h


def create_chord_barrier(
    x_unsafe: torch.Tensor,
    r_unsafe: float,
    dtype: torch.dtype = torch.float64,
):
    """
    Create a chord (Euclidean) distance barrier function on S^2.

    h(p) = ||p - x_unsafe|| - 2*sin(r_unsafe/2)
    """
    x_unsafe = x_unsafe.to(dtype)
    x_unsafe = x_unsafe / torch.norm(x_unsafe)
    chord_radius = 2 * torch.sin(torch.tensor(r_unsafe / 2, dtype=dtype))

    def h(state: torch.Tensor) -> torch.Tensor:
        p = state[:3].flatten()
        p = p / torch.norm(p)
        return torch.norm(p - x_unsafe) - chord_radius

    return h


# ============================================================================
# Simulation runner (module-level, alongside the system class)
# ============================================================================


def run_s3_simulation(
    system,
    pbds,
    n_steps: int,
    goal_quat: torch.Tensor,
    ddot_sigma_max: float = 50.0,
    dtype: torch.dtype = torch.float64,
):
    """
    Run the PBDS control loop for S^3 orientation tracking.

    Args:
        system: MuJoCoPandaPose instance (already reset).
        pbds: PBDS instance (already constructed with tasks).
        n_steps: Number of simulation steps.
        goal_quat: Goal quaternion (wxyz).
        ddot_sigma_max: Per-joint acceleration limit.
        dtype: Torch dtype.

    Returns:
        Dictionary of logged data arrays (joint_pos, joint_vel, ee_quat,
        ee_pos, quat_dist, joint_limit_h, ddot_sigma).
    """
    from safepbds.utils.s3_utils import s3_geodesic_distance_torch

    goal_q = goal_quat.to(dtype).flatten()
    goal_q = goal_q / torch.norm(goal_q)

    data = {
        "joint_pos": [],
        "joint_vel": [],
        "ee_quat": [],
        "ee_pos": [],
        "quat_dist": [],
        "joint_limit_h": [],
        "ddot_sigma": [],
    }

    acc_limit = ddot_sigma_max * np.ones(system.nq)

    for step in range(n_steps):
        sigma = system.get_sigma()
        dot_sigma = system.get_sigma_dot()

        ddot_sigma = pbds.compute_ddot_sigma_via_qp(
            sigma,
            dot_sigma,
            suppress_qp_failure=True,
            ddot_sigma_max=acc_limit,
            ddot_sigma_min=-acc_limit,
            use_direct_qp=True,
        )

        if ddot_sigma is None:
            print(f"  Step {step}: QP failed, using zero acceleration")
            ddot_sigma = torch.zeros(system.nq, dtype=dtype)

        system.step(ddot_sigma.detach().numpy(), use_inverse_dynamics=True)
        pbds.clear_cache()

        # Log
        q_ee = system.get_ee_orientation_quat()
        data["joint_pos"].append(sigma.detach().numpy().copy())
        data["joint_vel"].append(dot_sigma.detach().numpy().copy())
        data["ee_quat"].append(q_ee.detach().numpy().copy())
        data["ee_pos"].append(system.get_ee_position().detach().numpy().copy())
        data["quat_dist"].append(s3_geodesic_distance_torch(q_ee, goal_q).item())
        data["ddot_sigma"].append(ddot_sigma.detach().numpy().copy())

        # Joint limit barrier values
        q_min, q_max = system.get_joint_limits()
        margin = 0.05
        h_vals = [
            (sigma[k].item() - (q_min[k] + margin))
            * ((q_max[k] - margin) - sigma[k].item())
            for k in range(system.nq)
        ]
        data["joint_limit_h"].append(h_vals)

        if step % 500 == 0:
            d = data["quat_dist"][-1]
            print(f"  Step {step}/{n_steps}: quat dist = {d:.4f}")

    # Convert to arrays
    for key in data:
        data[key] = np.array(data[key])

    return data
