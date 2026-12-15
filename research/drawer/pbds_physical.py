import numpy as np
import torch
import mujoco as mj

from scipy.spatial.transform import Rotation

from safepbds.systems.mujoco_panda_pose import (
    PandaPoseManifoldType as MT
)

from .object_model import DrawerTaskModel
from .task_builder import build_drawer_pbds


def as_numpy(x):

    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().reshape(-1)

    return np.asarray(x, dtype=float).reshape(-1)


def quat_wxyz(R):

    quat = Rotation.from_matrix(R).as_quat()

    return quat[[3, 0, 1, 2]]


def skew(x):

    x1, x2, x3 = x

    return np.array([
        [0, -x3, x2],
        [x3, 0, -x1],
        [-x2, x1, 0]
    ])


class PhysicalPandaAdapter:

    def __init__(self, env):

        self.env = env
        self.nq = 7
        self.nv = 7
        self.dtype = torch.float64

        _, R0 = env.tcp_pose()

        self.quat_ref = quat_wxyz(R0)

    def get_state(self):

        q = self.env.arm_q()

        v = self.env.data.qvel[
            self.env.arm_dadr
        ].copy()

        return (
            torch.tensor(q, dtype=self.dtype),
            torch.tensor(v, dtype=self.dtype)
        )

    def get_joint_limits(self):

        return (
            self.env.q_min.copy(),
            self.env.q_max.copy()
        )

    def fk(self, q):

        p, R = self.env.forward_kinematics(
            as_numpy(q)
        )

        quat = quat_wxyz(R)

        # Use one continuous quaternion branch
        # near the initial grasp orientation.
        if quat @ self.quat_ref < 0:
            quat = -quat

        return p, quat

    def jacobians(self, q):

        _, quat = self.fk(q)

        model = self.env.model
        data = self.env.kin_data

        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))

        mj.mj_jacSite(
            model,
            data,
            Jp,
            Jr,
            self.env.tcp_id
        )

        ids = self.env.arm_dadr

        Jp = Jp[:, ids]
        Jr = Jr[:, ids]

        # Angular velocity -> quaternion derivative
        w = quat[0]
        r = quat[1:]

        E = 0.5 * np.vstack([
            -r.reshape(1, 3),
            w * np.eye(3) - skew(r)
        ])

        Jquat = E @ Jr

        return Jp, Jquat

    def get_internal_manifold_info(self):

        root = MT.SIGMA_SPACE

        return {
            root: {
                "parent_manifold": None,
                "f": lambda q: q.reshape(-1, 1),
                "Jf": lambda q: np.eye(7)
            },

            MT.R7_JOINT_SPACE: {
                "parent_manifold": root,
                "f": lambda q: q.reshape(-1, 1),
                "Jf": lambda q: np.eye(7)
            },

            MT.R3_EE_POSITION_SPACE: {
                "parent_manifold": root,
                "f": lambda q:
                    self.fk(q)[0].reshape(-1, 1),
                "Jf": lambda q:
                    self.jacobians(q)[0]
            },

            MT.S3_ORIENTATION_SPACE: {
                "parent_manifold": root,
                "f": lambda q:
                    self.fk(q)[1].reshape(-1, 1),
                "Jf": lambda q:
                    self.jacobians(q)[1]
            }
        }

def install_directional_jacobian_dot(
    pbds, adapter
):

    def make_dot_J(jacobian_fn):

        def dot_J(q, v):

            q_np = as_numpy(q)
            v_np = as_numpy(v)

            eps = 1e-5 / max(
                1.0, np.linalg.norm(v_np)
            )

            J_plus = jacobian_fn(
                q_np + eps * v_np
            )

            J_minus = jacobian_fn(
                q_np - eps * v_np
            )

            value = (
                J_plus - J_minus
            ) / (2.0 * eps)

            return torch.as_tensor(
                value,
                dtype=q.dtype,
                device=q.device
            )

        return dot_J

    configs = [
        (
            MT.R3_EE_POSITION_SPACE,
            lambda q: adapter.jacobians(q)[0]
        ),

        (
            MT.S3_ORIENTATION_SPACE,
            lambda q: adapter.jacobians(q)[1]
        )
    ]

    for manifold, jacobian_fn in configs:

        node = pbds.tree.get_node(
            manifold.value
        ).data

        node.compute_dot_Jf = make_dot_J(
            jacobian_fn
        )

class PhysicalDrawerController:

    def __init__(
        self,
        env,
        axis,
        travel,
        goal
    ):

        self.env = env

        self.adapter = PhysicalPandaAdapter(env)

        self.goal = float(goal)

        axis = np.asarray(axis, dtype=float)
        self.axis = axis / np.linalg.norm(axis)

        p_grasp, R_grasp = env.tcp_pose()

        p_handle, R_handle = env.handle_pose()

        theta_grasp = env.drawer_position()

        # Initialize the closed-drawer reference.
        p0 = p_grasp - self.axis * theta_grasp

        T0 = np.eye(4)

        T0[:3, :3] = R_grasp
        T0[:3, 3] = p0

        self.drawer = DrawerTaskModel(
            T_WO0=T0,
            axis_O=R_grasp.T @ self.axis,
            travel=travel
        )

        # Actual relative interaction pose at grasp.
        self.relative_p0 = (
            R_handle.T @ (p_grasp - p_handle)
        )

        self.relative_R0 = (
            R_handle.T @ R_grasp
        )

        # Reuse our previous task builder.
        self.pbds, tasks, safety_tasks = (
            build_drawer_pbds(
                self.adapter,
                self.drawer,
                self.goal
            )
        )

        install_directional_jacobian_dot(
            self.pbds, self.adapter
        )

        self.target = torch.tensor(
            self.goal, dtype=torch.float64
        )

        p0_torch = torch.tensor(
            p0, dtype=torch.float64
        )

        d_torch = torch.tensor(
            self.axis, dtype=torch.float64
        )

        # Replace the fixed progress target with
        # a measured-object-state feedback target.
        def progress_map(p):

            theta = d_torch @ (
                p.flatten() - p0_torch
            )

            return (
                10.0 * (theta - self.target)
            ).reshape(1)

        # Smooth vector-valued orientation error
        # on the chosen quaternion branch.
        Q0 = torch.tensor(
            quat_wxyz(R_grasp),
            dtype=torch.float64
        )

        def orientation_map(Q):

            return 3.0 * (
                Q.flatten() - Q0
            )

        names = []

        for task in tasks:

            names.append(task.name)

            if task.name == "DrawerProgress":

                task.update_f(progress_map)
                task.n = None

            elif task.name == "OrientationAttractor":

                task.update_f(orientation_map)
                task.n = None

        if "DrawerProgress" not in names:

            raise RuntimeError(
                "Drawer progress task not found"
            )

        if "OrientationAttractor" not in names:

            raise RuntimeError(
                "Orientation task not found"
            )

        print("Behavior tasks:", names)

        print(
            "Safety tasks:",
            [t.name for t in safety_tasks]
        )

    def measure(self):

        p, R = self.env.tcp_pose()

        ph, Rh = self.env.handle_pose()

        theta_actual = self.env.drawer_position()

        theta_virtual = self.drawer.progress(p)

        relative_p = Rh.T @ (p - ph)

        relative_R = Rh.T @ R

        position_error = np.linalg.norm(
            relative_p - self.relative_p0
        )

        orientation_error = np.linalg.norm(
            Rotation.from_matrix(
                self.relative_R0.T @ relative_R
            ).as_rotvec()
        )

        return {
            "theta_actual": theta_actual,
            "theta_virtual": theta_virtual,
            "slip": theta_virtual - theta_actual,
            "position_error": position_error,
            "orientation_error": orientation_error
        }

    def compute(self):

        state = self.measure()

        # Bound the feedback correction.
        correction = np.clip(
            state["slip"],
            -0.010, 0.010
        )

        self.target.fill_(
            self.goal + correction
        )

        q, v = self.adapter.get_state()

        # Target changes are not represented
        # in the solver's state-based cache key.
        self.pbds.clear_cache()

        limit = np.full(7, 10.0)

        a = self.pbds.compute_ddot_sigma_via_qp(
            q,
            v,
            suppress_qp_failure=False,
            ddot_sigma_max=limit,
            ddot_sigma_min=-limit,
            use_direct_qp=True
        )

        if a is None:
            raise RuntimeError("PBDS QP failed")

        a = as_numpy(a)

        if not np.all(np.isfinite(a)):
            raise RuntimeError("Invalid acceleration")

        return a, state
    
class AccelerationPositionAdapter:

    def __init__(
        self,
        env,
        planner_dt=0.02,
        velocity_limit=0.4,
        position_lead_limit=0.04
    ):

        self.env = env

        self.dt = planner_dt

        self.velocity_limit = velocity_limit

        self.lead_limit = position_lead_limit

        self.q_ref = env.arm_q()

        self.v_ref = env.data.qvel[
            env.arm_dadr
        ].copy()

        self.v_ref = np.clip(
            self.v_ref,
            -self.velocity_limit,
            self.velocity_limit
        )

    def update(self, a):

        q = self.env.arm_q()

        v_new = np.clip(
            self.v_ref + self.dt * a,
            -self.velocity_limit,
            self.velocity_limit
        )

        q_candidate = (
            self.q_ref
            + 0.5 * self.dt
            * (self.v_ref + v_new)
        )

        lower = np.maximum(
            self.env.q_min,
            q - self.lead_limit
        )

        upper = np.minimum(
            self.env.q_max,
            q + self.lead_limit
        )

        if np.any(lower > upper):
            raise RuntimeError(
                "Invalid command interval"
            )

        q_new = np.clip(
            q_candidate,
            lower,
            upper
        )

        # Limit reference integration windup.
        clipped = np.abs(
            q_new - q_candidate
        ) > 1e-10

        v_new[clipped] = 0.0

        self.q_ref = q_new
        self.v_ref = v_new

        return self.q_ref.copy()
    
