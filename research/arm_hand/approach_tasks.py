import enum

import numpy as np
import torch

from safepbds.pbds.pbds_task import (
    PBDS,
    AttractorPBDSTask
)

from safepbds.utils.panda_utils import (
    make_joint_limit_ecbf_task
)

from .robot_env import POINT_NAMES


class ManifoldType(enum.Enum):

    SIGMA_SPACE = "sigma_space"


ROOT = ManifoldType.SIGMA_SPACE


def to_numpy(x):

    return (
        x.detach().cpu().numpy().reshape(-1)
    )


class GeometricPDTask(AttractorPBDSTask):

    def __init__(
        self,
        name,
        map_fn,
        jac_fn,
        target,
        weight=1.0,
        kp=8.0,
        kd=5.0,
        linear=False
    ):

        self.map_fn = map_fn
        self.jac_fn = jac_fn

        self.target = np.asarray(
            target, dtype=float
        ).reshape(-1)

        self.kp = kp
        self.kd = kd
        self.linear = linear

        def mapping(q):

            e = (
                self.map_fn(to_numpy(q))
                - self.target
            )

            return torch.as_tensor(
                e,
                dtype=q.dtype,
                device=q.device
            ).reshape(-1, 1)

        super().__init__(
            f=mapping,
            name=name,
            parent_manifold=ROOT,
            w_scale=weight
        )

        self.n = len(self.target)

    def compute_Jf(self, q):

        J = self.jac_fn(to_numpy(q))

        return torch.as_tensor(
            J,
            dtype=q.dtype,
            device=q.device
        )

    def compute_dot_Jf(self, q, v):

        q_np = to_numpy(q)
        v_np = to_numpy(v)

        if self.linear:

            value = np.zeros(
                (self.n, len(q_np))
            )

        else:

            eps = 1e-5 / max(
                1.0, np.linalg.norm(v_np)
            )

            Jp = self.jac_fn(
                q_np + eps*v_np
            )

            Jm = self.jac_fn(
                q_np - eps*v_np
            )

            value = (Jp - Jm) / (2*eps)

        return torch.as_tensor(
            value,
            dtype=q.dtype,
            device=q.device
        )

    def compute_grad_Phi(self, x):

        return self.kp * x.reshape(-1, 1)

    def compute_F_D(self, x, dot_x):

        return -self.kd * dot_x.reshape(-1, 1)

    def compute_Xi(self, q, v):

        # Identity behavior metric:
        # all task-space Christoffel symbols vanish.
        return torch.zeros(
            (self.n, q.shape[0]),
            dtype=q.dtype,
            device=q.device
        )
    
def make_candidate_state(env):

    q0 = env.q_home.copy()

    q_goal = q0.copy()

    # Modest arm displacement.
    q_goal[0] += 0.20
    q_goal[1] += 0.08
    q_goal[3] += 0.10

    # Simultaneous finger pre-shaping.
    for finger_id in range(4):

        offset = 7 + 4*finger_id

        q_goal[offset + 1] += 0.15
        q_goal[offset + 2] += 0.12

    q_goal = np.clip(
        q_goal,
        env.q_min + 0.08,
        env.q_max - 0.08
    )

    points = env.point_positions(q_goal)

    # A virtual object reference frame.
    p_O, R_O = env.link_pose(
        q_goal, "palm"
    )

    # Store candidate interaction points
    # in the object reference frame.
    points_O = (points - p_O) @ R_O

    return {
        "q_seed": q_goal,
        "p_O": p_O,
        "R_O": R_O,
        "points_O": points_O
    }


def get_world_targets(candidate):

    return (
        candidate["points_O"]
        @ candidate["R_O"].T
        + candidate["p_O"]
    )

def build_approach_pbds(env, candidate):

    targets = get_world_targets(candidate)

    tasks = []

    # Palm and four fingertip tasks.
    for i, name in enumerate(POINT_NAMES):

        def point_map(q, _i=i):

            return env.point_positions(q)[_i]

        def point_jac(q, _i=i):

            return env.point_jacobians(q)[_i]

        tasks.append(
            GeometricPDTask(
                name=f"Approach_{name}",
                map_fn=point_map,
                jac_fn=point_jac,
                target=targets[i],
                weight=2.0 if i == 0 else 1.0,
                kp=8.0,
                kd=5.0
            )
        )

    # Weak posture attraction and joint damping.
    # This is a positive-definite regularizing task.
    tasks.append(
        GeometricPDTask(
            name="WeakPosture",
            map_fn=lambda q: q,
            jac_fn=lambda q: np.eye(env.nq),
            target=candidate["q_seed"],
            weight=0.005,
            kp=4.0,
            kd=4.0,
            linear=True
        )
    )

    safety_tasks = []

    # Official joint-limit ECBFs.
    gains = torch.tensor(
        [4.0, 4.0],
        dtype=torch.float64
    )

    for i in range(env.nq):

        task = make_joint_limit_ecbf_task(
            k=i,
            q_min=float(env.q_min[i]),
            q_max=float(env.q_max[i]),
            parent_manifold=ROOT,
            poles=gains,
            margin=0.05
        )

        # The scalar joint-selection map is linear.
        row = torch.zeros(
            (1, env.nq),
            dtype=torch.float64
        )

        row[0, i] = 1.0

        task.compute_Jf = (
            lambda q, _row=row: _row.to(q)
        )

        task.compute_dot_Jf = (
            lambda q, v, _row=row:
                torch.zeros_like(_row).to(q)
        )

        safety_tasks.append(task)

    internal_info = {
        ROOT: {
            "parent_manifold": None,
            "f": lambda q: q.reshape(-1, 1),
            "Jf": lambda q: np.eye(env.nq)
        }
    }

    pbds = PBDS(
        tasks_list=tasks,
        internal_manifold_info=internal_info,
        clf_cbf_tasks_list=safety_tasks
    )

    return pbds


