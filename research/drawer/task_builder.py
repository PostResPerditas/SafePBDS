import numpy as np
import torch

from scipy.spatial.transform import Rotation

from safepbds.systems.mujoco_panda_pose import (
    PandaPoseManifoldType
)

from safepbds.pbds.pbds_task import (
    PBDS,
    AttractorPBDSTask
)

from safepbds.utils.panda_utils import (
    create_pose_tasks
)


def build_drawer_pbds(
    system,
    drawer,
    theta_goal,
    obstacle_pos=None,
    obstacle_radius=None
):

    dtype = system.dtype

    # 1. Object-side task geometry.
    T0 = drawer.handle_pose(0.0)
    Tg = drawer.handle_pose(theta_goal)

    p0 = torch.tensor(
        T0[:3, 3], dtype=dtype
    )

    pg = torch.tensor(
        Tg[:3, 3], dtype=dtype
    )

    d_np = drawer.world_axis()

    d = torch.tensor(d_np, dtype=dtype)

    # 2. Independent transverse directions.
    _, _, Vt = np.linalg.svd(
        d_np.reshape(1, 3),
        full_matrices=True
    )

    U_perp = torch.tensor(
        Vt[1:, :].T,
        dtype=dtype
    )

    # 3. Desired orientation.
    quat = Rotation.from_matrix(
        T0[:3, :3]
    ).as_quat()

    goal_quat = torch.tensor(
        quat[[3, 0, 1, 2]],
        dtype=dtype
    )

    # 4. Reuse official pose and safety tasks.
    tasks, safety_tasks, _ = create_pose_tasks(
        system=system,
        goal_pos=pg,
        goal_quat=goal_quat,
        obstacle_pos=obstacle_pos,
        obstacle_radius=obstacle_radius,
        cbf_type="ecbf",
        dtype=dtype
    )

    # 5. Remove original position attractor.
    tasks = [
        task for task in tasks
        if task.name != "PositionAttractor"
    ]

    # Match the official position error scaling.
    scale = 10.0

    for task in tasks:

        if task.name == "PositionDamping":

            task.w_scale *= scale**2

    # 6. Define object-centric task mappings.
    def progress_map(p):

        displacement = p.flatten() - p0

        error = d @ displacement - theta_goal

        return scale * error.reshape(1)

    def transverse_map(p):

        displacement = p.flatten() - p0

        return scale * (U_perp.T @ displacement)

    parent = (
        PandaPoseManifoldType.R3_EE_POSITION_SPACE
    )

    tasks.append(
        AttractorPBDSTask(
            f=progress_map,
            name="DrawerProgress",
            parent_manifold=parent,
            w_scale=10.0
        )
    )

    tasks.append(
        AttractorPBDSTask(
            f=transverse_map,
            name="DrawerTransverse",
            parent_manifold=parent,
            w_scale=40.0
        )
    )

    # 7. Construct official PBDS solver.
    pbds = PBDS(
        tasks_list=tasks,
        internal_manifold_info=(
            system.get_internal_manifold_info()
        ),
        clf_cbf_tasks_list=safety_tasks
    )

    return pbds, tasks, safety_tasks
