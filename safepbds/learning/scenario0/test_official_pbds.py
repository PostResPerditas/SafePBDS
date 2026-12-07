import numpy as np
import torch

from safepbds.pbds.pbds_task import (
    PBDS,
    AttractorPBDSTask,
    DampingPBDSTask
)

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    S2ManifoldType,
    ChartType,
    DynamicsType
)

from multi_pbds import (
    build_autonomous_tasks,
    solve_multi_task_pbds
)


torch.set_default_dtype(torch.float64)

GOAL = np.array([0.0, 1.0, 0.0])


def create_official_pbds(chart):

    goal = torch.tensor(
        GOAL, dtype=torch.float64
    )

    chart_type = {
        "north": ChartType.STEREO_NORTH,
        "south": ChartType.STEREO_SOUTH
    }[chart]

    system = S2DoubleIntegrator(
        dt=0.01,
        chart_type=chart_type,
        goal_emb=goal,
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN
    )

    system.reset(
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.5, 0.3])
    )

    att = AttractorPBDSTask(
        f=lambda x: torch.linalg.norm(
            x.flatten() - goal
        ).reshape(1),
        name="Attr",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=1.0
    )

    dmp = DampingPBDSTask(
        f=lambda x: x.flatten(),
        name="Damp",
        parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        w_scale=1.0,
        damping_factor=4.0
    )

    pbds = PBDS(
        [att, dmp],
        internal_manifold_info=(
            system.get_internal_manifold_info()
        ),
        clf_cbf_tasks_list=[]
    )

    return pbds

def compare_official():

    for chart in ["north", "south"]:

        pbds = create_official_pbds(chart)

        y = np.array([1.0, 0.0])

        if chart == "north":
            v = np.array([0.3, 0.5])
        else:
            v = np.array([-0.3, 0.5])

        # Our implementation
        tasks = build_autonomous_tasks(
            y, v, chart, GOAL
        )

        a_ours = solve_multi_task_pbds(
            tasks
        )

        # Official implementation
        pbds.clear_cache()

        a_official = (
            pbds.compute_ddot_sigma_via_qp(
                torch.tensor(y),
                torch.tensor(v),
                use_direct_qp=True,
                suppress_qp_failure=False
            )
        )

        a_official = (
            a_official.detach()
            .cpu().numpy().reshape(-1)
        )

        error = np.linalg.norm(
            a_ours - a_official
        )

        print(f"\n===== {chart} =====")
        print("Our PBDS:", a_ours)
        print("Official PBDS:", a_official)
        print("Difference:", error)


if __name__ == "__main__":

    compare_official()
    