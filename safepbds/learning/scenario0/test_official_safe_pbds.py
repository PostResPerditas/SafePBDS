import numpy as np
import torch

from safepbds.scripts import (
    generate_s2_figures as official
)

from safepbds.pbds.pbds_task import PBDS

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    ChartType,
    DynamicsType,
    s2_metric_tensor_torch,
    s2_christoffel_torch
)

from main_scenario2b import (
    X_START, DX_START,
    GOAL, CENTER, RADIUS
)

from safe_pbds import (
    compute_safe_pbds_acceleration
)

from sphere import sphere_to_chart


torch.set_default_dtype(torch.float64)

def make_official_safe_pbds(chart, mode):

    chart_type = {
        "north": ChartType.STEREO_NORTH,
        "south": ChartType.STEREO_SOUTH
    }[chart]

    system = S2DoubleIntegrator(
        dt=0.01,
        chart_type=chart_type,
        goal_emb=torch.tensor(GOAL),
        integrator="rk4",
        dynamics_type=DynamicsType.EUCLIDEAN
    )

    system.reset(
        torch.tensor(X_START),
        torch.tensor(DX_START)
    )

    tasks = official._create_pbds_tasks(
        torch.tensor(GOAL)
    )

    if mode == "ecbf":

        safety_task = official._make_ecbf_task(
            system,
            torch.tensor(CENTER),
            RADIUS,
            torch.tensor([1.0, 2.0])
        )

    elif mode == "bcbf_round":

        safety_task = official._make_bcbf_task(
            system,
            torch.tensor(CENTER),
            RADIUS,
            1.0,
            0.1,
            s2_metric_tensor_torch,
            s2_christoffel_torch
        )

    elif mode == "bcbf_flat":

        safety_task = official._make_bcbf_task(
            system,
            torch.tensor(CENTER),
            RADIUS,
            1.0,
            0.1,
            None,
            None
        )

    else:

        raise ValueError("Unknown safety mode")

    pbds = PBDS(
        tasks,
        internal_manifold_info=(
            system.get_internal_manifold_info()
        ),
        clf_cbf_tasks_list=[safety_task]
    )

    return pbds, safety_task

def test_official_safe_pbds():

    for chart in ["north", "south"]:

        for mode in [
            "ecbf",
            "bcbf_round",
            "bcbf_flat"
        ]:

            pbds, safety_task = (
                make_official_safe_pbds(
                    chart, mode
                )
            )

            y = sphere_to_chart(
                X_START, chart
            )

            v = np.zeros(2)

            states = [
                (y, v),

                (
                    np.array([0.4, -0.7]),
                    np.array([0.3, 0.5])
                )
            ]

            for yy, vv in states:

                a_ours, info = (
                    compute_safe_pbds_acceleration(
                        yy, vv, chart,
                        GOAL, CENTER, RADIUS,
                        safety_modes=(mode,),
                        return_info=True
                    )
                )

                state = torch.tensor(
                    np.concatenate([yy, vv])
                )

                A_off, b_off = (
                    safety_task.control_fn
                    .compute_constraint_matrices(
                        state
                    )
                )

                # Official constraints use <=.
                np.testing.assert_allclose(
                    A_off, -info["A"],
                    atol=1e-8, rtol=0
                )

                np.testing.assert_allclose(
                    np.asarray(b_off).reshape(-1),
                    -info["b"],
                    atol=1e-8, rtol=0
                )

                pbds.clear_cache()

                a_off = (
                    pbds.compute_ddot_sigma_via_qp(
                        torch.tensor(yy),
                        torch.tensor(vv),
                        use_direct_qp=True,
                        suppress_qp_failure=False
                    )
                )

                a_off = (
                    a_off.detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

                error = np.linalg.norm(
                    a_ours - a_off
                )

                print(f"\n{chart}, {mode}")

                print("Our acceleration:", a_ours)

                print("Official acceleration:", a_off)

                print("Difference:", error)

                print(
                    "Official safety margin:",
                    info["A"] @ a_off - info["b"]
                )


if __name__ == "__main__":

    test_official_safe_pbds()
    