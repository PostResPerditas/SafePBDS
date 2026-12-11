import numpy as np
import torch

from safepbds.utils.control_utils import (
    BacksteppingControlBarrierFunction
)

from safepbds.systems.sphere_double_integrator import (
    s2_metric_tensor_torch,
    s2_christoffel_torch
)

from main_scenario1 import CENTER, RADIUS

from bcbf import bcbf_smcs_constraint


torch.set_default_dtype(torch.float64)

center_torch = torch.tensor(CENTER)


def make_official_bcbf(chart, mode):

    sign = 1.0 if chart == "north" else -1.0

    # Differentiable inverse stereographic projection.
    def chart_to_emb(y):

        D = 1.0 + y @ y

        return torch.cat([
            2.0 * y / D,
            (sign * (D - 2.0) / D).reshape(1)
        ])

    def h0(y):

        x = chart_to_emb(y)

        z = torch.clamp(
            x @ center_torch,
            -1.0, 1.0
        )

        return torch.acos(z) - RADIUS

    if mode == "round":

        metric_fn = s2_metric_tensor_torch

        christoffel_fn = s2_christoffel_torch

    else:

        metric_fn = None

        christoffel_fn = None

    return BacksteppingControlBarrierFunction(
        h0=h0,
        metric_fn=metric_fn,
        christoffel_fn=christoffel_fn,
        n_dims=2,
        epsilon=1.0,
        delta=0.1,
        dynamics_christoffel_fn=
            s2_christoffel_torch,
        alpha=1.0
    )

def compare_official_bcbf():

    for chart in ["north", "south"]:

        for mode in ["round", "flat"]:

            official = make_official_bcbf(
                chart, mode
            )

            y = np.array([1.0, 0.0])

            v = np.array([
                0.2 if chart == "north" else -0.2,
                0.3
            ])

            states = [
                (y, v),

                (
                    np.array([0.4, -0.7]),
                    np.array([0.3, 0.5])
                )
            ]

            for y, v in states:

                state = torch.tensor(
                    np.concatenate([y, v])
                )

                A_off, b_off = (
                    official.compute_constraint_matrices(
                        state
                    )
                )

                data = bcbf_smcs_constraint(
                    0.0, y, v, chart,
                    CENTER, RADIUS,
                    mode=mode
                )

                # Convert >= to <=.
                A_ours = -data["p_B"].reshape(1, -1)

                b_ours = -data["rhs_tau"]

                print(f"\n===== {chart}, {mode} =====")

                print("A official:", A_off)
                print("A ours:", A_ours)

                print("b official:", b_off)
                print("b ours:", b_ours)

                np.testing.assert_allclose(
                    A_off, A_ours,
                    atol=1e-8, rtol=0
                )

                np.testing.assert_allclose(
                    b_off, b_ours,
                    atol=1e-8, rtol=0
                )

    print("Official BCBF comparison passed.")


if __name__ == "__main__":

    compare_official_bcbf()
    