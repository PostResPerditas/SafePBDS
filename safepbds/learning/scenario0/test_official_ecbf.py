import numpy as np
import torch

from safepbds.systems.sphere_double_integrator import (
    S2DoubleIntegrator,
    ChartType,
    DynamicsType
)

from safepbds.utils.control_utils import (
    ControlBarrierFunction
)

from safepbds.utils.s2_experiment_utils import (
    geodesic_distance
)

from ecbf import ecbf_smcs_constraint


torch.set_default_dtype(torch.float64)

center = np.array([0.3, 0.5, 0.1])
center /= np.linalg.norm(center)

goal = np.array([-0.5, 0.8, -0.3])
goal /= np.linalg.norm(goal)

radius = 0.5


system = S2DoubleIntegrator(
    dt=0.01,
    chart_type=ChartType.STEREO_NORTH,
    goal_emb=torch.tensor(goal),
    integrator="rk4",
    dynamics_type=DynamicsType.SMCS
)

system.reset(
    torch.tensor([1.0, 0.0, 0.0]),
    torch.tensor([0.0, 0.3, 0.2])
)


center_torch = torch.tensor(center)


def h(state):

    y = state[:2]

    x = system._chart_to_emb(y)

    return (
        geodesic_distance(x, center_torch)
        - radius
    )


f_dyn, g_dyn = (
    system.get_chart_ecbf_dynamics_fns()
)

cbf = ControlBarrierFunction(
    h=h,
    f=f_dyn,
    g=g_dyn,
    relative_degree=2,
    Kappa=torch.tensor([1.0, 2.0])
)

y = np.array([1.0, 0.0])
v = np.array([0.2, 0.3])

state = torch.tensor(
    np.concatenate([y, v])
)

A_official, b_official = (
    cbf.compute_constraint_matrices(state)
)

data = ecbf_smcs_constraint(
    0.0, y, v, "north",
    center, radius
)

A_ours = -data["p"].reshape(1, 2)

b_ours = -data["rhs_tau"]

print("Official A:", A_official)
print("Our A:", A_ours)

print("Official b:", b_official)
print("Our b:", b_ours)

np.testing.assert_allclose(
    A_official, A_ours,
    atol=1e-8, rtol=0
)

np.testing.assert_allclose(
    b_official, b_ours,
    atol=1e-8, rtol=0
)

print("Official ECBF constraint comparison passed.")
