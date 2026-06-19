"""
Wrappers for cvxpylayer functions

"""

import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer
import torch


def compute_objective_value_from_optimal_z(Q_torch, p_torch, r_torch, z):
    return (
        z.view(1, -1) @ Q_torch @ z.view(-1, 1)
        + p_torch.view(1, -1) @ z.view(-1, 1)
        + r_torch
    ).squeeze()


def solve_differentiable_qp(Q_torch, p_torch, G_torch, h_torch, r_torch):
    """
    Construct and solve a differentiable quadratic program of the form
    min z^TQz + p^Tz, r
    s.t. Gz <= h
    We write z^TQz as ||U@z||^2, where Q=U^T U via Cholesky decomposition.
    Then the problem is converted to
    min ||U@z||^2 + p^Tz, r
    s.t. Gz <= h

    Returns:
    the optimal decision variable values (x)
    """
    assert Q_torch.shape[0] == Q_torch.shape[1]
    assert G_torch.shape[0] == h_torch.shape[0]
    assert G_torch.shape[1] == Q_torch.shape[0]

    zdim = Q_torch.shape[0]
    num_constr = G_torch.shape[0]

    # Construct the variables
    U = cp.Parameter(
        (zdim, zdim),
        PSD=True,
    )
    p = cp.Parameter(zdim)
    G = cp.Parameter((num_constr, zdim))
    h = cp.Parameter(num_constr)
    r = cp.Parameter(1)

    z = cp.Variable(zdim)

    quad_form = cp.sum_squares(U @ z)
    constraints = [G @ z <= h]
    objective = quad_form + p @ z + r
    problem = cp.Problem(
        cp.Minimize(objective),
        constraints,
    )

    # Create a cvxpylayer
    cvxpylayer = CvxpyLayer(problem, parameters=[U, p, G, h, r], variables=[z])
    # FIXME: torch.linalg.cholesky segfaults with torch 2.3.0 on mac
    # 1.13.1 seems to work though
    U_torch = torch.linalg.cholesky(Q_torch, upper=True)
    # A = LDL^T
    # LD, pivots = torch.linalg.ldl_factor(Q_torch)
    # U_torch = torch.diag(torch.sqrt(pivots)) @ (LD.T)

    sol = cvxpylayer(
        U_torch.view(U.shape),
        p_torch.view(p.shape),
        G_torch.view(G.shape),
        h_torch.view(h.shape),
        r_torch.view(1, 1),
        # solver_args={"solve_method": "ECOS"},
    )
    # The solution is the optimal decision variable z, which is 1D
    return sol[0].view(-1)


def solve_differentiable_qp_objective(
    Q_torch, p_torch, G_torch, h_torch, r_torch, s=1.0
):
    """
    Sugar function to solve the differentiable QP and return the objective value
    """
    z = solve_differentiable_qp(Q_torch, p_torch, G_torch, h_torch, r_torch)
    return compute_objective_value_from_optimal_z(Q_torch, p_torch, r_torch, z) * s
