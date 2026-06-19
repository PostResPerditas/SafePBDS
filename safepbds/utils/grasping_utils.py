"""
Adapted from https://github.com/alberthli/frogger
"""

import numpy as np
import scipy
import torch
from numba import jit
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer
from safepbds.utils.math_utils import compute_adjoint, compute_g_inv
from quantecon.optimize.linprog_simplex import linprog_simplex as linprog
from typing import Optional, Union, List
from collections import deque


def compute_gOCs(ps: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Computes the transformation from contact to object frame.

    Parameters
    ----------
    ps : np.ndarray, shape=(nc, 3)
        Location of contacts in the object frame. ps=P_OCs.
    normals : np.ndarray, shape=(nc, 3)
        Normal vectors at each point of contact in the object frame. These point INTO
        the object as a convention. Keywords: inward, outward, normal.

    Returns
    -------
    g_OCs : np.ndarray, shape=(nc, 4, 4)
        Rigid body transforms from the contact frames to the world.
    """
    nc = ps.shape[0]
    assert ps.shape[1] == 3
    assert normals.shape[0] == nc
    assert normals.shape[1] == 3

    # generating tangent vector using projection and cross product
    # arbitrary choices for creating tangent vectors
    zeta = np.array([1.2, 2.3, 3.4])
    zeta_prime = np.array([3.4, 2.3, 1.2])

    txs = np.repeat(zeta, nc).reshape((3, nc))
    flag = np.sqrt(np.sum((normals.T - np.expand_dims(zeta, -1)) ** 2, axis=0)) <= 1e-6
    # if normal = zeta, use zeta_prime
    txs[:, flag] = np.expand_dims(zeta_prime, -1)

    n_dot_ts = np.diag(normals @ txs)  # <n, t1>
    txs -= normals.T * n_dot_ts  # subtracting the projected component
    txs /= np.sqrt(np.sum(txs**2, axis=0))  # normalizing
    tys = np.cross(normals, txs.T).T

    # creating contact frame rotations
    # double swapaxes same as `np.moveaxis(_Rs, (0, 1, 2), (1, 2, 0))`
    # written this way for numba-compliance since moveaxis isn't supported yet
    _Rs = np.stack((txs, tys, normals.T), axis=-2)
    Rs = np.swapaxes(np.swapaxes(_Rs, 0, 1), 0, 2)

    # creating transforms
    top = np.concatenate((Rs, np.expand_dims(ps, -1)), axis=-1)
    bottom = np.zeros(Rs.shape[:-2] + (1, 4))
    bottom[..., -1] = 1
    g_OCs = np.concatenate((top, bottom), axis=-2)

    return g_OCs


def compute_jacobians_of_gOCs(
    ps: np.ndarray,
    normals: np.ndarray,
    epsilon: float = np.sqrt(np.finfo(float).eps),
):
    """
    Compute the Jacobian of compute_gOCs using finite difference
    g_OCs have shape (nc, 4, 4)

    Parameters
    ----------
    ps : np.ndarray, shape=(nc, 3)
        Location of contacts in the object frame. ps=P_OCs.
    normals : np.ndarray, shape=(nc, 3)
        Normal vectors at each point of contact in the object frame. These point INTO
        the object as a convention. Keywords: inward, outward, normal.
    epsilon : float, default=1e-6
        Epsilon for finite difference approximation.

    Returns
    -------
    jac_ps : np.ndarray, shape=(nc, 4, 4, nc, 3)
        Jacobian of compute_gOCs with respect to ps.
    jac_normals : np.ndarray, shape=(nc, 4, 4, nc, 3)
        Jacobian of compute_gOCs with respect to normals.
    """
    nc = ps.shape[0]
    jac_ps = scipy.optimize.approx_fprime(
        ps.flatten(),
        lambda ps_flat: compute_gOCs(ps_flat.reshape(ps.shape), normals).flatten(),
        epsilon,
    ).reshape((nc, 4, 4, nc, 3))
    jac_normals = scipy.optimize.approx_fprime(
        normals.flatten(),
        lambda normals_flat: compute_gOCs(
            ps, normals_flat.reshape(normals.shape)
        ).flatten(),
        epsilon,
    ).reshape((nc, 4, 4, nc, 3))
    return jac_ps, jac_normals


# Autodiff version of compute_gOCs
class ComputeGOCsAutodiff(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        ps: torch.Tensor,
        normals: torch.Tensor,
        epsilon: float = np.sqrt(np.finfo(float).eps),
    ):
        ctx.save_for_backward(ps, normals)
        ctx.epsilon = epsilon
        return torch.tensor(
            compute_gOCs(
                ps.detach().cpu().numpy(),
                normals.detach().cpu().numpy(),
            ),
            dtype=ps.dtype,
            device=ps.device,
            requires_grad=False,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (ps, normals) = ctx.saved_tensors
        jac_ps, jac_normals = compute_jacobians_of_gOCs(
            ps.detach().cpu().numpy(),
            normals.detach().cpu().numpy(),
            epsilon=ctx.epsilon,
        )
        jac_ps_torch = torch.tensor(jac_ps, dtype=ps.dtype, device=ps.device)
        jac_normals_torch = torch.tensor(jac_normals, dtype=ps.dtype, device=ps.device)
        grad_mul_jac_ps = grad_output.view(-1) @ jac_ps_torch.view(
            -1, np.prod(jac_ps_torch.shape[len(grad_output.shape) :])
        )
        grad_mul_jac_normals = grad_output.view(-1) @ jac_normals_torch.view(
            -1, np.prod(jac_normals_torch.shape[len(grad_output.shape) :])
        )

        return (
            grad_mul_jac_ps.view(jac_ps_torch.shape[len(grad_output.shape) :]),
            grad_mul_jac_normals.view(
                jac_normals_torch.shape[len(grad_output.shape) :]
            ),
            None,
        )


# Convenience function
def compute_gOCs_autodiff(
    ps: torch.Tensor,
    normals: torch.Tensor,
    epsilon: float = np.sqrt(np.finfo(float).eps),
):
    return ComputeGOCsAutodiff.apply(ps, normals, epsilon)


def compute_grasp_map_G(g_OCs: np.ndarray, model: str) -> np.ndarray:
    """Computes the grasp map G which maps a vector of contact forces expressed in
    their local contact frames to wrenches in the object frame.

    TODO(ahl): convert this to a numba function.

    Parameters
    ----------
    g_OCs : np.ndarray, shape=(nc, 4, 4)
        An array of all the rigid body transforms from contact frame i to the world.
        Each element is given by the 4x4 homogeneous transform.
    model : str, default="hard"
        Contact model. Can be "hard" or "soft".

    Returns
    -------
    G : np.ndarray, shape=(6, nc*nb)
        Grasp matrix. nc=number of contacts, nb=number of wrench basis vectors.
        nb is the number of basis vectors for contact wrench. With a hard contact
        model, nb=3. With soft, nb=4.
    """
    assert model in ["hard", "soft"]

    # constructing wrench basis
    if model == "hard":
        Bc = np.zeros((6, 3))
        Bc[0, 0] = 1
        Bc[1, 1] = 1
        Bc[2, 2] = 1
    elif model == "soft":
        Bc = np.zeros((6, 4))
        Bc[0, 0] = 1
        Bc[1, 1] = 1
        Bc[2, 2] = 1
        # Soft contact can apply torque. See Table 5.2 of [Murray,Li,Sastry 1994]
        Bc[-1, -1] = 1
    else:
        raise ValueError("model must be 'hard' or 'soft'!")

    # computing grasp matrix
    # (nc, 6, 6)
    Ad_ginv_T = np.swapaxes(compute_adjoint(compute_g_inv(g_OCs)), -2, -1)
    G_stacked = Ad_ginv_T @ Bc  # (nc, 6, nb)
    G = np.hstack(G_stacked)  # (6, nc*nb)
    return G


def compute_jacobian_of_grasp_map_G(
    g_OCs: np.ndarray,
    model: str = "hard",
    epsilon: float = np.sqrt(np.finfo(float).eps),
):
    """
    Compute the Jacobian of compute_grasp_map_G using finite difference
    grasp_map_G has shape (6, nc*nb). With a hard contact model, nb=3. With soft, nb=4

    Parameters
    ----------
    g_OCs : np.ndarray, shape=(nc, 4, 4)
        An array of all the rigid body transforms from contact frame i to the world.
        Each element is given by the 4x4 homogeneous transform.
    model : str, default="hard"
        Contact model. Can be "hard" or "soft".
    epsilon : float, default=1e-6
        Epsilon for finite difference approximation.

    Returns
    -------
    jac_g_OCs : np.ndarray, shape=(6, nc*nb, nc, 4, 4)
        Jacobian of compute_grasp_map_G with respect to g_OCs.
    """
    nc = g_OCs.shape[0]
    nb = 3 if model == "hard" else 4
    g_OCs_shape = g_OCs.shape
    jac_g_OCs = scipy.optimize.approx_fprime(
        g_OCs.flatten(),
        lambda g_OCs_flat, md=model: compute_grasp_map_G(
            g_OCs_flat.reshape(g_OCs_shape), md
        ).flatten(),
        epsilon,
    ).reshape((6, nc * nb, nc, 4, 4))
    return jac_g_OCs


class ComputeGraspMapGAutodiff(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        g_OCs: torch.Tensor,
        model: str = "hard",
        epsilon: float = np.sqrt(np.finfo(float).eps),
    ):
        ctx.save_for_backward(g_OCs)
        ctx.model = model
        ctx.epsilon = epsilon
        return torch.tensor(
            compute_grasp_map_G(g_OCs.detach().cpu().numpy(), model),
            dtype=g_OCs.dtype,
            device=g_OCs.device,
            requires_grad=False,
        )

    def backward(ctx, grad_output: torch.Tensor):
        (g_OCs,) = ctx.saved_tensors
        jac_g_OCs = torch.tensor(
            compute_jacobian_of_grasp_map_G(
                g_OCs.detach().cpu().numpy(), model=ctx.model, epsilon=ctx.epsilon
            ),
            dtype=g_OCs.dtype,
            device=g_OCs.device,
        )
        grad_mul_g_OCs = grad_output.view(-1) @ jac_g_OCs.view(
            -1, np.prod(jac_g_OCs.shape[len(grad_output.shape) :])
        )
        return (
            grad_mul_g_OCs.view(jac_g_OCs.shape[len(grad_output.shape) :]),
            None,
            None,
        )


# Convenience functions
def compute_grasp_map_G_autodiff(
    g_OCs: torch.Tensor,
    model: str = "hard",
    epsilon: float = np.sqrt(np.finfo(float).eps),
):
    return ComputeGraspMapGAutodiff.apply(g_OCs, model, epsilon)


def compute_primitive_forces_Fc(
    ns: int, mu: float, model: str, gamma: float = 0.0, num_fingers=None
):
    """Computes primitive contact forces Fc in a contact frame for a pyramidal approximation

    These are the forces along the edges of a friction pyramid with unit norm.

    TODO(ahl): convert this to a numba function.

    Parameters
    ----------
    ns : int
        Number of sides of pyramid for the cone.
    mu : float
        Coefficient of friction.
    model : str, default="hard"
        Contact model. Can be "hard" or "soft".
    gamma : float, default=0.0
        Torque coefficient for soft contact.
    num_fingers : int, default=None
        Number of fingers. If None, return Fc without considering fingers

    Returns
    -------
    fs : np.ndarray, shape=(3, ns) for hard contact or shape=(4, ns + 2) for soft contact.
        Array of primitive wrenches.
    """
    assert ns >= 3
    assert mu > 0.0
    if model == "soft":
        assert gamma > 0
    assert model in ["hard", "soft"]
    if model == "hard":
        fs = np.zeros((3, ns))
    elif model == "soft":
        fs = np.zeros((4, ns + 2))
        # The last two basis represent the wrench
        fs[2, -2:] = 1.0 * np.sqrt(1 / (1 + gamma**2))
        fs[3, -1] = gamma * np.sqrt(1 / (1 + gamma**2))
        fs[3, -2] = -gamma * np.sqrt(1 / (1 + gamma**2))
    else:
        raise ValueError("model must be 'hard' or 'soft'!")
    nums = np.arange(ns)
    # The force basis are normalized.
    fs[0, :ns] = mu * np.sqrt(1 / (1 + mu**2)) * np.cos(2 * np.pi * nums / ns)
    fs[1, :ns] = mu * np.sqrt(1 / (1 + mu**2)) * np.sin(2 * np.pi * nums / ns)
    fs[2, :ns] = np.sqrt(1 / (1 + mu**2))
    if num_fingers is None:
        return fs
    else:
        return np.kron(np.eye(num_fingers), fs)


def compute_W(G: np.ndarray, model: str = "hard") -> np.ndarray:
    """
    Fully compute the matrix of basis wrenches.
    1. Compute grasp map G
    2. Compute the
    """
    raise NotImplementedError


@jit(nopython=True, fastmath=True, cache=True)
def min_weight_lp(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given basis wrenches, solves the min-weight LP.

    Parameters
    ----------
    W : np.ndarray, shape=(6, m)
        The matrix of basis wrenches.
        W must contain 7 affinely independent wrenches.

    Returns
    -------
    x_opt : np.ndarray, shape=(m + 1,)
        The optimal primal solution, x = (alpha, l), where the alphas are the
        convex weights and l is the min-weight.
    lamb_opt : np.ndarray, shape=(m,)
        The optimal dual solution for the inequality constraints.
    nu_opt : np.ndarray, shape=(7,)
        The optimal dual solution for the equality constraints.
    """
    # To be able to find 7 columns in W that are affinely independent (denote as W': 6x7),
    # [W'T 1]:7x7 must be full rank. See proof of Thm.1 in FRoGGeR paper

    bar_W = np.vstack((W, np.ones((1, W.shape[-1]))))
    assert np.linalg.matrix_rank(bar_W) == 7

    m = W.shape[-1]
    Im = np.eye(m)
    ones_m = np.ones((m, 1))
    w_bar = np.zeros(6)  # wrench whose convex hull membership is checked

    # numba-compiled quantecon simplex method
    # [NOTE] we must convert the LP to standard form to use quantecon's linprog.
    # Thus, we add slack variables for the non-negativity constraints on the
    # standard form decision variables
    c = np.concatenate((np.zeros(2 * m), np.array([1, -1])))
    top = np.concatenate((W, -W, np.zeros((6, 2))), axis=1)
    bot = np.concatenate((ones_m.T, -ones_m.T, np.zeros((1, 2))), axis=1)
    Aeq = np.concatenate((top, bot), axis=0)
    beq = np.concatenate((w_bar, np.array([1.0])))
    Ain = np.concatenate((-Im, Im, ones_m, -ones_m), axis=1)
    res = linprog(c, A_ub=Ain, b_ub=np.zeros(m), A_eq=Aeq, b_eq=beq)
    x_ = res.x
    x_p = np.concatenate((x_[:m], np.array([x_[-2]])))
    x_m = np.concatenate((x_[m : 2 * m], np.array([x_[-1]])))

    x_opt = x_p - x_m
    lamb_opt = res.lambd[:m]
    nu_opt = res.lambd[m:]

    return (
        x_opt,
        lamb_opt,
        nu_opt,
    )


cvxpylayers = {}
lstar_cache = {}
hash_deque = deque()


def compute_lstar_from_W_cvxpy(
    W: Union[np.ndarray, torch.Tensor],
    solver_args: dict = {"eps": 1e-7},
) -> Union[np.ndarray, torch.Tensor]:
    """Same as min_weight_lp but solved with CVXPY"""
    # defining cvx problem
    if isinstance(W, np.ndarray):
        W = torch.tensor(W)
    m = W.shape[-1]
    if m not in cvxpylayers:
        alpha = cp.Variable(m)  # convex weights
        l = cp.Variable(1)  # minimum weight lower bound
        W_var = cp.Parameter((6, m))  # wrench matrix
        constraints = [
            W_var @ alpha == np.zeros(6),
            cp.sum(alpha) == 1.0,
            alpha >= l,
        ]
        objective = cp.Minimize(-l)  # maximizing the minimum convex weight
        cvxpy_problem = cp.Problem(objective, constraints)
        assert cvxpy_problem.is_dpp()

        cvxpylayers[m] = CvxpyLayer(
            cvxpy_problem, parameters=[W_var], variables=[alpha, l]
        )
    # This is the optimal decision variable
    # The caching was breaking gradients! When we retrieve from cache,
    # the gradient graph is lost. We need to always compute fresh.
    # W_hash = hash(W.detach().cpu().numpy().tobytes())
    # if W_hash not in lstar_cache:
    #     if len(hash_deque) > 10000:
    #         lstar_cache.pop(hash_deque.popleft())
    #     hash_deque.append(W_hash)
    #     lstar_cache[W_hash] = cvxpylayers[m](W, solver_args=solver_args)
    # sol = lstar_cache[W_hash]
    sol = cvxpylayers[m](W, solver_args=solver_args)
    return (
        sol[1].squeeze()
        if isinstance(sol[1], torch.Tensor)
        else sol[1].squeeze().detach().cpu().numpy()
    )


# @jit(nopython=True, fastmath=True, cache=True)
def min_weight_gradient(
    x_opt: np.ndarray,
    lamb_opt: np.ndarray,
    nu_opt: np.ndarray,
    W: np.ndarray,
    # DW: np.ndarray,
) -> np.ndarray:
    """Computes the gradient of the min-weight metric with respect to q.

    Parameters
    ----------
    x_opt : np.ndarray, shape=(m + 1,)
        The optimal primal solution, x = (alpha, l), where the alphas are the
        convex weights and l is the min-weight.
    lamb_opt : np.ndarray, shape=(m,)
        The optimal dual solution for the inequality constraints.
    nu_opt : np.ndarray, shape=(7,)
        The optimal dual solution for the equality constraints.
    W : np.ndarray, shape=(6, m)
        The matrix of basis wrenches.
    DW : np.ndarray, shape=(6, m, n)
        The Jacobian of the basis wrenches with respect to q.

    Returns
    -------
    Dl : np.ndarray, shape=(n,)
        The gradient of the min-weight metric with respect to q.
    """
    m = lamb_opt.shape[0]
    Im = np.eye(m)
    ones_m = np.ones((m, 1))

    # [NOTE] these are the inequality and equality constraint matrices in the
    # original formulation. We use these to compute the gradient, not to set up
    # the LP, which must be put in standard form for quantecon's linprog method.
    Ain = np.concatenate((-Im, ones_m), axis=1)
    Aeq = np.zeros((7, m + 1))
    Aeq[:-1, :-1] = W
    Aeq[-1, :-1] = 1.0

    # jacobian of KKT wrt W
    _DH_W1_T = np.kron(Im, nu_opt[:6]).reshape((m, m, 6))
    _DH_W1 = np.swapaxes(_DH_W1_T, -1, -2)
    _DH_W2 = np.kron(np.eye(6), x_opt[:m]).reshape((6, 6, m))
    DH_W = np.concatenate(
        (_DH_W1, np.zeros((m + 1, 6, m)), _DH_W2, np.zeros((1, 6, m)))
    )
    C = np.vstack((Ain * np.expand_dims(lamb_opt, -1), Aeq))
    _DH_W = DH_W.reshape((2 * m + 8, 6 * m))  # 3d -> 2d for lstsq

    # computing Dl explicitly using chain rule + sparsity exploit
    RHS2 = _DH_W[m + 1 :, :]  # bottom block of _DH_W
    Dl_W = -np.linalg.lstsq(C, RHS2)[0][-1, :].reshape((6, m))
    return Dl_W
    # Dl = Dl_W.reshape(-1) @ DW.reshape((-1, DW.shape[-1]))
    # return Dl


def compute_lstar_from_object_contact(
    object_contacts: torch.Tensor,
    contact_fingertip_indices: List[int],
    contact_model: str,
    num_friction_pyramid_sides: int,
    mu: float,
    gamma: float = 0.1,
    epsilon: float = 1e-4,
    solver_args: dict = {"eps": 1e-6},
):
    """
    Compute the L* value given the torch tensor describing the object contact.
    If the fingertips are not on the object, this function
    will query the nearest point on the object to the fingertip position and use that as the normal direction.
    :param object_contact: shape (4, 7) representing 4 fingers x (3D pos, 3D normal, 1D dist)
    :param contact_fingertip_indices: indices of the fingertips to use for the computation. Note that the fingers are ordered as (index, middle, ring, thumb).
    """
    # At least 3 fingertips are needed
    selected_contacts = object_contacts[contact_fingertip_indices]
    return compute_lstar_from_p_W_and_normals(
        p_Ws=selected_contacts[:, :3],
        n_Ws=selected_contacts[:, 3:6],
        contact_model=contact_model,
        num_friction_pyramid_sides=num_friction_pyramid_sides,
        mu=mu,
        gamma=gamma,
        epsilon=epsilon,
        solver_args=solver_args,
    )


def compute_lstar_from_p_W_and_normals(
    p_Ws: Union[torch.Tensor, np.ndarray],
    n_Ws: Union[torch.Tensor, np.ndarray],
    contact_model: str,
    num_friction_pyramid_sides: int,
    mu: float,
    gamma: float = 0.0,
    epsilon: float = np.sqrt(np.finfo(float).eps),
    solver_args: dict = {"eps": 1e-6},
):
    """
    Compute the minimum weight metric given a collection of grasp points on the object and their normals
    This version uses torch autodiff and is thus differentiable

    Parameters
    ----------
    p_Ws : torch.Tensor, shape=(n, 3)
        The collection of grasp points on the object.
    n_Ws : torch.Tensor, shape=(n, 3)
        The collection of normals at the grasp points. These point INTO the object.
    contact_model : str, default="soft"
        Contact model. Can be "hard" or "soft".
    num_friction_pyramid_sides : int, default=4
        The number of sides of the friction pyramid.
    mu : float, default=0.5
        The Coloumb force friction coefficient.
    gamma : float, default=0.0
        The torque friction coefficient.
    epsilon: float, default=np.sqrt(np.finfo(float).eps)
        The epsilon for the finite difference differentiation. Used in autodiff only
    solver_options : dict, default={"eps": 1e-7}
        The options for the cvxplayer solver (SCS).
    """
    primitive_forces = compute_primitive_forces_Fc(
        num_friction_pyramid_sides,
        mu,
        contact_model,
        gamma,
        num_fingers=p_Ws.shape[0],
    )
    if isinstance(p_Ws, np.ndarray):
        g_OCs = compute_gOCs(p_Ws, n_Ws)
        grasp_map = compute_grasp_map_G(g_OCs, model=contact_model)  # 6x9
        W = grasp_map @ primitive_forces
        lstar = compute_lstar_from_W_cvxpy(W)
        return lstar.detach().cpu().numpy()
    # torch version
    else:
        g_OCs = compute_gOCs_autodiff(p_Ws, n_Ws, epsilon=epsilon)
        grasp_map = compute_grasp_map_G_autodiff(
            g_OCs, model=contact_model, epsilon=epsilon
        )
        primitive_forces_tensor = torch.tensor(
            primitive_forces, dtype=p_Ws.dtype, device=p_Ws.device, requires_grad=False
        )
        W = grasp_map @ primitive_forces_tensor

        return compute_lstar_from_W_cvxpy(W, solver_args=solver_args)


def compute_contact_wrenches_from_p_W_and_normals(
    p_Ws: Union[torch.Tensor, np.ndarray],
    n_Ws: Union[torch.Tensor, np.ndarray],
    contact_model: str,
    num_friction_pyramid_sides: int,
    mu: float,
    gamma: float = 0.0,
    min_normal_force: float = 0.0,
    net_external_wrench: Optional[np.ndarray] = None,
    solver_args: dict = {"eps": 1e-6},
    max_alpha: float = 200.0,
):
    """
    Given a specific disturbance force, compute the contact force that will reject the disturbance,
    while applying at least the minimum normal force at each contact point.

    The formulation is a modified version of Equation (1) in the FRoGGeR paper [Li 2023].
    Using the contact points and normals, we can compute the wrench matrix
    W(q)∈ ℝ⁶*ᵐ, which is the matrix of basis wrenches.
    We solve the following QP for decision variable α:
    min ‖α‖²
    s.t.
    W(q)α = Wₑₓₜ (reject external wrench)
    αᵢ ≥ 0 (non-negativity)
    αᵢ + ... + αᵢ₊ₙ ≥ √{1+μ²} fₘᵢₙ ₙ (apply minimum normal force)

    Returns
    -------
    optimal_contact_forces : np.ndarray, shape=(nc, 3)
        The optimal contact forces.
    """
    nc = p_Ws.shape[0]
    if net_external_wrench is None:
        net_external_wrench = np.zeros(6)
    primitive_forces = compute_primitive_forces_Fc(
        num_friction_pyramid_sides,
        mu,
        contact_model,
        gamma,
        num_fingers=p_Ws.shape[0],
    )
    g_OCs = compute_gOCs(p_Ws, n_Ws)  # nc x 4 x 4 rigid transformations
    grasp_map = compute_grasp_map_G(g_OCs, model=contact_model)  # 6x(nc*nb)
    W = grasp_map @ primitive_forces
    # Set up the optimization problem
    alpha = cp.Variable(W.shape[1], nonneg=True)  # convex weights
    constraints = [W @ alpha == net_external_wrench, alpha <= max_alpha]
    for i in range(nc):
        constraints.append(
            alpha[
                i * num_friction_pyramid_sides : (i + 1) * num_friction_pyramid_sides
            ].sum()
            >= min_normal_force * np.sqrt(1 + mu**2)
        )

    objective_fn = 0.0
    for i in range(nc):
        objective_fn += cp.sum_squares(
            W[:, num_friction_pyramid_sides * i : num_friction_pyramid_sides * (i + 1)]
            @ alpha[
                num_friction_pyramid_sides * i : num_friction_pyramid_sides * (i + 1)
            ]
        )
    objective = cp.Minimize(objective_fn)  # maximizing the minimum convex weight
    prob = cp.Problem(objective, constraints)
    assert prob.is_dpp()
    prob.solve()
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(
            "Contact-wrench QP did not solve to optimality "
            f"(status={prob.status}, value={prob.value})."
        )

    # Compute the contact wrench at each contact point
    W_w = np.zeros((nc, 6))  # World frame contact wrenches
    alpha_opt = alpha.value.reshape((nc, num_friction_pyramid_sides))
    for i in range(nc):
        W_w[i] = (
            W[:, num_friction_pyramid_sides * i : num_friction_pyramid_sides * (i + 1)]
            @ alpha_opt[i]
        )
        # fc_finger = primitive_forces[
        #     3 * i : 3 * (i + 1),
        #     i * num_friction_pyramid_sides : (i + 1) * num_friction_pyramid_sides,
        # ]  # 3xns
        # F_c[i] = fc_finger @ alpha_opt[i]
    return W_w
