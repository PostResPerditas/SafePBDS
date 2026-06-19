import torch
import numpy as np
from numba import jit
import cvxpy as cp

from safepbds.utils.transforms import matrix_to_quaternion
from scipy.spatial.transform import Rotation as R


def construct_and_solve_qp_cvxpy(Q, p, G, h, r, A=None, b=None):
    if isinstance(Q, torch.Tensor):
        Q = Q.detach().cpu().numpy()
    if isinstance(p, torch.Tensor):
        p = p.detach().cpu().numpy()
    if isinstance(G, torch.Tensor):
        G = G.detach().cpu().numpy()
    if isinstance(h, torch.Tensor):
        h = h.detach().cpu().numpy()
    if isinstance(r, torch.Tensor):
        r = r.detach().cpu().numpy()
    z_cp = cp.Variable(Q.shape[0])
    constraints = [G @ z_cp <= h.reshape(-1)]
    if A is not None:
        constraints.append(A @ z_cp == b)
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(z_cp, Q) + p @ z_cp + r),
        constraints,
    )
    prob.solve()
    return prob.value, z_cp.value


#
@jit(nopython=True, fastmath=True, cache=True)
def wedge(a: np.ndarray) -> np.ndarray:
    """Skew-symmetric wedge operator. Can compute in batches.
    Adapted from https://github.com/alberthli/frogger

    Parameters
    ----------
    a : np.ndarray, shape=(..., 3)
        Input vector.

    Returns
    -------
    a_wedge : np.ndarray, shape=(..., 3, 3)
        Skew-symmetric form of a.
    """
    assert a.shape[-1] == 3
    a1 = a[..., 0]
    a2 = a[..., 1]
    a3 = a[..., 2]
    a_wedge = np.zeros(a.shape[:-1] + (3, 3))
    a_wedge[..., 0, 1] = -a3
    a_wedge[..., 0, 2] = a2
    a_wedge[..., 1, 0] = a3
    a_wedge[..., 1, 2] = -a1
    a_wedge[..., 2, 0] = -a2
    a_wedge[..., 2, 1] = a1
    return a_wedge


@jit(nopython=True, fastmath=True, cache=True)
def vee(A: np.ndarray) -> np.ndarray:
    """Inverse of the wedge operator. Can compute in batches.
    Adapted from https://github.com/alberthli/frogger

    Parameters
    ----------
    A : np.ndarray, shape=(..., 3, 3)
        A skew-symmetric matrix.

    Returns
    -------
    A_vee : np.ndarray, shape=(..., 3)
        The vee'd representation of A.
    """
    assert A.shape[-2:] == (3, 3)
    A_vee = np.zeros(A.shape[:-1])
    A_vee[..., 0] = A[..., 2, 1]
    A_vee[..., 1] = A[..., 0, 2]
    A_vee[..., 2] = A[..., 1, 0]
    return A_vee


def quat_inverse_torch(q: torch.Tensor) -> torch.Tensor:
    """
    Compute the inverse of a quaternion [w, x, y, z] as [w, -x, -y, -z]
    """
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_multiply(q1, q2):
    # Hamilton product of two quaternions.
    # q1 = [w1, x1, y1, z1], q2 = [w2, x2, y2, z2]
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.array([w, x, y, z])


def quat_multiply_torch(q1, q2):
    """
    Multiply two quaternions q1 * q2 using torch tensors for autodiff.
    Quaternions are in [qw, qx, qy, qz] format (scalar first).
    Adapted from math_utils.quat_multiply for torch tensors.
    """
    # Extract components
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]

    # Quaternion multiplication formula (Hamilton product)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([w, x, y, z])


def quat_geodesic_distance(q1, q2):
    """
    Compute the geodesic distance between two unit quaternions.

    The geodesic distance is the angle between the two rotations, which can be computed
    using the dot product of the quaternions. For unit quaternions, the geodesic distance
    is 2 * arccos(|q1 · q2|), where the absolute value handles the fact that q and -q
    represent the same rotation.

    Parameters
    ----------
    q1 : np.ndarray, shape=(4,)
        First quaternion in scalar-first format [w, x, y, z]
    q2 : np.ndarray, shape=(4,)
        Second quaternion in scalar-first format [w, x, y, z]

    Returns
    -------
    distance : float
        Geodesic distance in radians between the two quaternions
    """
    # Ensure quaternions are unit quaternions
    q1_normalized = q1 / np.linalg.norm(q1)
    q2_normalized = q2 / np.linalg.norm(q2)

    # Compute dot product
    dot_product = np.dot(q1_normalized, q2_normalized)

    # Take absolute value to handle q and -q representing the same rotation
    dot_product_abs = np.abs(dot_product)

    # Clamp to [0, 1] to avoid numerical issues
    dot_product_abs = np.clip(dot_product_abs, 0.0, 1.0)

    # Compute geodesic distance: 2 * arccos(|q1 · q2|)
    # Note: arccos(1) = 0, arccos(0) = π/2, arccos(-1) = π
    distance = 2.0 * np.arccos(dot_product_abs)

    return distance


def compute_g_inv(g: np.ndarray) -> np.ndarray:
    """Inverse of homogeneous transform. Can compute in batches.
    Adapted from https://github.com/alberthli/frogger

    TODO(ahl): convert this to a numba function.

    Parameters
    ----------
    g : np.ndarray, shape=(..., 4, 4)
        Input homogeneous transform.

    Returns
    -------
    g_inv : np.ndarray, shape=(..., 4, 4)
        Inverse of g.
    """
    assert g.shape[-2:] == (4, 4)
    R = g[..., :3, :3]  # (..., 3, 3)
    p = g[..., :3, -1:]  # (..., 3, 1)

    Rt = np.swapaxes(R, -2, -1)

    top = np.concatenate((Rt, -Rt @ p), axis=-1)
    bottom = np.zeros(Rt.shape[:-2] + (1, 4))
    bottom[..., -1] = 1
    g_inv = np.concatenate((top, bottom), axis=-2)
    return g_inv


def compute_adjoint(g: np.ndarray) -> np.ndarray:
    """Computes the adjoint of a homogeneous transform. Can compute in batches.

    TODO(ahl): convert this to a numba function.

    Parameters
    ----------
    g : np.ndarray, shape=(..., 4, 4)
        Input homogeneous transform.

    Returns
    -------
    Ad_g : np.ndarray, shape=(..., 6, 6)
        Adjoint of g.
    """
    assert g.shape[-2:] == (4, 4)
    R = g[..., :3, :3]  # (..., 3, 3)
    p = g[..., :3, -1]  # (..., 3, 1)

    Ad_g = np.zeros(R.shape[:-2] + (6, 6))
    Ad_g[..., :3, :3] = R
    Ad_g[..., 3:, 3:] = R
    Ad_g[..., :3, 3:] = wedge(p) @ R
    return Ad_g


def complete_basis(vector):
    """
    Complete a basis in R^3 from a given vector.

    Parameters:
        vector (list or numpy array): A 3-dimensional vector.

    Returns:
        numpy array: A 3x3 matrix where each row is a basis vector.
    """
    vector = np.array(vector)

    if vector.shape != (3,):
        raise ValueError("Input vector must be 3-dimensional.")

    # Normalize the input vector
    v1 = vector / np.linalg.norm(vector)

    # Find a vector not collinear with v1
    if np.allclose(v1, [1, 0, 0]) or np.allclose(v1, [-1, 0, 0]):
        v2 = np.array([0, 1, 0])
    else:
        v2 = np.array([1, 0, 0])

    # Orthogonalize v2 against v1 using the Gram-Schmidt process
    v2 = v2 - np.dot(v2, v1) * v1
    v2 = v2 / np.linalg.norm(v2)

    # Find a third vector orthogonal to both v1 and v2
    v3 = np.cross(v1, v2)
    v3 = v3 / np.linalg.norm(v3)

    # Combine into a basis
    basis = np.array([v1, v2, v3])
    return basis.T


def compute_Jw_q(q: np.ndarray) -> np.ndarray:
    """
    Compute the Jacobian that maps a 3D spatial angular velocity to a quaternion derivative
    Parameters:
        q: a 4D quaternion WXYZ
    Returns:
        a 4x3 matrix
    """
    if isinstance(q, torch.Tensor):
        q0, q1, q2, q3 = (
            q.squeeze()
        )  # Decompose quaternion into scalar and vector parts
        # Construct the Jacobian matrix J_q
        J_q = 0.5 * torch.tensor(
            [[-q1, -q2, -q3], [q0, -q3, q2], [q3, q0, -q1], [-q2, q1, q0]],
            dtype=q.dtype,
        )
    else:
        q0, q1, q2, q3 = (
            q.squeeze()
        )  # Decompose quaternion into scalar and vector parts
        # Construct the Jacobian matrix J_q
        J_q = 0.5 * np.array(
            [[-q1, -q2, -q3], [q0, -q3, q2], [q3, q0, -q1], [-q2, q1, q0]]
        )
    return J_q


def compute_Jw_q_world(q: np.ndarray) -> np.ndarray:
    """
    Jacobian mapping world-frame angular velocity to quaternion derivative.

    Implements qdot = 0.5 * [0, omega_world] * q (left quaternion multiply).

    This is distinct from compute_Jw_q, which implements
    qdot = 0.5 * q * [0, omega_body] (right multiply, body-frame omega).

    MuJoCo's mj_jacSite returns the world-frame rotational Jacobian, so
    this function must be used when composing with jacr.

    Parameters:
        q: Unit quaternion (4,) in wxyz format [w, x, y, z].

    Returns:
        (4, 3) matrix such that qdot = J @ omega_world.
    """
    q = np.asarray(q).flatten()
    q0, q1, q2, q3 = q
    return 0.5 * np.array(
        [
            [-q1, -q2, -q3],
            [q0, q3, -q2],
            [-q3, q0, q1],
            [q2, -q1, q0],
        ]
    )


def mat_to_quat(mat, order: str = "wxyz"):
    """
    Convert a 3x3 rotation matrix to a quaternion.

    Args:
        mat: 3x3 rotation matrix.
        order: Order of the output quaternion, either "wxyz" or "xyzw".

    Returns:
        Quaternion as [w, x, y, z] or [x, y, z, w].
    """
    # Extract matrix elements
    m00, m01, m02 = mat[0, 0], mat[0, 1], mat[0, 2]
    m10, m11, m12 = mat[1, 0], mat[1, 1], mat[1, 2]
    m20, m21, m22 = mat[2, 0], mat[2, 1], mat[2, 2]

    # Calculate the trace of the matrix
    trace = m00 + m11 + m22

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif (m00 > m11) and (m00 > m22):
        s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    # Return quaternion in specified order
    if order == "xyzw":
        return np.array([x, y, z, w])
    else:
        return np.array([w, x, y, z])


def mat_to_quat_autodiff(mat):
    """
    Convert a rotation matrix to a quaternion.

    Args:
        R (torch.Tensor): A tensor of shape (..., 3, 3) representing rotation matrices.

    Returns:
        torch.Tensor: A tensor of shape (..., 4) representing quaternions in (w, x, y, z) format.

    This function is fully differentiable with respect to R.
    """
    # Compute the trace of the rotation matrix
    trace = mat[..., 0, 0] + mat[..., 1, 1] + mat[..., 2, 2]

    # Use a branchless formulation with clamped values to avoid sqrt of negative numbers.
    # Compute the four candidate quaternion components.
    qw = torch.sqrt(torch.clamp(1.0 + trace, min=1e-6)) / 2.0
    qx = (
        torch.sqrt(
            torch.clamp(
                1.0 + mat[..., 0, 0] - mat[..., 1, 1] - mat[..., 2, 2], min=1e-6
            )
        )
        / 2.0
    )
    qy = (
        torch.sqrt(
            torch.clamp(
                1.0 - mat[..., 0, 0] + mat[..., 1, 1] - mat[..., 2, 2], min=1e-6
            )
        )
        / 2.0
    )
    qz = (
        torch.sqrt(
            torch.clamp(
                1.0 - mat[..., 0, 0] - mat[..., 1, 1] + mat[..., 2, 2], min=1e-6
            )
        )
        / 2.0
    )

    # Adjust signs based on off-diagonal elements to ensure consistency.
    qx = torch.where((mat[..., 2, 1] - mat[..., 1, 2]) < 0, -qx, qx)
    qy = torch.where((mat[..., 0, 2] - mat[..., 2, 0]) < 0, -qy, qy)
    qz = torch.where((mat[..., 1, 0] - mat[..., 0, 1]) < 0, -qz, qz)

    # Stack components into a quaternion vector with format (w, x, y, z)
    quat = torch.stack((qw, qx, qy, qz), dim=-1)

    # Normalize the quaternion to ensure it is a unit quaternion
    quat = quat / torch.norm(quat, dim=-1, keepdim=True)

    return quat


def compute_three_point_plane(p1, p2, p3, return_flattened=False, return_quat=True):
    """
    Given three points, compute the following quantities:
    1. The geometric center of the points
    2. An orthogonol coordinate frame with x parallel to the vector from p1 to p2,
    y pointing from the projection of p3 onto p1-p2 to p3,
    and z perpendicular to the plane
    """
    center = (p1 + p2 + p3) / 3.0
    quat = None
    if isinstance(p1, torch.Tensor):
        x_axis = p2 - p1
        x_axis = x_axis / torch.linalg.norm(x_axis)
        y_axis = (p3 - p1) - torch.dot(x_axis, p3 - p1) * x_axis
        y_axis = y_axis / torch.linalg.norm(y_axis)
        z_axis = torch.linalg.cross(x_axis, y_axis)
        frame = torch.cat(
            [x_axis.unsqueeze(1), y_axis.unsqueeze(1), z_axis.unsqueeze(1)], dim=1
        )
        if return_quat:
            quat = matrix_to_quaternion(frame)
    else:
        frame = np.zeros((3, 3))
        frame[:, 0] = p2 - p1
        frame[:, 0] /= np.linalg.norm(frame[:, 0])
        frame[:, 1] = (p3 - p1) - np.dot(frame[:, 0], p3 - p1) * frame[:, 0]
        frame[:, 1] /= np.linalg.norm(frame[:, 1])
        frame[:, 2] = np.cross(frame[:, 0], frame[:, 1])
        if return_quat:
            quat = mat_to_quat(frame)
    orn_repr = quat if return_quat else frame
    if return_flattened:
        if isinstance(p1, torch.Tensor):
            return torch.cat([center, orn_repr.flatten()]).view(-1, 1)
        else:
            return np.concatenate([center, orn_repr.flatten()]).reshape(-1, 1)
    else:
        return center, orn_repr


def compute_jac_of_three_point_plane_autograd(
    p1, p2, p3, return_flattened=True, return_quat=True
):
    assert return_flattened == True
    is_torch = isinstance(p1, torch.Tensor)
    if not isinstance(p1, torch.Tensor):
        p1 = torch.tensor(p1)
        p2 = torch.tensor(p2)
        p3 = torch.tensor(p3)
    jacs_tuple = torch.autograd.functional.jacobian(
        lambda p1_, p2_, p3_: compute_three_point_plane(
            p1_, p2_, p3_, return_flattened=return_flattened, return_quat=return_quat
        ),
        (
            (p1, p2, p3)
            if isinstance(p1, torch.Tensor)
            else (torch.tensor(p1), torch.tensor(p2), torch.tensor(p3))
        ),
        create_graph=True,
        strict=False,
        vectorize=True,
    )  # 3-tuple of 12x1x3
    jac_all = torch.cat(jacs_tuple, dim=2).squeeze()
    if not is_torch:
        return jac_all.cpu().detach().numpy()
    else:
        return jac_all


def compute_rnplus1_embedding_of_rn_pole_chart(x, is_north_pole):
    """
    Compute the embedding ϕ̅: 𝕊ⁿ → ℝⁿ⁺¹ per Equation 14 of the PBDS paper.
    The input x is a stereographic projection of 𝕊ⁿ onto ℝⁿ using the north or south pole chart.
    """
    a = 1 + torch.sum(x**2, dim=-1, keepdim=True)
    phi_bar_1ton = 2.0 * x / a
    phi_bar_n = (2.0 - a) / a
    if is_north_pole:
        phi_bar_n *= -1.0
    return torch.cat([phi_bar_1ton, phi_bar_n], dim=-1)


def compute_rn_pole_chart_of_rnplus1_embedding(s, is_north_pole):
    """
    Compute the stereographic projection of 𝕊ⁿ onto ℝⁿ using the north or south pole chart.
    For 𝕊³, the point is represented as a quaternion (w,x,y,z)
    For 𝕊², the point is represented as (x,y,z)
    """
    s_normalized = s / torch.norm(s)
    if is_north_pole:
        a = 2.0 / (-s_normalized[..., -1] + 1.0)
    else:
        a = 2.0 / (s_normalized[..., -1] + 1.0)
    x = a * s_normalized[..., :-1] / 2.0
    return x


def map_to_pole_chart_and_back(quat, is_north_pole=False):
    # TODO: automatically decide which pole is better
    s = compute_rn_pole_chart_of_rnplus1_embedding(quat.squeeze(), is_north_pole)
    return compute_rnplus1_embedding_of_rn_pole_chart(s, is_north_pole).view(-1, 1)


def sample_unit_direction_in_cone_about_x_axis(
    min_aperture_angle, max_aperture_angle, num_samples=1
):
    """
    Sample random unit vectors in the cone about x.
    The cone is defined by the minimum and maximum aperture angles.
    First, sample a vector in the first quardarnt of the XY plane that is
    the sampled aperture angle away from the x-axis.
    Next, rotate the vector about the x-axis by the random roll.
    """
    random_apertures = (
        np.random.rand(num_samples) * (max_aperture_angle - min_aperture_angle)
        + min_aperture_angle
    )  # 0~1
    random_rolls = 2 * np.pi * np.random.rand(num_samples)
    random_xy_vectors = np.stack(
        [
            np.cos(random_apertures),
            np.sin(random_apertures),
            np.zeros(num_samples),
        ],
        axis=-1,
    )  # num_samples x 3
    # Todo: vectorize this
    ans = np.zeros((num_samples, 3))
    for i in range(num_samples):
        rot_mat = np.array(
            [
                [1, 0, 0],
                [0, np.cos(random_rolls[i]), -np.sin(random_rolls[i])],
                [0, np.sin(random_rolls[i]), np.cos(random_rolls[i])],
            ]
        )
        ans[i, :] = rot_mat @ random_xy_vectors[i, :]
    # No need to normalize as the vectores are already unit vectors
    return ans  # num_samples x 3


def sample_unit_direction_in_cone_about_vector(
    min_aperture_angle,
    max_aperture_angle,
    vector,
    num_samples=1,
    return_unit_vector=True,
):
    """
    Sample random unit vectors in the cone about a vector.
    The cone is defined by the minimum and maximum aperture angles.
    """
    # Find the rotation matrix that rotates the x-axis to the vector
    dir_about_x = sample_unit_direction_in_cone_about_x_axis(
        min_aperture_angle, max_aperture_angle, num_samples
    )
    return map_dir_about_x_to_dir_about_vector(
        dir_about_x, vector, num_samples, return_unit_vector
    )


def map_dir_about_x_to_dir_about_vector(
    dir_about_x,
    vector,
    num_samples=1,
    return_unit_vector=True,
):
    """
    Given a set of directions about the x-axis, map them to directions about a vector.
    """
    vector = vector.reshape(-1)
    vector_normalized = vector / np.linalg.norm(vector)
    axis = np.cross(np.array([1.0, 0.0, 0.0]), vector_normalized)
    if np.linalg.norm(axis) < 1e-6:
        # The vector is parallel to the x-axis
        if np.dot(vector_normalized, np.array([1.0, 0.0, 0.0])) > 0:
            # The vector is pointing in the opposite direction of the x-axis
            return dir_about_x
        else:
            # The vector is pointing away from the x-axis
            return -dir_about_x

    axis /= np.linalg.norm(axis)
    angle = np.arccos(np.dot(vector_normalized, np.array([1.0, 0.0, 0.0])))
    rot_mat = R.from_rotvec(angle * axis).as_matrix()
    ans = (rot_mat @ dir_about_x.T).T
    if return_unit_vector:
        return ans
    else:
        return ans * np.linalg.norm(vector)


def omega_matrix(omega):
    """Build the 4x4 Omega(ω) matrix for ω = [wx, wy, wz]."""
    wx, wy, wz = omega
    return np.array(
        [
            [0.0, -wx, -wy, -wz],
            [wx, 0.0, wz, -wy],
            [wy, -wz, 0.0, wx],
            [wz, wy, -wx, 0.0],
        ],
        dtype=float,
    )


