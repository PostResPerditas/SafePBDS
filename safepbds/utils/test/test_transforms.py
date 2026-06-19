import math
import unittest

import torch

from safepbds.utils.transforms import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    standardize_quaternion,
)


def _random_unit_quaternions(n, dtype=torch.float64):
    q = torch.randn(n, 4, dtype=dtype)
    q = q / q.norm(dim=-1, keepdim=True)
    return standardize_quaternion(q)


class TestTransforms(unittest.TestCase):
    """Property tests for the vendored quaternion <-> matrix transforms.

    Quaternions are real-part-first (w, x, y, z). Exact numerical equivalence
    with pytorch3d (value and gradient) is checked separately; these tests pin
    the mathematical properties and run without pytorch3d (i.e. in CI).
    """

    def setUp(self):
        torch.manual_seed(0)

    def test_identity_quaternion_is_identity_matrix(self):
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(
            quaternion_to_matrix(q), torch.eye(3, dtype=torch.float64)
        )

    def test_known_90_deg_about_z(self):
        s = math.sqrt(0.5)
        q = torch.tensor([s, 0.0, 0.0, s], dtype=torch.float64)  # 90 deg about +z
        expected = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
        )
        torch.testing.assert_close(quaternion_to_matrix(q), expected, atol=1e-12, rtol=0)

    def test_quaternion_to_matrix_is_special_orthogonal(self):
        R = quaternion_to_matrix(_random_unit_quaternions(64))
        eye = torch.eye(3, dtype=R.dtype).expand_as(R)
        torch.testing.assert_close(R.transpose(-1, -2) @ R, eye, atol=1e-10, rtol=0)
        torch.testing.assert_close(
            torch.linalg.det(R), torch.ones(64, dtype=R.dtype), atol=1e-10, rtol=0
        )

    def test_round_trip_quat_matrix_quat(self):
        q = _random_unit_quaternions(64)
        q_rt = matrix_to_quaternion(quaternion_to_matrix(q))
        torch.testing.assert_close(q_rt, q, atol=1e-7, rtol=0)

    def test_round_trip_matrix_quat_matrix(self):
        R = quaternion_to_matrix(_random_unit_quaternions(64))
        R_rt = quaternion_to_matrix(matrix_to_quaternion(R))
        torch.testing.assert_close(R_rt, R, atol=1e-7, rtol=0)

    def test_180_degree_rotations(self):
        # 180 deg about each axis exercises matrix_to_quaternion's argmax branch.
        rots = torch.stack(
            [
                torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)),
                torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float64)),
                torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)),
            ]
        )
        R_rt = quaternion_to_matrix(matrix_to_quaternion(rots))
        torch.testing.assert_close(R_rt, rots, atol=1e-7, rtol=0)

    def test_differentiable(self):
        q = _random_unit_quaternions(8).requires_grad_(True)
        quaternion_to_matrix(q).sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertTrue(torch.isfinite(q.grad).all())

        R = quaternion_to_matrix(_random_unit_quaternions(8)).requires_grad_(True)
        matrix_to_quaternion(R).sum().backward()
        self.assertIsNotNone(R.grad)
        self.assertTrue(torch.isfinite(R.grad).all())


if __name__ == "__main__":
    unittest.main()
