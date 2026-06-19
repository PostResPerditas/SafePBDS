import unittest
import torch
import numpy as np
from safepbds.utils.math_utils import (
    compute_Jw_q,
    compute_three_point_plane,
    compute_jac_of_three_point_plane_autograd,
    compute_rnplus1_embedding_of_rn_pole_chart,
    compute_rn_pole_chart_of_rnplus1_embedding,
    sample_unit_direction_in_cone_about_x_axis,
    sample_unit_direction_in_cone_about_vector,
    map_dir_about_x_to_dir_about_vector,
    mat_to_quat_autodiff,
    quat_geodesic_distance,
)
from scipy.spatial.transform import Rotation as R


class TestMathUtils(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_compute_Jw_q(self):
        q_np = np.random.rand(4)
        q_np /= np.linalg.norm(q_np)
        Jq_w_np = compute_Jw_q(q_np)
        self.assertEqual(Jq_w_np.shape, (4, 3))
        q_torch = torch.tensor(q_np)
        Jw_q_torch = compute_Jw_q(q_torch)
        self.assertEqual(Jw_q_torch.shape, (4, 3))
        np.testing.assert_allclose(Jq_w_np, Jw_q_torch.numpy(), atol=1e-6)

    def test_compute_three_point_plane(self):
        for _ in range(10):
            p1 = np.random.rand(3) - 0.5
            p2 = np.random.rand(3) - 0.5
            p3 = np.random.rand(3) - 0.5
            center, frame = compute_three_point_plane(p1, p2, p3, return_quat=False)
            np.testing.assert_allclose(center, (p1 + p2 + p3) / 3.0)
            np.testing.assert_allclose(np.dot(frame[:, 0], frame[:, 1]), 0.0, atol=1e-6)
            np.testing.assert_allclose(np.dot(frame[:, 0], frame[:, 2]), 0.0, atol=1e-6)
            np.testing.assert_allclose(np.dot(frame[:, 1], frame[:, 2]), 0.0, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(frame[:, 0]), 1.0, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(frame[:, 1]), 1.0, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(frame[:, 2]), 1.0, atol=1e-6)
            np.testing.assert_allclose(
                np.dot(frame[:, 0], p2 - p1), np.linalg.norm(p2 - p1), atol=1e-6
            )
            self.assertLess(0.0, np.dot(frame[:, 1], p3 - p1))
            flattened_quat = compute_three_point_plane(
                p1, p2, p3, return_flattened=True, return_quat=True
            )
            assert flattened_quat.shape == (7, 1)
            center_actual, quat_actual = (
                flattened_quat[:3].squeeze(),
                flattened_quat[3:].squeeze(),
            )
            np.testing.assert_allclose(center, center_actual)
            np.testing.assert_allclose(
                frame, R.from_quat(quat_actual, scalar_first=True).as_matrix()
            )
            p1_torch = torch.tensor(p1)
            p2_torch = torch.tensor(p2)
            p3_torch = torch.tensor(p3)
            flattened_torch = compute_three_point_plane(
                p1_torch, p2_torch, p3_torch, return_flattened=True
            )
            assert flattened_torch.shape == (7, 1)
            center_actual_torch, quat_actual_torch = (
                flattened_torch[:3].squeeze(),
                flattened_torch[3:].squeeze(),
            )
            np.testing.assert_allclose(center, center_actual_torch)
            np.testing.assert_allclose(
                frame, R.from_quat(quat_actual_torch, scalar_first=True).as_matrix()
            )
            center_actual_non_flattened, frame_actual_non_flattened = (
                compute_three_point_plane(
                    p1_torch,
                    p2_torch,
                    p3_torch,
                    return_flattened=False,
                    return_quat=False,
                )
            )
            np.testing.assert_allclose(center, center_actual_non_flattened)
            np.testing.assert_allclose(frame, frame_actual_non_flattened)

            flattened_np_mat = compute_three_point_plane(
                p1, p2, p3, return_flattened=True, return_quat=False
            )
            np.testing.assert_allclose(flattened_np_mat.shape, (12, 1))
            np.testing.assert_allclose(flattened_np_mat[:3].squeeze(), center)

            flattened_torch_mat = compute_three_point_plane(
                p1_torch, p2_torch, p3_torch, return_flattened=True, return_quat=False
            )
            np.testing.assert_allclose(flattened_torch_mat.shape, (12, 1))
            np.testing.assert_allclose(flattened_torch_mat[:3].squeeze(), center)

    def test_compute_jac_of_three_point_plane_autograd(self):
        for _ in range(10):
            p1 = torch.rand(3, dtype=torch.float64) - 0.5
            p2 = torch.rand(3, dtype=torch.float64) - 0.5
            p3 = torch.rand(3, dtype=torch.float64) - 0.5
            jac_autograd = compute_jac_of_three_point_plane_autograd(p1, p2, p3)
            np.testing.assert_allclose(jac_autograd.shape, (7, 9))

            jac_autograd_mat = compute_jac_of_three_point_plane_autograd(
                p1, p2, p3, return_quat=False
            )
            np.testing.assert_allclose(jac_autograd_mat.shape, (12, 9))
            np.testing.assert_allclose(
                jac_autograd_mat[:3].detach(), jac_autograd[:3].detach()
            )

    def test_mat_to_quat_autodiff(self):
        for _ in range(10):
            mat = torch.from_numpy(R.random().as_matrix())
            quat = mat_to_quat_autodiff(mat)
            quat_expected = R.from_matrix(mat.numpy()).as_quat(
                canonical=True, scalar_first=True
            )
            np.testing.assert_allclose(quat, quat_expected)
            quat_jac = torch.autograd.functional.jacobian(
                lambda mat: mat_to_quat_autodiff(mat), mat
            )
            eps = 1e-5
            for i in range(quat_jac.shape[1]):
                for j in range(quat_jac.shape[2]):
                    mat_perturbed = mat.clone()
                    mat_perturbed[i, j] += eps
                    quat_perturbed = mat_to_quat_autodiff(mat_perturbed)
                    quat_diff_1st_order = quat_jac[:, i, j] * eps
                    quat_expected = quat + quat_diff_1st_order
                    np.testing.assert_allclose(quat_perturbed, quat_expected, atol=1e-6)

    def test_compute_rnplus1_embedding_of_rn_pole_chart(self):
        for _ in range(10):
            for n in (2, 3):
                s = torch.rand(n, dtype=torch.float64)
                s /= torch.norm(s)
                phi_bar = None
                for is_north_pole in [True, False]:
                    phi_bar = compute_rnplus1_embedding_of_rn_pole_chart(
                        s, is_north_pole
                    )
                    s_hat_expected = compute_rn_pole_chart_of_rnplus1_embedding(
                        phi_bar, is_north_pole
                    )
                    np.testing.assert_allclose(s, s_hat_expected)
                jac_phi_bar_north = torch.autograd.functional.jacobian(
                    lambda s: compute_rnplus1_embedding_of_rn_pole_chart(
                        compute_rn_pole_chart_of_rnplus1_embedding(s, True), True
                    ),
                    phi_bar,
                )
                jac_phi_bar_south = torch.autograd.functional.jacobian(
                    lambda s: compute_rnplus1_embedding_of_rn_pole_chart(
                        compute_rn_pole_chart_of_rnplus1_embedding(s, False), False
                    ),
                    phi_bar,
                )
                np.testing.assert_allclose(
                    jac_phi_bar_north, jac_phi_bar_south, rtol=1e7, atol=1e-6
                )
                np.testing.assert_allclose(jac_phi_bar_north.shape, (n + 1, n + 1))

    def test_sample_unit_direction_in_cone_about_x(self):
        for _ in range(100):
            min_aperture_angle = 0.0
            max_aperture_angle = np.pi / 2.0
            num_samples = 10
            dut = sample_unit_direction_in_cone_about_x_axis(
                min_aperture_angle, max_aperture_angle, num_samples
            )
            assert dut.shape == (num_samples, 3)
            for i in range(dut.shape[0]):
                unit_direction = dut[i, :]
                np.testing.assert_allclose(np.linalg.norm(unit_direction), 1.0)
                angle = np.arccos(np.dot(unit_direction, np.array([1.0, 0.0, 0.0])))
                self.assertGreaterEqual(angle, min_aperture_angle)
                self.assertLessEqual(angle, max_aperture_angle)

    def test_sample_unit_direction_in_cone_about_vector(self):
        random_vector = np.random.rand(3)
        dut = sample_unit_direction_in_cone_about_vector(
            0.0, 0.0, random_vector, 1, return_unit_vector=False
        )
        np.testing.assert_allclose(dut.squeeze(), random_vector.squeeze())
        dut = sample_unit_direction_in_cone_about_vector(
            0.0, 0.0, random_vector, 1, return_unit_vector=True
        )
        np.testing.assert_allclose(
            np.dot(dut.squeeze(), random_vector.squeeze()),
            np.linalg.norm(dut) * np.linalg.norm(random_vector),
        )
        np.testing.assert_allclose(np.linalg.norm(dut), 1.0)

        for _ in range(100):
            min_aperture_angle = 0.0
            max_aperture_angle = np.pi / 2.0
            num_samples = 10
            random_vector = np.random.rand(3)
            dut = sample_unit_direction_in_cone_about_vector(
                min_aperture_angle,
                max_aperture_angle,
                random_vector,
                num_samples,
                return_unit_vector=False,
            )
            assert dut.shape == (num_samples, 3)
            dut_normalized = sample_unit_direction_in_cone_about_vector(
                min_aperture_angle,
                max_aperture_angle,
                random_vector,
                num_samples,
                return_unit_vector=True,
            )
            for i in range(dut.shape[0]):
                direction = dut[i, :]
                direction_normalized = dut_normalized[i, :]
                np.testing.assert_allclose(np.linalg.norm(direction_normalized), 1.0)
                np.testing.assert_allclose(
                    np.linalg.norm(direction),
                    np.linalg.norm(random_vector),
                    atol=1e-6,
                )
                angle_normalized = np.arccos(
                    np.dot(direction_normalized, random_vector)
                    / np.linalg.norm(random_vector)
                )
                self.assertGreaterEqual(angle_normalized, min_aperture_angle)
                self.assertLessEqual(angle_normalized, max_aperture_angle)
                angle = np.arccos(
                    np.dot(direction, random_vector)
                    / (np.linalg.norm(direction) * np.linalg.norm(random_vector))
                )
                self.assertGreaterEqual(angle, min_aperture_angle)
                self.assertLessEqual(angle, max_aperture_angle)
        for _ in range(10):
            min_aperture_angle = np.random.rand() * np.pi / 4
            max_aperture_angle = min_aperture_angle + np.random.rand() * np.pi / 4
            num_samples = 10
            for pm in (1.0, -1.0):
                random_vector = np.array([1.0, 0.0, 0.0]) * pm
                dut = sample_unit_direction_in_cone_about_vector(
                    min_aperture_angle, max_aperture_angle, random_vector, num_samples
                )
                assert dut.shape == (num_samples, 3)
                for i in range(dut.shape[0]):
                    direction = dut[i, :]
                    np.testing.assert_allclose(np.linalg.norm(direction), 1.0)
                    angle_normalized = np.arccos(np.dot(direction, random_vector))
                    self.assertGreaterEqual(angle_normalized, min_aperture_angle)
                    self.assertLessEqual(angle_normalized, max_aperture_angle)

    def test_map_dir_about_x_to_dir_about_vector(self):
        for _ in range(10):
            min_aperture_angle = np.random.rand() * np.pi / 4
            max_aperture_angle = min_aperture_angle + np.random.rand() * np.pi / 4
            num_samples = 10
            random_vector = np.random.rand(3)
            random_vector /= np.linalg.norm(random_vector)
            dir_about_x = sample_unit_direction_in_cone_about_x_axis(
                min_aperture_angle, max_aperture_angle, num_samples
            )
            dut = map_dir_about_x_to_dir_about_vector(
                dir_about_x,
                random_vector,
                num_samples,
                return_unit_vector=True,
            )
            np.testing.assert_allclose(dut.shape, (num_samples, 3))
            for i in range(dut.shape[0]):
                direction = dut[i, :]
                np.testing.assert_allclose(np.linalg.norm(direction), 1.0)
                angle = np.arccos(np.dot(direction, random_vector))
                self.assertGreaterEqual(angle, min_aperture_angle)
                self.assertLessEqual(angle, max_aperture_angle)
                np.testing.assert_allclose(
                    angle,
                    np.arccos(np.dot(np.array([1.0, 0.0, 0.0]), dir_about_x[i, :])),
                )

    def test_quaternion_geodesic_distance(self):
        q1 = np.array([1.0, 0.0, 0.0, 0.0])
        q2 = np.array([1.0, 0.0, 0.0, 0.0])
        distance = quat_geodesic_distance(q1, q2)
        self.assertAlmostEqual(distance, 0.0)

        q1 = np.array([1.0, 0.0, 0.0, 0.0])
        q2 = np.array([-1.0, 0.0, 0.0, 0.0])
        distance = quat_geodesic_distance(q1, q2)
        self.assertAlmostEqual(distance, 0.0)

        q1 = np.array([1.0, 0.0, 0.0, 0.0])
        q2 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        distance = quat_geodesic_distance(q1, q2)
        self.assertAlmostEqual(distance, np.pi / 2)

        q1 = np.array([1.0, 0.0, 0.0, 0.0])
        q2 = np.array([0.0, 1.0, 0.0, 0.0])
        distance = quat_geodesic_distance(q1, q2)
        self.assertAlmostEqual(distance, np.pi)

        q1 = np.array([2.0, 0.0, 0.0, 0.0])
        q2 = np.array([0.0, 2.0, 0.0, 0.0])
        distance = quat_geodesic_distance(q1, q2)
        self.assertAlmostEqual(distance, np.pi)


if __name__ == "__main__":
    unittest.main()
