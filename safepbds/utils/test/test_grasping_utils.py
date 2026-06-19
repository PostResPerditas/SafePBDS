import unittest
import numpy as np
from safepbds.utils.grasping_utils import min_weight_lp
from safepbds.utils.grasping_utils import *


def _compute_lstar_from_p_W_and_normals(num_fingers, contact_type, gamma, grasp_matrix):
    F = compute_primitive_forces_Fc(4, 0.5, contact_type, gamma, num_fingers)
    W = grasp_matrix @ F
    return compute_lstar_from_W_cvxpy(torch.tensor(W)).detach().cpu().numpy()


class TestGraspingUtils(unittest.TestCase):
    def setUp(self) -> None:
        # We assume the object is placed at the origin for now

        # Two finger grasp whose wrench exactly contains the origin
        self.ps_2fingers = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        self.normals_2fingers = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        self.gOc_2fingers = compute_gOCs(self.ps_2fingers, self.normals_2fingers)

        # Two finger grasp whose wrench does not contain the origin
        self.ps_2fingers_misaligned = np.array([[1.0, 1.0, 0], [-1.0, 0, 0]])
        self.normals_2fingers_misaligned = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        self.gOc_2fingers_misaligned = compute_gOCs(
            self.ps_2fingers_misaligned, self.normals_2fingers_misaligned
        )

        # Three finger grasp
        self.ps_3fingers = np.array([[1.0, 0.2, 0], [1.0, -0.2, 0], [-1.0, 0.0, 0]])
        self.normals_3fingers = np.array([[-1.0, 0, 0], [-1.0, 0, 0], [1.0, 0.0, 0]])
        self.gOc_3fingers = compute_gOCs(self.ps_3fingers, self.normals_3fingers)

        # Grasp matrices
        self.G_2fingers_hard = compute_grasp_map_G(
            self.gOc_2fingers, model="hard"
        )  # 6x(2x3) = 6x6
        self.G_3fingers_hard = compute_grasp_map_G(
            self.gOc_3fingers, model="hard"
        )  # 6x(3x3) = 6x9
        self.G_2fingers_soft = compute_grasp_map_G(
            self.gOc_2fingers, model="soft"
        )  # 6x(2x4) = 6x8
        self.G_3fingers_soft = compute_grasp_map_G(
            self.gOc_3fingers, model="soft"
        )  # 6x(3x4) = 6x12
        # Two finger grasp whose wrench does not contain the origin
        self.G_2fingers_misaligned_soft = compute_grasp_map_G(
            self.gOc_2fingers_misaligned, model="soft"
        )

    def test_compute_gOCs(self):
        self.assertEqual(self.gOc_2fingers.shape, (2, 4, 4))
        self.assertEqual(self.gOc_3fingers.shape, (3, 4, 4))
        self.assertEqual(self.gOc_2fingers_misaligned.shape, (2, 4, 4))

    def test_compute_jacobians_of_gOCs(self):
        for ps, normals in [
            (self.ps_2fingers, self.normals_2fingers),
            (self.ps_3fingers, self.normals_3fingers),
        ]:
            num_fingers = ps.shape[0]
            jac_ps, jac_normals = compute_jacobians_of_gOCs(ps, normals)
            self.assertEqual(jac_ps.shape, (num_fingers, 4, 4, num_fingers, 3))
            self.assertEqual(jac_normals.shape, (num_fingers, 4, 4, num_fingers, 3))
            # Test the numerical differences for jac_ps
            gOc_original = compute_gOCs(ps, normals)
            epsilon = 1e-4
            for i in range(ps.shape[0]):
                for j in range(ps.shape[1]):
                    ps_pert = ps.copy()
                    ps_pert[i, j] += epsilon
                    gOc_pert = compute_gOCs(ps_pert, normals)
                    diff_actual = gOc_pert - gOc_original
                    diff_approx = jac_ps[:, :, :, i, j] * epsilon
                    np.testing.assert_allclose(
                        diff_actual, diff_approx, atol=1e-6, rtol=1e-5
                    )
            # Test the numerical differences for jac_normals
            for i in range(normals.shape[0]):
                for j in range(normals.shape[1]):
                    normals_pert = normals.copy()
                    normals_pert[i, j] += epsilon
                    gOc_pert = compute_gOCs(ps, normals_pert)
                    diff_actual = gOc_pert - gOc_original
                    diff_approx = jac_normals[:, :, :, i, j] * epsilon
                    np.testing.assert_allclose(
                        diff_actual, diff_approx, atol=1e-6, rtol=1e-5
                    )

    def test_compute_gOCs_autodiff(self):
        for ps, normals in [
            (self.ps_2fingers, self.normals_2fingers),
            (self.ps_3fingers, self.normals_3fingers),
        ]:
            ps_tensor = torch.tensor(ps, dtype=torch.float64, requires_grad=True)
            normals_tensor = torch.tensor(
                normals, dtype=torch.float64, requires_grad=True
            )
            jac_ps_expected, jac_normals_expected = compute_jacobians_of_gOCs(
                ps, normals
            )
            jac_ps_dut, jac_normals_dut = torch.autograd.functional.jacobian(
                compute_gOCs_autodiff, (ps_tensor, normals_tensor)
            )
            np.testing.assert_allclose(
                jac_ps_dut.detach().cpu().numpy(), jac_ps_expected
            )
            np.testing.assert_allclose(
                jac_normals_dut.detach().cpu().numpy(), jac_normals_expected
            )

    def test_compute_grasp_map_G(self):
        # Hard contacts
        self.assertEqual(self.G_2fingers_hard.shape, (6, 6))
        self.assertEqual(self.G_3fingers_hard.shape, (6, 9))

        # Soft contacts
        # Two finger example
        self.assertEqual(self.G_2fingers_soft.shape, (6, 8))
        self.assertEqual(self.G_3fingers_soft.shape, (6, 12))

    def test_compute_jacobian_of_grasp_map_G(self):
        for g_OCs, model in [
            (self.gOc_2fingers, "hard"),
            (self.gOc_3fingers, "hard"),
            (self.gOc_2fingers, "soft"),
            (self.gOc_3fingers, "soft"),
        ]:
            jac_g_OCs = compute_jacobian_of_grasp_map_G(g_OCs, model)
            self.assertEqual(
                jac_g_OCs.shape,
                (
                    6,
                    g_OCs.shape[0] * (3 if model == "hard" else 4),
                    g_OCs.shape[0],
                    4,
                    4,
                ),
            )
            # Test the numerical differences
            G_original = compute_grasp_map_G(g_OCs, model)
            epsilon = 1e-4
            for i in range(g_OCs.shape[0]):
                for j in range(g_OCs.shape[1]):
                    for k in range(g_OCs.shape[2]):
                        g_OCs_pert = g_OCs.copy()
                        g_OCs_pert[i, j, k] += epsilon
                        G_pert = compute_grasp_map_G(g_OCs_pert, model)
                        diff_actual = G_pert - G_original
                        diff_approx = jac_g_OCs[:, :, i, j, k] * epsilon
                        np.testing.assert_allclose(
                            diff_actual, diff_approx, atol=1e-6, rtol=1e-5
                        )

    def test_compute_jacobian_of_grasp_map_G_autodiff(self):
        for g_OCs in [
            self.gOc_2fingers,
            self.gOc_3fingers,
        ]:
            g_OCs_torch = torch.tensor(g_OCs, dtype=torch.float64, requires_grad=True)
            for model in ["hard", "soft"]:
                # Hard contact
                jac_g_OCs_dut = torch.autograd.functional.jacobian(
                    lambda g: compute_grasp_map_G_autodiff(g, model),
                    g_OCs_torch,
                )
                jac_g_OCs_expected = compute_jacobian_of_grasp_map_G(g_OCs, model=model)
                np.testing.assert_allclose(
                    jac_g_OCs_dut.detach().cpu().numpy(), jac_g_OCs_expected
                )

    def test_min_weight_lp_fns(self):
        # self.W = self.G @ np.kron(np.eye(self.nc), self.F)
        F2_hard = compute_primitive_forces_Fc(4, 0.5, "hard", num_fingers=2)
        F3_hard = compute_primitive_forces_Fc(4, 0.5, "hard", num_fingers=3)
        F2_soft = compute_primitive_forces_Fc(4, 0.5, "soft", gamma=0.1, num_fingers=2)
        F3_soft = compute_primitive_forces_Fc(4, 0.5, "soft", gamma=0.1, num_fingers=3)

        W2_hard = self.G_2fingers_hard @ F2_hard
        W2_soft = self.G_2fingers_soft @ F2_soft
        W3_hard = self.G_3fingers_hard @ F3_hard
        W3_soft = self.G_3fingers_soft @ F3_soft
        W2_misaligned = self.G_2fingers_misaligned_soft @ F2_soft

        with self.assertRaises(AssertionError):
            # This W does not contain 7 affinely independent columns
            min_weight_lp(W2_hard)[0][-1]

        lstar_2fingers_soft = min_weight_lp(W2_soft)[0][-1]
        lstar_2fingers_misaligned = min_weight_lp(W2_misaligned)[0][-1]
        lstar_3fingers_hard = min_weight_lp(W3_hard)[0][-1]
        lstar_3fingers_soft = min_weight_lp(W3_soft)[0][-1]
        # All l* are multiplied with the grasp matrix shape
        # Soft 2 fingers should reach force closure
        self.assertGreater(lstar_2fingers_soft, 0.0)
        # Misaligned 2 fingers should not reach force closure
        self.assertLess(lstar_2fingers_misaligned, 0.0)
        # Hard 3 fingers should be less robust than soft 3 fingers
        self.assertGreater(
            lstar_3fingers_soft * F3_soft.shape[1],
            lstar_3fingers_hard * F3_hard.shape[1],
        )
        # All 3 fingers should achieve force closure
        self.assertGreater(lstar_3fingers_hard, 0.0)

        # Solve everything with CVXPY
        lstar_2fingers_soft_cvxpy = (
            compute_lstar_from_W_cvxpy(torch.tensor(W2_soft)).detach().cpu().numpy()
        )
        lstar_2fingers_misaligned_cvxpy = (
            compute_lstar_from_W_cvxpy(torch.tensor(W2_misaligned))
            .detach()
            .cpu()
            .numpy()
        )
        lstar_3fingers_hard_cvxpy = (
            compute_lstar_from_W_cvxpy(torch.tensor(W3_hard)).detach().cpu().numpy()
        )
        lstar_3fingers_soft_cvxpy = (
            compute_lstar_from_W_cvxpy(torch.tensor(W3_soft)).detach().cpu().numpy()
        )

        self.assertAlmostEqual(lstar_2fingers_soft, lstar_2fingers_soft_cvxpy, places=4)
        self.assertAlmostEqual(
            lstar_2fingers_misaligned, lstar_2fingers_misaligned_cvxpy, places=4
        )
        self.assertAlmostEqual(lstar_3fingers_hard, lstar_3fingers_hard_cvxpy, places=4)
        self.assertAlmostEqual(lstar_3fingers_soft, lstar_3fingers_soft_cvxpy, places=4)

        lstar_1step = compute_lstar_from_p_W_and_normals(
            self.ps_3fingers, self.normals_3fingers, "soft", 4, 0.5, 0.1
        )
        self.assertAlmostEqual(lstar_1step, lstar_3fingers_soft_cvxpy, places=4)

    def test_min_weight_gradient(self):
        # For this exactly-symmetric grasp, l* sits at a non-smooth peak along
        # 5 of the 6 wrench rows: it decreases for both +eps and -eps, so the
        # autograd derivative is the (two-sided) Clarke derivative, which is 0
        # in those directions. Validate against a CENTRAL difference with a
        # tight solver -- a one-sided difference would only see the downhill
        # side of the peak and spuriously disagree.
        solver_args = {"eps": 1e-9}

        def lstar(W):
            return compute_lstar_from_W_cvxpy(W, solver_args=solver_args)

        F3_hard = compute_primitive_forces_Fc(4, 0.5, "hard", num_fingers=3)
        W = torch.tensor(self.G_3fingers_hard @ F3_hard)
        Jlstar = torch.autograd.functional.jacobian(
            lstar, W, create_graph=True, strict=False
        )
        eps = 1e-4
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                W_plus = W.clone()
                W_plus[i, j] += eps
                W_minus = W.clone()
                W_minus[i, j] -= eps
                # Compare the raw analytic slope against the central-difference
                # slope (not the eps-scaled increment): the smooth row's ~9e-3
                # gradient then sits well above atol, so a wrong Jacobian is
                # actually caught.  atol clears the ~4e-5 central-difference
                # kink residual at this symmetric vertex.
                central_slope = (lstar(W_plus) - lstar(W_minus)) / (2.0 * eps)
                torch.testing.assert_close(
                    central_slope, Jlstar[i, j], atol=1e-4, rtol=1e-2
                )

    def test_compute_lstar_from_p_W_and_normals(self):
        for model, G in [
            ("hard", self.G_3fingers_hard),
            ("soft", self.G_3fingers_soft),
        ]:
            # Numpy version
            lstar_expected = _compute_lstar_from_p_W_and_normals(3, model, 0.1, G)
            lstar_actual = compute_lstar_from_p_W_and_normals(
                self.ps_3fingers, self.normals_3fingers, model, 4, 0.5, 0.1
            )
            self.assertAlmostEqual(lstar_expected, lstar_actual, places=6)

            # Torch autodiff version
            ps_3fingers_torch = torch.tensor(self.ps_3fingers)
            normals_3fingers_torch = torch.tensor(self.normals_3fingers)
            lstar_actual_torch = compute_lstar_from_p_W_and_normals(
                ps_3fingers_torch, normals_3fingers_torch, model, 4, 0.5, 0.1
            )
            # Check the gradient
            eps = 1e-3
            Jps_lstar = torch.autograd.functional.jacobian(
                lambda ps: compute_lstar_from_p_W_and_normals(
                    ps, normals_3fingers_torch, model, 4, 0.5, 0.1
                ),
                ps_3fingers_torch,
                create_graph=True,
                strict=False,
            )
            Jnormals_lstar = torch.autograd.functional.jacobian(
                lambda normals: compute_lstar_from_p_W_and_normals(
                    ps_3fingers_torch, normals, model, 4, 0.5, 0.1
                ),
                normals_3fingers_torch,
                create_graph=True,
                strict=False,
            )
            # Numerical check for ps
            for i in range(ps_3fingers_torch.shape[0]):
                for j in range(ps_3fingers_torch.shape[1]):
                    ps_3fingers_torch_pert = ps_3fingers_torch.clone()
                    ps_3fingers_torch_pert[i, j] += eps
                    lstar_actual_torch_pert = compute_lstar_from_p_W_and_normals(
                        ps_3fingers_torch_pert,
                        normals_3fingers_torch,
                        model,
                        4,
                        0.5,
                        0.1,
                    )
                    diff_actual = lstar_actual_torch_pert - lstar_actual_torch
                    diff_approx = Jps_lstar[i, j] * eps
                    torch.testing.assert_close(
                        diff_actual, diff_approx, atol=1e-4, rtol=1e-4
                    )
            # Numerical check for normals
            for i in range(normals_3fingers_torch.shape[0]):
                for j in range(normals_3fingers_torch.shape[1]):
                    normals_3fingers_torch_pert = normals_3fingers_torch.clone()
                    normals_3fingers_torch_pert[i, j] += eps
                    for fi in range(normals_3fingers_torch_pert.shape[0]):
                        normals_3fingers_torch_pert[fi] /= torch.linalg.norm(
                            normals_3fingers_torch_pert[fi]
                        )
                    lstar_actual_torch_pert = compute_lstar_from_p_W_and_normals(
                        ps_3fingers_torch,
                        normals_3fingers_torch_pert,
                        model,
                        4,
                        0.5,
                        0.1,
                    )
                    diff_actual = lstar_actual_torch_pert - lstar_actual_torch
                    diff_approx = torch.sum(
                        Jnormals_lstar
                        * (normals_3fingers_torch_pert - normals_3fingers_torch)
                    )
                    torch.testing.assert_close(
                        diff_actual, diff_approx, atol=1e-4, rtol=1e-4
                    )

    def test_compute_contact_wrenches_from_p_W_and_normals(self):
        for model, G in [
            ("hard", self.G_3fingers_hard),
        ]:
            # Numpy version
            lstar_expected = _compute_lstar_from_p_W_and_normals(3, model, 0.1, G)
            lstar_actual = compute_lstar_from_p_W_and_normals(
                self.ps_3fingers, self.normals_3fingers, model, 4, 0.5, 0.1
            )
            optimal_contact_forces = compute_contact_wrenches_from_p_W_and_normals(
                self.ps_3fingers, self.normals_3fingers, model, 4, 0.5, 0.1
            )
            # Tolerance tracks the QP solver's eps (1e-6); the wrench-balance
            # residual can sit an order of magnitude above it.
            np.testing.assert_allclose(
                np.sum(optimal_contact_forces, axis=0),
                np.zeros(6),
                atol=1e-5,
                rtol=1e-5,
            )
            disturbance_wrench = np.array([0.1, 0.1, 0.1, 0.0, 0, 0])
            optimal_contact_forces_disturbed = (
                compute_contact_wrenches_from_p_W_and_normals(
                    self.ps_3fingers,
                    self.normals_3fingers,
                    model,
                    4,
                    0.5,
                    0.1,
                    net_external_wrench=disturbance_wrench,
                )
            )
            np.testing.assert_allclose(
                np.sum(optimal_contact_forces_disturbed, axis=0) - disturbance_wrench,
                np.zeros(6),
                atol=1e-5,
                rtol=1e-5,
            )

            self.assertAlmostEqual(lstar_expected, lstar_actual, places=6)


if __name__ == "__main__":
    unittest.main()
