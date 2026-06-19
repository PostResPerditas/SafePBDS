import unittest
import torch
from safepbds.utils.cvxplayer_utils import *
from safepbds.utils.math_utils import construct_and_solve_qp_cvxpy


class TestCvxplayerUtils(unittest.TestCase):
    def setUp(self):
        torch.random.manual_seed(0)

    def test_solve_differentiable_qp(self):
        # Define the problem dimensions
        for dim_z in range(2, 5):
            for num_constraints in range(1, 5):
                # Create random data for Q, p, G, h, r
                mat = torch.rand(dim_z, dim_z, requires_grad=True)
                Q_torch = mat.T @ mat + torch.eye(dim_z)
                p_torch = torch.rand(dim_z, requires_grad=True)
                G_torch = torch.rand(num_constraints, dim_z, requires_grad=True)
                h_torch = torch.rand(num_constraints, requires_grad=True)
                r_torch = torch.rand(1, requires_grad=True)

                # Solve the QP
                z_dut = solve_differentiable_qp(
                    Q_torch, p_torch, G_torch, h_torch, r_torch
                )
                obj_dut = compute_objective_value_from_optimal_z(
                    Q_torch, p_torch, r_torch, z_dut
                )
                # Compare with vanilla cvxpy
                obj_val, z_cvxpy = construct_and_solve_qp_cvxpy(
                    Q_torch.detach().numpy(),
                    p_torch.detach().numpy(),
                    G_torch.detach().numpy(),
                    h_torch.detach().numpy(),
                    r_torch.detach().numpy(),
                )
                # compare the solution values
                torch.testing.assert_close(
                    float(obj_dut), obj_val, atol=1e-3, rtol=1e-4
                )
                torch.testing.assert_close(
                    z_dut.detach().numpy(),
                    z_cvxpy,
                    atol=1e-3,
                    rtol=1e-4,
                    check_dtype=False,
                )

                # Check the jacobian
                Jobj_dut = torch.autograd.functional.jacobian(
                    solve_differentiable_qp_objective,
                    (Q_torch, p_torch, G_torch, h_torch, r_torch),
                    create_graph=True,
                    strict=False,
                )  # JQ is of length 5, each representing the input wrt the output
                pert_magnitude = 5e-4

                # Perturb Q
                def construct_and_compare_with_cvxpy(Q, p, G, h, r, dut):
                    exact_obj = construct_and_solve_qp_cvxpy(
                        Q.detach().numpy(),
                        p.detach().numpy(),
                        G.detach().numpy(),
                        h.detach().numpy(),
                        r.detach().numpy(),
                    )[0]
                    torch.testing.assert_close(
                        exact_obj, float(dut), atol=1e-3, rtol=1e-4
                    )

                for i in range(dim_z):
                    for j in range(i, dim_z):
                        Q_torch_test = Q_torch.detach().clone()
                        Q_torch_test[i, j] += pert_magnitude
                        Q_torch_test[j, i] += pert_magnitude
                        approx_obj = Jobj_dut[0][i, j] * pert_magnitude + obj_dut
                        construct_and_compare_with_cvxpy(
                            Q_torch, p_torch, G_torch, h_torch, r_torch, approx_obj
                        )

                # Perturb p
                for i in range(dim_z):
                    p_torch_test = p_torch.detach().clone()
                    p_torch_test[i] += pert_magnitude
                    approx_obj = Jobj_dut[1][i] * pert_magnitude + obj_dut
                    construct_and_compare_with_cvxpy(
                        Q_torch, p_torch_test, G_torch, h_torch, r_torch, approx_obj
                    )

                # Perturb G
                for i in range(num_constraints):
                    for j in range(dim_z):
                        G_torch_test = G_torch.detach().clone()
                        G_torch_test[i, j] += pert_magnitude
                        approx_obj = Jobj_dut[2][i, j] * pert_magnitude + obj_dut
                        construct_and_compare_with_cvxpy(
                            Q_torch, p_torch, G_torch, h_torch, r_torch, approx_obj
                        )

                # Perturb h
                for i in range(num_constraints):
                    h_torch_test = h_torch.detach().clone()
                    h_torch_test[i] += pert_magnitude
                    approx_obj = Jobj_dut[3][i] * pert_magnitude + obj_dut
                    construct_and_compare_with_cvxpy(
                        Q_torch, p_torch, G_torch, h_torch, r_torch, approx_obj
                    )

                # Perturb r
                r_torch_test = r_torch.detach().clone()
                r_torch_test += pert_magnitude
                approx_obj = Jobj_dut[4][0] * pert_magnitude + obj_dut
                construct_and_compare_with_cvxpy(
                    Q_torch, p_torch, G_torch, h_torch, r_torch, approx_obj
                )
                # Check the Hessian. Since obj is a scalar,
                # Hobj is a 5x5 tuple of tensors. The "5" is [Q, p, G, h, r]
                # H[u][v] is the Hessian of the objective wrt the input at index u and v
                # For example, H[0][3] will be the Hessian of the objective wrt the Q and h
                # The dimension of H[u][v] is dim(input u)xdim(input v)
                # H[0][3].shape = (dim_z, dim_z, num_constraints)
                Hobj_dut = torch.autograd.functional.hessian(
                    solve_differentiable_qp_objective,
                    (Q_torch, p_torch, G_torch, h_torch, r_torch),
                    create_graph=True,
                    strict=False,
                )
                # Only check for dimensions for now
                inputs = [Q_torch, p_torch, G_torch, h_torch, r_torch]
                for i in range(len(inputs)):
                    for j in range(len(inputs)):
                        self.assertEqual(
                            list(Hobj_dut[i][j].shape),
                            list(inputs[i].shape) + list(inputs[j].shape),
                        )


# self.assertEqual(x_sol.shape, (n,))

# # Check the gradient computation
# loss = x_sol.sum()
# loss.backward()

# # Check if gradients are computed
# self.assertIsNotNone(Q_torch.grad)
# self.assertIsNotNone(p_torch.grad)
# self.assertIsNotNone(G_torch.grad)
# self.assertIsNotNone(h_torch.grad)
# self.assertIsNotNone(r_torch.grad)


if __name__ == "__main__":
    unittest.main()
