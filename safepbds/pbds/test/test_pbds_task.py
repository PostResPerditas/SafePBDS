import unittest
import torch
import cvxpy as cp
import numpy as np
from safepbds.pbds.pbds_task import *
from safepbds.utils.sim_stack import YCB_SUBMODULE_AVAILABLE, YCB_SUBMODULE_REASON


class DummyManifoldType(enum.Enum):
    """
    Common manifold types for the PBDS computation tree
    """

    SIGMA_SPACE = "sigma_space"


class TestNonAutogradInternalNodeTask(unittest.TestCase):
    def setUp(self):
        # Dummy functions

        def f(sigma):
            sigma = (
                torch.tensor(sigma) if not isinstance(sigma, torch.Tensor) else sigma
            )
            return torch.stack(
                [sigma[0] ** 2, sigma[1] ** 2, sigma[0] ** 2 + sigma[1] ** 2]
            ).view(-1)

        def nonautograd_Jf(sigma):
            sigma = sigma.reshape(-1)
            return np.array(
                [[2 * sigma[0], 0], [0, 2 * sigma[1]], [2 * sigma[0], 2 * sigma[1]]]
            )

        self.nonautograd_Jf = nonautograd_Jf
        self.compute_f = f
        self.task = InternalNodeTask(
            DummyManifoldType.SIGMA_SPACE,
            DummyManifoldType.SIGMA_SPACE,
            f,
            nonautograd_Jf,
        )

    def test_compute_Jf(self):
        for _ in range(10):
            for sigma in [torch.rand((2, 1)), torch.rand(2)]:
                # Compute the autograd version
                Jf_expected = torch.autograd.functional.jacobian(
                    self.compute_f,
                    sigma,
                    create_graph=True,
                    strict=False,
                )
                Jf_dut = torch.autograd.functional.jacobian(
                    self.task.compute_f,
                    sigma,
                    create_graph=True,
                    strict=False,
                )
                # Check the gradient dimension
                Jf_function_dut = self.task.compute_Jf(sigma)
                torch.testing.assert_close(Jf_expected, Jf_dut)
                torch.testing.assert_close(Jf_expected.view(3, 2), Jf_function_dut)
                Jf_expected_nonautograd = self.nonautograd_Jf(sigma)
                np.testing.assert_allclose(Jf_function_dut, Jf_expected_nonautograd)


class TestInternalNodeTask(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

        def compute_tree_xi_loop(Jf, sum_xic):
            xi = torch.zeros((Jf.shape[1], Jf.shape[1], Jf.shape[1]))  # k,h,l
            # Jf.shape[1] = sigma.shape[0]
            for k in range(Jf.shape[1]):
                for h in range(Jf.shape[1]):
                    for l in range(Jf.shape[1]):
                        for q in range(Jf.shape[0]):
                            for s in range(Jf.shape[0]):
                                for r in range(Jf.shape[0]):
                                    xi[k, h, l] += (
                                        Jf[q, k]
                                        * Jf[s, h]
                                        * sum_xic[q, s, r]
                                        * Jf[r, l]
                                    )
            return xi

        self.compute_tree_xi_loop = compute_tree_xi_loop

    def test_compute_tree_xi(self):
        # See if the nontrivial implementation matches the for loops
        for n in range(3, 6):
            for m in range(4, 8):
                test_Jf = torch.rand((n, m))  # nxm
                test_sum_xic = torch.rand((n, n, n))  # nxnxn
                expected = self.compute_tree_xi_loop(test_Jf, test_sum_xic)
                dut = InternalNodeTask._compute_tree_xi(test_Jf, test_sum_xic)
                torch.testing.assert_close(dut, expected)


class TestPBDSTask(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

        def compute_tree_xi_loop(Jf, christoffel_symbols, w):
            xi = torch.zeros((Jf.shape[1], Jf.shape[1], Jf.shape[1]))
            for q in range(Jf.shape[1]):
                for s in range(Jf.shape[1]):
                    for r in range(Jf.shape[1]):
                        for tau in range(Jf.shape[0]):
                            for eta in range(christoffel_symbols.shape[0]):
                                for alpha in range(christoffel_symbols.shape[1]):
                                    for beta in range(christoffel_symbols.shape[2]):
                                        xi[q, s, r] += (
                                            Jf[tau, q]
                                            * w[tau, eta]
                                            * Jf[alpha, s]
                                            * christoffel_symbols[eta, alpha, beta]
                                            * Jf[beta, r]
                                        )
            return xi

        self.compute_tree_xi_loop = compute_tree_xi_loop

    def test_compute_tree_xi(self):
        for n in range(3, 6):
            for m in range(4, 8):
                test_Jf = torch.rand((n, m))  # nxm
                test_christoffel_symbol = torch.rand((n, n, n))  # nxnxn
                test_w = torch.rand((n, n))  # nxm
                expected = self.compute_tree_xi_loop(
                    test_Jf, test_christoffel_symbol, test_w
                )
                dut = PBDSTask._compute_tree_xi(
                    test_Jf, test_christoffel_symbol, test_w
                )
                torch.testing.assert_close(dut, expected)

    def test_construct_Gamma(self):
        for n in range(2, 6):
            Jg = torch.rand(n, n, n)
            g_inv = torch.rand(n, n)
            Gamma = PBDSTask._construct_Gamma(Jg, g_inv)
            Gamma_expected = torch.zeros((n, n, n))
            for k in range(Gamma.shape[0]):
                for i in range(Gamma.shape[1]):
                    for j in range(Gamma.shape[2]):
                        for l in range(n):
                            Gamma_expected[k, i, j] += (
                                0.5
                                * g_inv[k, l]
                                * (Jg[l, i, j] + Jg[l, j, i] - Jg[i, j, l])
                            ).squeeze()
            torch.testing.assert_close(Gamma, Gamma_expected)


class DoubleIntegratorManifoldType(enum.Enum):
    """
    Common manifold types for the PBDS computation tree
    """

    SIGMA_SPACE = "sigma_space"


def double_integrator_dynamics(sigma, dot_sigma, ddot_sigma, dt=1.0 / 240):
    """
    2D forward euler integrator
    """
    return (
        (
            torch.squeeze(sigma)
            + torch.squeeze(dot_sigma) * dt
            + 0.5 * dt**2 * torch.squeeze(ddot_sigma)
        ).detach(),
        (torch.squeeze(dot_sigma) + torch.squeeze(ddot_sigma) * dt).detach(),
    )


double_integrator_internal_manifold_info = {}
double_integrator_internal_manifold_info[DoubleIntegratorManifoldType.SIGMA_SPACE] = {
    "parent_manifold": None,
    "f": lambda x: x,
    "Jf": lambda x: np.eye(x.shape[0]),
}


class TestPBDS(unittest.TestCase):
    def setUp(self):
        target = torch.tensor([0, -1.5])

        def f_attractor(sigma):
            return torch.atleast_1d(torch.norm(sigma - target))

        task_weights = [0.2, 1.0, 1.0, 1.0]
        self.action_task_list = [
            ActionTask(
                f_attractor,
                name="ActionTask",
                parent_manifold=DoubleIntegratorManifoldType.SIGMA_SPACE,
                w_function=lambda x, dot_x: torch.tensor([[1.0]]).type(x.dtype),
                n=1,
            ),
        ]
        self.task_list = [
            AttractorPBDSTask(
                f_attractor,
                name="AttractorPBDSTask",
                parent_manifold=DoubleIntegratorManifoldType.SIGMA_SPACE,
                w_scale=task_weights[2],
            ),
            DampingPBDSTask(
                lambda x: torch.atleast_1d(x),
                name="DampingPBDSTask",
                parent_manifold=DoubleIntegratorManifoldType.SIGMA_SPACE,
                w_scale=task_weights[3],
                damping_factor=0.9,
            ),
        ]

        self.pbds_system = PBDS(
            self.task_list,
            internal_manifold_info=double_integrator_internal_manifold_info,
        )
        self.pbds_system_with_actions = PBDS(
            self.task_list,
            internal_manifold_info=double_integrator_internal_manifold_info,
            action_tasks_list=self.action_task_list,
        )

    def test_compute_ddot_sigma_via_qp(self):
        for i in range(10):
            sigma = torch.rand(2)
            dot_sigma = torch.rand(2)
            ddot_sigma = self.pbds_system.compute_ddot_sigma_via_qp(sigma, dot_sigma)
            self.assertEqual(ddot_sigma.shape, (2, 1))

    def test_compute_ddot_sigma_via_qp_with_custom_w(self):
        for _ in range(10):
            sigma = torch.rand(2)
            dot_sigma = torch.rand(2)
            w_dict = {
                "AttractorPBDSTask": torch.tensor([[100.0]]).type(sigma.dtype),
            }
            ddot_sigma = self.pbds_system.compute_ddot_sigma_via_qp(sigma, dot_sigma)
            ddot_sigma_custom_w = self.pbds_system.compute_ddot_sigma_via_qp(
                sigma, dot_sigma, w_dict=w_dict
            )
            self.assertFalse(torch.allclose(ddot_sigma, ddot_sigma_custom_w))
            # Set as zero w
            w_dict = {
                "AttractorPBDSTask": torch.tensor([[0.0]]).type(sigma.dtype),
            }
            ddot_sigma_zero_w = self.pbds_system.compute_ddot_sigma_via_qp(
                sigma, dot_sigma, w_dict=w_dict
            )
            self.assertFalse(torch.allclose(ddot_sigma_zero_w, ddot_sigma))
            # Use a negative w for default weights
            w_dict = {
                "AttractorPBDSTask": torch.tensor([[-1.0]]).type(sigma.dtype),
            }
            ddot_sigma_negative_w = self.pbds_system.compute_ddot_sigma_via_qp(
                sigma, dot_sigma, w_dict=w_dict
            )
            self.assertTrue(torch.allclose(ddot_sigma_negative_w, ddot_sigma))

    def test_compute_ddot_sigma_via_qp_with_actions(self):
        for _ in range(10):
            # First compute
            sigma = torch.rand(2)
            dot_sigma = torch.rand(2)
            ddot_sigma_no_action = self.pbds_system.compute_ddot_sigma_via_qp(
                sigma, dot_sigma
            )
            ddot_sigma_autonomous = (
                self.pbds_system_with_actions.compute_ddot_sigma_via_qp(
                    sigma, dot_sigma
                )
            )
            torch.testing.assert_close(ddot_sigma_no_action, ddot_sigma_autonomous)
            # Apply the action
            actions_dict = {
                "ActionTask": lambda x, dot_x, **kwargs: torch.rand((1, 1)).type(
                    sigma.dtype
                ),
            }
            ddot_sigma_autonomous_with_action = (
                self.pbds_system_with_actions.compute_ddot_sigma_via_qp(
                    sigma, dot_sigma, actions_dict=actions_dict
                )
            )
            self.assertFalse(
                torch.allclose(ddot_sigma_autonomous_with_action, ddot_sigma_autonomous)
            )
            # Change with custom w
            w_dict = {
                "ActionTask": torch.tensor([[100.0]]).type(sigma.dtype),
            }
            ddot_sigma_autonomous_with_action_custom_w = (
                self.pbds_system_with_actions.compute_ddot_sigma_via_qp(
                    sigma, dot_sigma, actions_dict=actions_dict, w_dict=w_dict
                )
            )
            self.assertFalse(
                torch.allclose(
                    ddot_sigma_autonomous_with_action_custom_w,
                    ddot_sigma_autonomous_with_action,
                )
            )

    def test_get_all_manifold_quantities(self):
        sigma = torch.rand(2)
        dot_sigma = torch.rand(2)
        _ = self.pbds_system.construct_autonomous_ddot_sigma_qp(sigma, dot_sigma)
        # Query using memoization
        tasks_x, tasks_dot_x = self.pbds_system.get_tasks_x_dot_x(sigma, dot_sigma)
        # Check that all tasks are included in the return values
        task_name_dims_dict = self.pbds_system.get_non_action_task_names_and_dims()
        for task_name in task_name_dims_dict.keys():
            self.assertIn(task_name, tasks_x)
            self.assertIn(task_name, tasks_dot_x)
            self.assertEqual(
                tasks_x[task_name].shape, (task_name_dims_dict[task_name], 1)
            )
            self.assertEqual(
                tasks_dot_x[task_name].shape, (task_name_dims_dict[task_name], 1)
            )
        # Compute new quantities
        sigma = torch.rand(2)
        dot_sigma = torch.rand(2)
        tasks_x_new, tasks_dot_x_new = self.pbds_system.get_tasks_x_dot_x(
            sigma, dot_sigma
        )
        for task_name in task_name_dims_dict.keys():
            self.assertIn(task_name, tasks_x_new)
            self.assertIn(task_name, tasks_dot_x_new)
            self.assertEqual(
                tasks_x_new[task_name].shape, (task_name_dims_dict[task_name], 1)
            )
            self.assertEqual(
                tasks_dot_x_new[task_name].shape, (task_name_dims_dict[task_name], 1)
            )
            self.assertFalse(np.allclose(tasks_x[task_name], tasks_x_new[task_name]))
            self.assertFalse(
                np.allclose(tasks_dot_x[task_name], tasks_dot_x_new[task_name])
            )


class TestQPDirectConsistency(unittest.TestCase):
    """
    Test that the unconstrained QP solve matches the closed-form (direct) PBDS solve.

    Uses the S^2 double integrator system which has an intermediate EMBEDDING_SPACE
    manifold (chart_to_emb). This exercises the dot_Jf_parent drift term in the QP
    construction that is absent when tasks live directly on SIGMA_SPACE.
    """

    DTYPE = torch.float64
    DT = 0.01
    # Tolerance for QP vs Direct at a single point (should be near machine epsilon)
    SINGLE_POINT_TOL = 1e-6
    # Tolerance for trajectory divergence across charts over N steps
    CHART_INVARIANCE_TOL = 1e-2
    N_TRAJECTORY_STEPS = 30

    def _create_system_and_pbds(self, chart_type):
        from safepbds.systems.sphere_double_integrator import (
            S2DoubleIntegrator,
            S2ManifoldType,
        )

        system = S2DoubleIntegrator(dt=self.DT, chart_type=chart_type, dtype=self.DTYPE)

        goal_emb = torch.tensor([0.0, -1.0, -0.3], dtype=self.DTYPE)
        goal_emb = goal_emb / torch.norm(goal_emb)

        def f_distance(x):
            return torch.norm(x.flatten() - goal_emb).view(1)

        attractor = AttractorPBDSTask(
            f=f_distance,
            name="DistanceAttractor",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
        )

        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="EmbeddingDamping",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )

        pbds = PBDS(
            tasks_list=[attractor, damping],
            internal_manifold_info=system.get_internal_manifold_info(),
        )
        return system, pbds

    def _get_test_states(self):
        """Return a list of (x_emb, v_emb) test states on S^2."""
        states = [
            # Near equator
            (
                torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE),
                torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE),
            ),
            # Near south pole region
            (
                torch.tensor([0.3, 0.2, -0.8], dtype=self.DTYPE),
                torch.tensor([0.1, -0.1, 0.0], dtype=self.DTYPE),
            ),
            # Near north pole region
            (
                torch.tensor([-0.2, 0.3, 0.9], dtype=self.DTYPE),
                torch.tensor([-0.1, 0.2, 0.0], dtype=self.DTYPE),
            ),
            # At rest
            (
                torch.tensor([1.0, 0.0, 0.0], dtype=self.DTYPE),
                torch.tensor([0.0, 0.0, 0.0], dtype=self.DTYPE),
            ),
        ]
        # Normalize positions to sphere and project velocities to tangent plane
        result = []
        for x, v in states:
            x = x / torch.norm(x)
            v = v - torch.dot(v, x) * x
            result.append((x, v))
        return result

    def _qp_solve(self, pbds, sigma, dot_sigma):
        """Solve the unconstrained QP and return ddot_sigma as torch tensor."""
        pbds.clear_cache()
        var, cost, constraints, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma, dot_sigma
        )
        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var.value, "QP solver returned None")
        return torch.from_numpy(var.value.flatten()).to(self.DTYPE)

    def test_qp_matches_direct_solve_single_point(self):
        """QP and direct solve should agree to near machine precision at each state."""
        from safepbds.systems.sphere_double_integrator import ChartType

        for chart_type in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            for x_emb, v_emb in self._get_test_states():
                system, pbds = self._create_system_and_pbds(chart_type)
                sigma, dot_sigma = system.emb_to_chart_differential(x_emb, v_emb)

                ddot_direct = (
                    pbds.compute_ddot_sigma(sigma, dot_sigma).detach().flatten()
                )
                ddot_qp = self._qp_solve(pbds, sigma, dot_sigma)

                diff = torch.norm(ddot_direct - ddot_qp).item()
                self.assertLess(
                    diff,
                    self.SINGLE_POINT_TOL,
                    f"QP vs Direct mismatch: {diff:.2e} "
                    f"(chart={chart_type.name}, x_emb={x_emb.tolist()})",
                )

    def test_qp_matches_direct_solve_trajectory(self):
        """Over a multi-step trajectory, QP and direct trajectories should stay close."""
        from safepbds.systems.sphere_double_integrator import ChartType

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        for chart_type in [ChartType.STEREO_NORTH, ChartType.STEREO_SOUTH]:
            system_d, pbds_d = self._create_system_and_pbds(chart_type)
            system_q, pbds_q = self._create_system_and_pbds(chart_type)

            sigma_d, dot_sigma_d = system_d.emb_to_chart_differential(x_emb, v_emb)
            sigma_q, dot_sigma_q = system_q.emb_to_chart_differential(x_emb, v_emb)

            max_diff = 0.0
            for _ in range(self.N_TRAJECTORY_STEPS):
                x_d = system_d._chart_to_emb(sigma_d).detach()
                x_q = system_q._chart_to_emb(sigma_q).detach()
                max_diff = max(max_diff, torch.norm(x_d - x_q).item())

                ddot_d = (
                    pbds_d.compute_ddot_sigma(sigma_d, dot_sigma_d).detach().flatten()
                )
                ddot_q = self._qp_solve(pbds_q, sigma_q, dot_sigma_q)

                dot_sigma_d = dot_sigma_d + ddot_d * self.DT
                sigma_d = sigma_d + dot_sigma_d * self.DT
                dot_sigma_q = dot_sigma_q + ddot_q * self.DT
                sigma_q = sigma_q + dot_sigma_q * self.DT

            self.assertLess(
                max_diff,
                self.SINGLE_POINT_TOL,
                f"QP vs Direct trajectory diverged: {max_diff:.2e} "
                f"(chart={chart_type.name})",
            )

    def test_qp_chart_invariance(self):
        """QP trajectories in North vs South chart should match in embedding space."""
        from safepbds.systems.sphere_double_integrator import ChartType

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        trajectories = {}
        for chart_name, chart_type in [
            ("North", ChartType.STEREO_NORTH),
            ("South", ChartType.STEREO_SOUTH),
        ]:
            system, pbds = self._create_system_and_pbds(chart_type)
            sigma, dot_sigma = system.emb_to_chart_differential(x_emb, v_emb)

            positions = []
            for _ in range(self.N_TRAJECTORY_STEPS):
                positions.append(system._chart_to_emb(sigma).detach().numpy())
                ddot = self._qp_solve(pbds, sigma, dot_sigma)
                dot_sigma = dot_sigma + ddot * self.DT
                sigma = sigma + dot_sigma * self.DT

            trajectories[chart_name] = np.array(positions)

        # Direct solve should have the same chart invariance
        trajectories_direct = {}
        for chart_name, chart_type in [
            ("North", ChartType.STEREO_NORTH),
            ("South", ChartType.STEREO_SOUTH),
        ]:
            system, pbds = self._create_system_and_pbds(chart_type)
            sigma, dot_sigma = system.emb_to_chart_differential(x_emb, v_emb)

            positions = []
            for _ in range(self.N_TRAJECTORY_STEPS):
                positions.append(system._chart_to_emb(sigma).detach().numpy())
                ddot = pbds.compute_ddot_sigma(sigma, dot_sigma).detach().flatten()
                dot_sigma = dot_sigma + ddot * self.DT
                sigma = sigma + dot_sigma * self.DT

            trajectories_direct[chart_name] = np.array(positions)

        qp_div = np.max(
            np.linalg.norm(trajectories["North"] - trajectories["South"], axis=1)
        )
        direct_div = np.max(
            np.linalg.norm(
                trajectories_direct["North"] - trajectories_direct["South"], axis=1
            )
        )

        # QP chart invariance should be comparable to direct solve chart invariance
        self.assertLess(
            qp_div,
            self.CHART_INVARIANCE_TOL,
            f"QP N vs S divergence too large: {qp_div:.2e}",
        )
        # QP and Direct should have the same chart invariance behavior
        np.testing.assert_allclose(
            qp_div,
            direct_div,
            atol=self.SINGLE_POINT_TOL,
            err_msg="QP and Direct chart invariance differ",
        )


@unittest.skipUnless(YCB_SUBMODULE_AVAILABLE, YCB_SUBMODULE_REASON)
class TestQPDirectConsistencyMujocoManip(unittest.TestCase):
    """
    Test that the unconstrained QP solve matches the closed-form (direct) PBDS solve
    using the MujocoManip system (Allegro hand with 16D joint space).

    Tasks are placed on FINGERTIP_CENTER_WORLD_POSE_SPACE (an intermediate manifold
    with parent SIGMA_SPACE), so the parent Jacobian chain is exercised.
    """

    DTYPE = torch.float64
    SINGLE_POINT_TOL = 1e-6

    @classmethod
    def setUpClass(cls):
        """Load MujocoManip once for all tests (expensive to instantiate)."""
        import os
        import safepbds.utils.json_utils as json_utils
        from safepbds.systems.mujoco_manip import MujocoManip, MujocoManipManifoldType

        config_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../../systems/configs",
        )
        config = json_utils.load_json_config(
            os.path.join(config_dir, "mujoco_manip_005_tomato_soup_can.json")
        )
        cls.sim = MujocoManip(config, render_mode=None)
        cls.MujocoManipManifoldType = MujocoManipManifoldType

    def _create_pbds_fingertip_tasks(self):
        """Create PBDS with an attractor and damping task on FINGERTIP_CENTER_WORLD_POSE_SPACE."""
        MujocoManipManifoldType = self.MujocoManipManifoldType

        # Target fingertip pose (arbitrary, just needs to be 28D)
        target = torch.zeros(28, dtype=self.DTYPE)

        def f_fingertip_attractor(x):
            return torch.norm(x.flatten() - target).view(1)

        attractor = AttractorPBDSTask(
            f=f_fingertip_attractor,
            name="FingertipAttractor",
            parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
            w_scale=1.0,
        )

        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="FingertipDamping",
            parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )

        pbds = PBDS(
            tasks_list=[attractor, damping],
            internal_manifold_info=self.sim.get_internal_manifold_info(),
        )
        return pbds

    def _create_pbds_sigma_tasks(self):
        """Create PBDS with tasks directly on SIGMA_SPACE (no intermediate manifold)."""
        MujocoManipManifoldType = self.MujocoManipManifoldType

        target = torch.zeros(self.sim.robot_nq, dtype=self.DTYPE)

        def f_joint_attractor(x):
            return torch.norm(x.flatten() - target).view(1)

        attractor = AttractorPBDSTask(
            f=f_joint_attractor,
            name="JointAttractor",
            parent_manifold=MujocoManipManifoldType.SIGMA_SPACE,
            w_scale=1.0,
        )

        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="JointDamping",
            parent_manifold=MujocoManipManifoldType.SIGMA_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )

        pbds = PBDS(
            tasks_list=[attractor, damping],
            internal_manifold_info=self.sim.get_internal_manifold_info(),
        )
        return pbds

    def _get_state(self):
        """Get current (sigma, dot_sigma) from the simulator."""
        sigma = torch.tensor(
            self.sim.data.qpos[self.sim.finger_joint_q_indices],
            dtype=self.DTYPE,
        )
        dot_sigma = torch.tensor(
            self.sim.data.qvel[self.sim.finger_joint_qdot_indices],
            dtype=self.DTYPE,
        )
        return sigma, dot_sigma

    def _qp_solve(self, pbds, sigma, dot_sigma):
        """Solve the unconstrained QP and return ddot_sigma as torch tensor."""
        pbds.clear_cache()
        var, cost, constraints, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma, dot_sigma
        )
        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var.value, "QP solver returned None")
        return torch.from_numpy(var.value.flatten()).to(self.DTYPE)

    def test_qp_matches_direct_sigma_space(self):
        """QP and direct solve should agree for tasks on SIGMA_SPACE."""
        pbds = self._create_pbds_sigma_tasks()
        sigma, dot_sigma = self._get_state()

        ddot_direct = pbds.compute_ddot_sigma(sigma, dot_sigma).detach().flatten()
        ddot_qp = self._qp_solve(pbds, sigma, dot_sigma)

        diff = torch.norm(ddot_direct - ddot_qp).item()
        self.assertLess(diff, self.SINGLE_POINT_TOL, f"Sigma-space diff: {diff:.2e}")

    def test_qp_matches_direct_fingertip_space(self):
        """QP and direct solve should agree for tasks on FINGERTIP_CENTER_WORLD_POSE_SPACE."""
        pbds = self._create_pbds_fingertip_tasks()
        sigma, dot_sigma = self._get_state()

        ddot_direct = pbds.compute_ddot_sigma(sigma, dot_sigma).detach().flatten()
        ddot_qp = self._qp_solve(pbds, sigma, dot_sigma)

        diff = torch.norm(ddot_direct - ddot_qp).item()
        self.assertLess(
            diff, self.SINGLE_POINT_TOL, f"Fingertip-space diff: {diff:.2e}"
        )

    def test_qp_matches_direct_with_nonzero_velocity(self):
        """QP and direct solve should agree with nonzero joint velocities."""
        pbds = self._create_pbds_fingertip_tasks()
        sigma, _ = self._get_state()
        # Use a nonzero velocity to exercise drift terms
        torch.manual_seed(42)
        dot_sigma = torch.randn(sigma.shape[0], dtype=self.DTYPE) * 0.1

        ddot_direct = pbds.compute_ddot_sigma(sigma, dot_sigma).detach().flatten()
        ddot_qp = self._qp_solve(pbds, sigma, dot_sigma)

        diff = torch.norm(ddot_direct - ddot_qp).item()
        self.assertLess(
            diff, self.SINGLE_POINT_TOL, f"Nonzero-velocity diff: {diff:.2e}"
        )


class TestColumnVectorShapeHandling(unittest.TestCase):
    """
    Test that PBDS functions handle (n, 1) column vector inputs correctly.

    The MujocoManip system's get_current_sigma() and get_current_dot_sigma()
    return (n, 1) shaped tensors. Functions that use torch.autograd.functional.hvp
    (such as _autodiff_dot_jf) require 1D vectors. These tests verify that
    the shape is handled correctly at both the _autodiff_dot_jf level and the
    full QP construction level (which traverses intermediate manifolds).
    """

    DTYPE = torch.float64
    SINGLE_POINT_TOL = 1e-6

    def test_autodiff_dot_jf_with_column_vectors(self):
        """_autodiff_dot_jf should accept (n, 1) column vector inputs
        and produce the same result as 1D inputs."""

        def f(sigma):
            """Simple nonlinear mapping R3 -> R2"""
            return torch.stack(
                [
                    sigma[0] ** 2 + sigma[1],
                    sigma[1] * sigma[2],
                ]
            )

        # Use separate task instances to avoid compute_f cache interference
        # between hvp calls (caching returns stale autograd graphs)
        task_1d = AttractorPBDSTask(
            f=f,
            name="TestTask1D",
            parent_manifold=DoubleIntegratorManifoldType.SIGMA_SPACE,
            w_scale=1.0,
        )
        task_1d.n = 2

        task_2d = AttractorPBDSTask(
            f=f,
            name="TestTask2D",
            parent_manifold=DoubleIntegratorManifoldType.SIGMA_SPACE,
            w_scale=1.0,
        )
        task_2d.n = 2

        sigma_1d = torch.tensor([1.0, 2.0, 3.0], dtype=self.DTYPE)
        dot_sigma_1d = torch.tensor([0.1, -0.2, 0.3], dtype=self.DTYPE)

        sigma_2d = sigma_1d.clone().view(-1, 1)
        dot_sigma_2d = dot_sigma_1d.clone().view(-1, 1)

        dot_Jf_1d = task_1d._autodiff_dot_jf(sigma_1d, dot_sigma_1d)
        dot_Jf_2d = task_2d._autodiff_dot_jf(sigma_2d, dot_sigma_2d)

        torch.testing.assert_close(dot_Jf_1d, dot_Jf_2d)

    def test_s2_qp_with_column_vectors(self):
        """S^2 QP construction should work with (n, 1) shaped inputs
        and produce the same result as 1D inputs."""
        from safepbds.systems.sphere_double_integrator import (
            S2DoubleIntegrator,
            S2ManifoldType,
            ChartType,
        )

        system = S2DoubleIntegrator(
            dt=0.01, chart_type=ChartType.STEREO_NORTH, dtype=self.DTYPE
        )

        goal_emb = torch.tensor([0.0, -1.0, -0.3], dtype=self.DTYPE)
        goal_emb = goal_emb / torch.norm(goal_emb)

        def f_distance(x):
            return torch.norm(x.flatten() - goal_emb).view(1)

        attractor = AttractorPBDSTask(
            f=f_distance,
            name="DistanceAttractor",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
        )
        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="EmbeddingDamping",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )
        pbds = PBDS(
            tasks_list=[attractor, damping],
            internal_manifold_info=system.get_internal_manifold_info(),
        )

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        sigma_1d, dot_sigma_1d = system.emb_to_chart_differential(x_emb, v_emb)

        # Solve QP with 1D inputs
        pbds.clear_cache()
        var_1d, cost_1d, constraints_1d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_1d, dot_sigma_1d
        )
        prob_1d = cp.Problem(cp.Minimize(cost_1d), constraints_1d)
        prob_1d.solve(solver=cp.CLARABEL)
        ddot_1d = torch.from_numpy(var_1d.value.flatten()).to(self.DTYPE)

        # Solve QP with (n, 1) column vector inputs
        sigma_2d = sigma_1d.view(-1, 1)
        dot_sigma_2d = dot_sigma_1d.view(-1, 1)
        pbds.clear_cache()
        var_2d, cost_2d, constraints_2d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_2d, dot_sigma_2d
        )
        prob_2d = cp.Problem(cp.Minimize(cost_2d), constraints_2d)
        prob_2d.solve(solver=cp.CLARABEL)
        ddot_2d = torch.from_numpy(var_2d.value.flatten()).to(self.DTYPE)

        diff = torch.norm(ddot_1d - ddot_2d).item()
        self.assertLess(
            diff,
            self.SINGLE_POINT_TOL,
            f"QP results differ between 1D and (n,1) inputs: {diff:.2e}",
        )

    @unittest.skipUnless(YCB_SUBMODULE_AVAILABLE, YCB_SUBMODULE_REASON)
    def test_mujoco_manip_qp_with_column_vectors(self):
        """MujocoManip QP should work with (n, 1) shaped inputs (as returned
        by get_current_sigma/get_current_dot_sigma) and produce the same
        result as 1D inputs for tasks on intermediate manifolds."""
        import os
        import safepbds.utils.json_utils as json_utils
        from safepbds.systems.mujoco_manip import MujocoManip, MujocoManipManifoldType

        config_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../../systems/configs",
        )
        config = json_utils.load_json_config(
            os.path.join(config_dir, "mujoco_manip_005_tomato_soup_can.json")
        )
        sim = MujocoManip(config, render_mode=None)

        target = torch.zeros(28, dtype=self.DTYPE)

        def f_fingertip_attractor(x):
            return torch.norm(x.flatten() - target).view(1)

        attractor = AttractorPBDSTask(
            f=f_fingertip_attractor,
            name="FingertipAttractor",
            parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
            w_scale=1.0,
        )
        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="FingertipDamping",
            parent_manifold=MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )
        pbds = PBDS(
            tasks_list=[attractor, damping],
            internal_manifold_info=sim.get_internal_manifold_info(),
        )

        # Get state as 1D tensors (same as existing tests)
        sigma_1d = torch.tensor(
            sim.data.qpos[sim.finger_joint_q_indices], dtype=self.DTYPE
        )
        dot_sigma_1d = torch.tensor(
            sim.data.qvel[sim.finger_joint_qdot_indices], dtype=self.DTYPE
        )
        # Use nonzero velocity to exercise drift terms
        torch.manual_seed(42)
        dot_sigma_1d = torch.randn(sigma_1d.shape[0], dtype=self.DTYPE) * 0.1

        # Solve with 1D
        pbds.clear_cache()
        var_1d, cost_1d, constraints_1d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_1d, dot_sigma_1d
        )
        prob_1d = cp.Problem(cp.Minimize(cost_1d), constraints_1d)
        prob_1d.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var_1d.value, "QP solver returned None for 1D inputs")
        ddot_1d = torch.from_numpy(var_1d.value.flatten()).to(self.DTYPE)

        # Solve with (n, 1) column vectors (as returned by get_current_*)
        sigma_2d = sigma_1d.view(-1, 1)
        dot_sigma_2d = dot_sigma_1d.view(-1, 1)
        pbds.clear_cache()
        var_2d, cost_2d, constraints_2d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_2d, dot_sigma_2d
        )
        prob_2d = cp.Problem(cp.Minimize(cost_2d), constraints_2d)
        prob_2d.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var_2d.value, "QP solver returned None for (n,1) inputs")
        ddot_2d = torch.from_numpy(var_2d.value.flatten()).to(self.DTYPE)

        diff = torch.norm(ddot_1d - ddot_2d).item()
        self.assertLess(
            diff,
            self.SINGLE_POINT_TOL,
            f"QP results differ between 1D and (n,1) inputs: {diff:.2e}",
        )


class TestCBFConstraintConstruction(unittest.TestCase):
    """
    Test that CLFCBFTask constraint construction in the QP produces correct
    scalar constraints (not (n,n) matrices from shape broadcasting).

    Commit 9f63610 fixed a bug where dot_sigma_term had shape (n,1) from
    matrix operations, but Jf_sigma @ ddot_sigma_var produces shape (n,) in
    cvxpy. Adding (n,) + (n,1) broadcasts to (n,n), creating n spurious
    constraints instead of 1 scalar CBF constraint. The fix flattens
    dot_sigma_term with .view(-1) before numpy conversion.

    These tests verify:
    1. CBF constraint is scalar (1 constraint, not n)
    2. QP with CBF produces chart-invariant trajectories on S^2
    3. Column vector inputs work correctly with CBF tasks
    """

    DTYPE = torch.float64
    DT = 0.01
    SINGLE_POINT_TOL = 1e-6
    CHART_INVARIANCE_TOL = 1e-2
    N_TRAJECTORY_STEPS = 30

    def _create_system_and_pbds_with_cbf(self, chart_type):
        """Create S^2 system with attractor, damping, and CBF tasks."""
        from safepbds.systems.sphere_double_integrator import (
            S2DoubleIntegrator,
            S2ManifoldType,
        )
        from safepbds.utils.control_utils import ControlBarrierFunction

        system = S2DoubleIntegrator(dt=self.DT, chart_type=chart_type, dtype=self.DTYPE)

        goal_emb = torch.tensor([0.0, -1.0, -0.3], dtype=self.DTYPE)
        goal_emb = goal_emb / torch.norm(goal_emb)

        def f_distance(x):
            return torch.norm(x.flatten() - goal_emb).view(1)

        attractor = AttractorPBDSTask(
            f=f_distance,
            name="DistanceAttractor",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
        )
        damping = DampingPBDSTask(
            f=lambda x: x.flatten(),
            name="EmbeddingDamping",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
            w_scale=1.0,
            damping_factor=4.0,
        )

        # CBF: avoid a region around the north pole
        x_unsafe = torch.tensor([0.0, 0.0, 1.0], dtype=self.DTYPE)
        r_unsafe = 0.5

        def geodesic_distance(x1, x2):
            dot_product = torch.clamp(torch.dot(x1.flatten(), x2.flatten()), -1.0, 1.0)
            return torch.acos(dot_product)

        def h(state):
            x = state[:3].flatten()
            x = x / torch.norm(x)
            return geodesic_distance(x, x_unsafe) - r_unsafe

        def f_drift(state):
            state = state.flatten()
            v = state[3:6]
            return torch.cat([v, torch.zeros(3, dtype=self.DTYPE)]).view(-1, 1)

        def g_ctrl(state):
            return torch.cat(
                [
                    torch.zeros(3, 3, dtype=self.DTYPE),
                    torch.eye(3, dtype=self.DTYPE),
                ],
                dim=0,
            )

        kappa = torch.tensor([1.0, 2.0], dtype=self.DTYPE)
        cbf = ControlBarrierFunction(
            h=h,
            f=f_drift,
            g=g_ctrl,
            relative_degree=2,
            Kappa=kappa,
        )

        cbf_task = CLFCBFTask(
            f=lambda sigma: sigma.flatten(),
            control_fn=cbf,
            name="NorthPoleCBF",
            parent_manifold=S2ManifoldType.EMBEDDING_SPACE,
        )

        pbds = PBDS(
            tasks_list=[attractor, damping],
            clf_cbf_tasks_list=[cbf_task],
            internal_manifold_info=system.get_internal_manifold_info(),
        )
        return system, pbds

    def test_cbf_constraint_is_scalar(self):
        """CBF constraint should produce exactly 1 constraint per CBF task,
        not n constraints from (n,n) broadcasting."""
        from safepbds.systems.sphere_double_integrator import ChartType

        system, pbds = self._create_system_and_pbds_with_cbf(ChartType.STEREO_SOUTH)

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        sigma, dot_sigma = system.emb_to_chart_differential(x_emb, v_emb)

        pbds.clear_cache()
        var, cost, constraints, constraint_names = (
            pbds.construct_autonomous_ddot_sigma_qp(sigma, dot_sigma)
        )

        # Count CBF constraints
        cbf_constraint_count = sum(1 for name in constraint_names if "CLF_CBF" in name)
        self.assertEqual(
            cbf_constraint_count,
            1,
            f"Expected 1 CBF constraint, got {cbf_constraint_count}. "
            f"Constraint names: {constraint_names}",
        )

        # Verify the QP is solvable
        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL, f"QP status: {prob.status}")

    def test_cbf_qp_chart_invariance(self):
        """QP with CBF constraints should produce chart-invariant trajectories."""
        from safepbds.systems.sphere_double_integrator import ChartType

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        trajectories = {}
        for chart_name, chart_type in [
            ("North", ChartType.STEREO_NORTH),
            ("South", ChartType.STEREO_SOUTH),
        ]:
            system, pbds = self._create_system_and_pbds_with_cbf(chart_type)
            sigma, dot_sigma = system.emb_to_chart_differential(x_emb, v_emb)

            positions = []
            for _ in range(self.N_TRAJECTORY_STEPS):
                positions.append(system._chart_to_emb(sigma).detach().numpy())
                pbds.clear_cache()
                var, cost, constraints, _ = pbds.construct_autonomous_ddot_sigma_qp(
                    sigma, dot_sigma
                )
                prob = cp.Problem(cp.Minimize(cost), constraints)
                prob.solve(solver=cp.CLARABEL)
                self.assertIsNotNone(var.value, f"QP failed for {chart_name}")
                ddot = torch.from_numpy(var.value.flatten()).to(self.DTYPE)
                dot_sigma = dot_sigma + ddot * self.DT
                sigma = sigma + dot_sigma * self.DT

            trajectories[chart_name] = np.array(positions)

        divergence = np.max(
            np.linalg.norm(trajectories["North"] - trajectories["South"], axis=1)
        )
        self.assertLess(
            divergence,
            self.CHART_INVARIANCE_TOL,
            f"CBF QP chart divergence too large: {divergence:.2e}",
        )

    def test_cbf_qp_with_column_vectors(self):
        """QP with CBF constraints should work with (n, 1) column vector inputs."""
        from safepbds.systems.sphere_double_integrator import ChartType

        system, pbds = self._create_system_and_pbds_with_cbf(ChartType.STEREO_SOUTH)

        x_emb = torch.tensor([-1.0, 1.0, 0.3], dtype=self.DTYPE)
        x_emb = x_emb / torch.norm(x_emb)
        v_emb = torch.tensor([0.3, 0.2, 0.0], dtype=self.DTYPE)
        v_emb = v_emb - torch.dot(v_emb, x_emb) * x_emb

        sigma_1d, dot_sigma_1d = system.emb_to_chart_differential(x_emb, v_emb)

        # Solve with 1D
        pbds.clear_cache()
        var_1d, cost_1d, constraints_1d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_1d, dot_sigma_1d
        )
        prob_1d = cp.Problem(cp.Minimize(cost_1d), constraints_1d)
        prob_1d.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var_1d.value)
        ddot_1d = torch.from_numpy(var_1d.value.flatten()).to(self.DTYPE)

        # Solve with (n, 1) column vectors
        sigma_2d = sigma_1d.view(-1, 1)
        dot_sigma_2d = dot_sigma_1d.view(-1, 1)
        pbds.clear_cache()
        var_2d, cost_2d, constraints_2d, _ = pbds.construct_autonomous_ddot_sigma_qp(
            sigma_2d, dot_sigma_2d
        )
        prob_2d = cp.Problem(cp.Minimize(cost_2d), constraints_2d)
        prob_2d.solve(solver=cp.CLARABEL)
        self.assertIsNotNone(var_2d.value)
        ddot_2d = torch.from_numpy(var_2d.value.flatten()).to(self.DTYPE)

        diff = torch.norm(ddot_1d - ddot_2d).item()
        self.assertLess(
            diff,
            self.SINGLE_POINT_TOL,
            f"CBF QP results differ between 1D and (n,1) inputs: {diff:.2e}",
        )


if __name__ == "__main__":
    unittest.main()
