"""
Unit tests for S^3 Riemannian geometry utilities.

Tests cover:
- Metric tensor properties (positive-definiteness, inverse consistency)
- Christoffel symbol properties (symmetry, finite-difference validation)
- Geodesic distance properties (identity, symmetry, triangle inequality, double cover)
- Stereographic chart roundtrip consistency
"""

import pytest
import torch
import numpy as np

from safepbds.utils.s3_utils import (
    s3_metric_tensor_torch,
    s3_inverse_metric_torch,
    s3_christoffel_torch,
    s3_geodesic_distance_torch,
    quat_to_stereo,
    stereo_to_quat,
)

DTYPE = torch.float64
ATOL = 1e-10


class TestS3MetricTensor:
    """Tests for the S^3 conformal metric in stereographic coordinates."""

    @pytest.fixture(
        params=[
            torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE),
            torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE),
            torch.tensor([0.5, -0.3, 0.2], dtype=DTYPE),
            torch.tensor([2.0, 1.5, -1.0], dtype=DTYPE),
        ]
    )
    def y(self, request):
        return request.param

    def test_shape(self, y):
        g = s3_metric_tensor_torch(y)
        assert g.shape == (3, 3)

    def test_symmetric(self, y):
        g = s3_metric_tensor_torch(y)
        torch.testing.assert_close(g, g.T, atol=ATOL, rtol=0)

    def test_positive_definite(self, y):
        g = s3_metric_tensor_torch(y)
        eigvals = torch.linalg.eigvalsh(g)
        assert torch.all(eigvals > 0), f"Non-positive eigenvalues: {eigvals}"

    def test_conformal_form(self, y):
        """Metric should be lambda^2 * I_3."""
        g = s3_metric_tensor_torch(y)
        r2 = torch.dot(y, y)
        lam = 2.0 / (1.0 + r2)
        expected = lam**2 * torch.eye(3, dtype=DTYPE)
        torch.testing.assert_close(g, expected, atol=ATOL, rtol=0)

    def test_inverse_consistency(self, y):
        g = s3_metric_tensor_torch(y)
        g_inv = s3_inverse_metric_torch(y)
        product = g @ g_inv
        torch.testing.assert_close(
            product, torch.eye(3, dtype=DTYPE), atol=ATOL, rtol=0
        )

    def test_origin_equals_4I(self):
        """At origin, lambda=2, so g = 4*I."""
        g = s3_metric_tensor_torch(torch.zeros(3, dtype=DTYPE))
        torch.testing.assert_close(
            g, 4.0 * torch.eye(3, dtype=DTYPE), atol=ATOL, rtol=0
        )


class TestS3ChristoffelSymbols:
    """Tests for Christoffel symbols of the S^3 conformal metric."""

    @pytest.fixture(
        params=[
            torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE),
            torch.tensor([0.5, -0.3, 0.2], dtype=DTYPE),
            torch.tensor([1.0, 1.0, 1.0], dtype=DTYPE),
        ]
    )
    def y(self, request):
        return request.param

    def test_shape(self, y):
        Gamma = s3_christoffel_torch(y)
        assert Gamma.shape == (3, 3, 3)

    def test_lower_index_symmetry(self, y):
        """Gamma^k_{ij} = Gamma^k_{ji} (symmetric in lower indices)."""
        Gamma = s3_christoffel_torch(y)
        for k in range(3):
            for i in range(3):
                for j in range(3):
                    assert abs(Gamma[k, i, j] - Gamma[k, j, i]) < ATOL, (
                        f"Asymmetry at ({k},{i},{j}): {Gamma[k, i, j]} != {Gamma[k, j, i]}"
                    )

    def test_zero_at_origin(self):
        """At the origin, Christoffel symbols should be zero (flat point of stereo chart)."""
        Gamma = s3_christoffel_torch(torch.zeros(3, dtype=DTYPE))
        torch.testing.assert_close(
            Gamma, torch.zeros(3, 3, 3, dtype=DTYPE), atol=ATOL, rtol=0
        )

    def test_matches_paper_formula(self, y):
        """Verify against the explicit formula:
        Gamma^k_{ij} = -2/(1+||y||^2) * (y_i delta_{jk} + y_j delta_{ik} - y_k delta_{ij})
        """
        Gamma = s3_christoffel_torch(y)
        r2 = torch.dot(y, y)
        coeff = -2.0 / (1.0 + r2)
        for k in range(3):
            for i in range(3):
                for j in range(3):
                    expected = coeff * (
                        y[i] * float(j == k)
                        + y[j] * float(i == k)
                        - y[k] * float(i == j)
                    )
                    assert abs(Gamma[k, i, j] - expected) < ATOL, (
                        f"Mismatch at ({k},{i},{j}): got {Gamma[k, i, j]}, expected {expected}"
                    )

    def test_finite_difference_validation(self):
        """Verify Christoffel symbols match finite-difference of metric tensor."""
        y = torch.tensor([0.4, -0.7, 0.3], dtype=DTYPE)
        Gamma = s3_christoffel_torch(y)
        g_inv = s3_inverse_metric_torch(y)

        eps = 1e-7
        # Gamma^k_{ij} = 0.5 * g^{kl} (dg_{li}/dy_j + dg_{lj}/dy_i - dg_{ij}/dy_l)
        Gamma_fd = torch.zeros(3, 3, 3, dtype=DTYPE)
        for k in range(3):
            for i in range(3):
                for j in range(3):
                    val = 0.0
                    for l in range(3):
                        # dg_{li}/dy_j
                        y_p = y.clone()
                        y_p[j] += eps
                        y_m = y.clone()
                        y_m[j] -= eps
                        dg_li_dyj = (
                            s3_metric_tensor_torch(y_p)[l, i]
                            - s3_metric_tensor_torch(y_m)[l, i]
                        ) / (2 * eps)

                        # dg_{lj}/dy_i
                        y_p = y.clone()
                        y_p[i] += eps
                        y_m = y.clone()
                        y_m[i] -= eps
                        dg_lj_dyi = (
                            s3_metric_tensor_torch(y_p)[l, j]
                            - s3_metric_tensor_torch(y_m)[l, j]
                        ) / (2 * eps)

                        # dg_{ij}/dy_l
                        y_p = y.clone()
                        y_p[l] += eps
                        y_m = y.clone()
                        y_m[l] -= eps
                        dg_ij_dyl = (
                            s3_metric_tensor_torch(y_p)[i, j]
                            - s3_metric_tensor_torch(y_m)[i, j]
                        ) / (2 * eps)

                        val += (
                            g_inv[k, l].item()
                            * 0.5
                            * (dg_li_dyj + dg_lj_dyi - dg_ij_dyl)
                        )
                    Gamma_fd[k, i, j] = val

        torch.testing.assert_close(Gamma, Gamma_fd, atol=1e-5, rtol=1e-5)


class TestS3GeodesicDistance:
    """Tests for geodesic distance on S^3."""

    def test_identity(self):
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        d = s3_geodesic_distance_torch(q, q)
        assert abs(d.item()) < ATOL

    def test_symmetry(self):
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        q2 = torch.tensor([0.7071, 0.7071, 0.0, 0.0], dtype=DTYPE)
        q2 = q2 / torch.norm(q2)
        d12 = s3_geodesic_distance_torch(q1, q2)
        d21 = s3_geodesic_distance_torch(q2, q1)
        torch.testing.assert_close(d12, d21, atol=ATOL, rtol=0)

    def test_90_degree_rotation(self):
        """Quaternion for 90-deg rotation about x: [cos(pi/4), sin(pi/4), 0, 0]."""
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        q2 = torch.tensor([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], dtype=DTYPE)
        d = s3_geodesic_distance_torch(q1, q2)
        # d = 2*arccos(|q1.q2|) = 2*arccos(cos(pi/4)) = pi/2
        assert abs(d.item() - np.pi / 2) < 1e-6

    def test_180_degree_rotation(self):
        """180-deg rotation about x: [0, 1, 0, 0]."""
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        q2 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=DTYPE)
        d = s3_geodesic_distance_torch(q1, q2)
        assert abs(d.item() - np.pi) < 1e-6

    def test_double_cover(self):
        """q and -q represent the same rotation: distance should be 0."""
        q = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=DTYPE)
        q = q / torch.norm(q)
        d = s3_geodesic_distance_torch(q, -q)
        assert abs(d.item()) < 1e-5

    def test_triangle_inequality(self):
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        q2 = torch.tensor([0.7071, 0.7071, 0.0, 0.0], dtype=DTYPE)
        q2 = q2 / torch.norm(q2)
        q3 = torch.tensor([0.0, 0.7071, 0.7071, 0.0], dtype=DTYPE)
        q3 = q3 / torch.norm(q3)
        d12 = s3_geodesic_distance_torch(q1, q2)
        d23 = s3_geodesic_distance_torch(q2, q3)
        d13 = s3_geodesic_distance_torch(q1, q3)
        assert d13.item() <= d12.item() + d23.item() + 1e-10

    def test_differentiable(self):
        """Gradient should exist and be nonzero away from zero distance."""
        q1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE, requires_grad=True)
        q2 = torch.tensor([0.7071, 0.7071, 0.0, 0.0], dtype=DTYPE)
        q2 = q2 / torch.norm(q2)
        d = s3_geodesic_distance_torch(q1, q2)
        d.backward()
        assert q1.grad is not None
        assert torch.norm(q1.grad).item() > 1e-6


class TestStereographicProjection:
    """Tests for stereographic chart <-> quaternion conversions."""

    @pytest.fixture(
        params=[
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE),
            torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=DTYPE),
            torch.tensor([0.0, 0.7071, 0.7071, 0.0], dtype=DTYPE),
            torch.tensor([0.1, 0.2, 0.3, 0.9], dtype=DTYPE),
        ]
    )
    def unit_quat(self, request):
        q = request.param
        return q / torch.norm(q)

    def test_south_pole_roundtrip(self, unit_quat):
        y = quat_to_stereo(unit_quat, is_north_pole=False)
        q_back = stereo_to_quat(y, is_north_pole=False)
        # May differ by sign (double cover)
        if torch.dot(unit_quat, q_back.flatten()) < 0:
            q_back = -q_back
        torch.testing.assert_close(unit_quat, q_back.flatten(), atol=1e-12, rtol=0)

    def test_north_pole_roundtrip(self, unit_quat):
        y = quat_to_stereo(unit_quat, is_north_pole=True)
        q_back = stereo_to_quat(y, is_north_pole=True)
        if torch.dot(unit_quat, q_back.flatten()) < 0:
            q_back = -q_back
        torch.testing.assert_close(unit_quat, q_back.flatten(), atol=1e-12, rtol=0)

    def test_chart_output_dimension(self, unit_quat):
        y = quat_to_stereo(unit_quat, is_north_pole=False)
        assert y.shape == (3,) or y.numel() == 3

    def test_south_pole_chart_origin(self):
        """South pole chart projects from last-component = -1.
        So [0,0,0,1] (last component = +1, antipodal to pole) maps to origin."""
        q = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=DTYPE)
        y = quat_to_stereo(q, is_north_pole=False)
        torch.testing.assert_close(
            y.flatten(), torch.zeros(3, dtype=DTYPE), atol=1e-12, rtol=0
        )
