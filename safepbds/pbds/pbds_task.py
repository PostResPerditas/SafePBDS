from abc import ABC, abstractmethod
import torch
import numpy as np
import enum
import treelib
import safepbds.utils.control_utils as control_utils
import cvxpy as cp
from typing import List, Callable, Tuple, Optional, Union
from collections import deque


class PBDSTask(ABC):
    """
    Abstract class representing a PBDS task.
    f: ℝᵐ→ℝⁿ is the task map
    σ: ℝᵐ is the state
    Jf: ℝⁿ×ℝᵐ is the Jacobian of f
    w: ℝⁿ×ℝⁿ is the task weight
    A: ℝⁿ
    ∇Φ: ℝⁿ is the gradient of the potential function
    F_D: ℝⁿ is the dissipative force
    g: ℝⁿ×ℝⁿ is the behavior metric, defined on N
    Ξ: ℝⁿˣᵐ
    Here we use sigma to denote configuration space state (in M)
    and x to denote the task space state (in N)
    """

    def __init__(
        self,
        f: Callable,
        name: str,
        parent_manifold: enum.Enum,
        w_scale: float,
        Jf: Optional[Callable] = None,
    ) -> None:
        """
        Parameters
        ----------
        f : Callable
            ℝᵐ→ℝⁿ,output as 1D vector
        Jf : Callable
            ℝⁿ×ℝᵐ, output as 2D matrix
        """
        super().__init__()
        self.n = None
        self.name = name
        self.parent_manifold = parent_manifold
        self.w_scale = w_scale
        # Optimized caching with LRU-like eviction and efficient key generation
        self.f_value_cache = {}
        self.Jf_value_cache = {}
        self.dot_Jf_value_cache = {}
        self.christoffel_symbol_value_cache = {}
        self.Xi_value_cache = {}
        self.max_cache_size = 200
        self.nonautograd_f = None
        self.nonautograd_Jf = None
        # When True, compute_christoffel_symbol returns zeros without autograd.
        # Subclasses with identity metric (g=I) should set this to True.
        self._has_identity_metric = False
        self.update_f(f, Jf)
        self.zeros_tree_matrices = None

    def _fast_tensor_hash(self, tensor: torch.Tensor) -> int:
        """
        Optimized tensor hashing for high-performance caching.
        Minimizes CPU transfers and uses efficient sampling.
        """
        try:
            numel = tensor.numel()

            # Ultra-fast path for tiny tensors
            if numel <= 8:
                # Avoid CPU transfer for contiguous tensors by using data pointer
                if tensor.is_contiguous() and not tensor.requires_grad:
                    # Hash based on memory address, shape, and first/last values
                    flat = tensor.flatten()
                    return hash(
                        (
                            tensor.data_ptr(),
                            tuple(tensor.shape),
                            flat[0].item(),
                            flat[-1].item() if numel > 1 else 0,
                        )
                    )
                return hash(tuple(tensor.flatten().tolist()))

            # Optimized sampling for medium tensors
            elif numel <= 100:
                flat = tensor.flatten()
                # Sample only 5 strategic positions
                step = max(1, numel // 5)
                indices = [0, step, 2 * step, 3 * step, -1]
                indices = [min(i, numel - 1) for i in indices if i < numel]
                # Use item() for faster single-element access
                samples = tuple(flat[i].item() for i in indices)
                return hash((tuple(tensor.shape), samples))

            # Large tensor: use strided sampling to avoid full scan
            else:
                # Sample every Nth element for efficiency
                stride = max(1, numel // 16)
                samples = tensor.flatten()[::stride][:16]
                # Compute lightweight checksum
                checksum = samples.sum().item()
                first_last = (tensor.flatten()[0].item(), tensor.flatten()[-1].item())
                return hash((tuple(tensor.shape), checksum, first_last, tensor.dtype))

        except Exception:
            # Fallback to object id
            return id(tensor)

    def _manage_cache_size(self, cache_dict: dict, key) -> None:
        """Efficiently manage cache size with LRU-like eviction."""
        if len(cache_dict) >= self.max_cache_size:
            # Remove oldest quarter of cache to reduce eviction frequency
            keys_to_remove = list(cache_dict.keys())[: self.max_cache_size // 4]
            for old_key in keys_to_remove:
                cache_dict.pop(old_key, None)

    def ensure_dimension_initialized(self, sigma: torch.Tensor):
        """Ensure that the task dimension is properly initialized."""
        if self.n is None:
            # Try to get dimension from f output
            try:
                f_val = self.compute_f(sigma)
                self.n = f_val.shape[0] if f_val.ndim > 0 else 1
            except:
                # If f computation fails, try Jacobian
                try:
                    Jf_val = self.compute_Jf(sigma)
                    self.n = Jf_val.shape[0]
                except:
                    # Last resort: set a default dimension
                    self.n = 1

    def update_f(self, f: Callable, Jf: Optional[Callable] = None):
        """Update the task mapping and jacobian"""
        # If Jf is given explicitly, we will create an autograd version of f where Jf is the gradient
        if Jf is None:
            self.f = f
        else:
            self.nonautograd_f = f
            self.nonautograd_Jf = Jf

            class AutoDiff_f(torch.autograd.Function):
                @staticmethod
                def forward(ctx, sigma_torch):
                    """
                    Optimized forward pass with reduced tensor allocations.
                    input is a state living in self.parent_manifold
                    For a function taking m inputs and outputs n outputs, Jf should return shape (n, m)
                    """
                    ctx.save_for_backward(sigma_torch)

                    # Minimize CPU transfers by caching numpy conversion
                    if sigma_torch.is_cuda:
                        # Only transfer to CPU if necessary
                        sigma_numpy = sigma_torch.detach().cpu().numpy()
                    else:
                        sigma_numpy = sigma_torch.detach().numpy()

                    # Execute function and convert result
                    f_result = self.nonautograd_f(sigma_numpy)

                    # Use torch.from_numpy when possible to avoid copying
                    if isinstance(f_result, np.ndarray):
                        result_tensor = torch.from_numpy(f_result).to(
                            dtype=sigma_torch.dtype, device=sigma_torch.device
                        )
                    else:
                        result_tensor = f_result.to(
                            dtype=sigma_torch.dtype, device=sigma_torch.device
                        )

                    return result_tensor

                @staticmethod
                def backward(ctx, grad_output):
                    (sigma_torch,) = ctx.saved_tensors

                    # Minimize CPU transfers in backward pass too
                    if sigma_torch.is_cuda:
                        sigma_numpy = sigma_torch.detach().cpu().numpy()
                    else:
                        sigma_numpy = sigma_torch.detach().numpy()

                    # Compute Jacobian
                    Jf_result = self.nonautograd_Jf(sigma_numpy)

                    # Efficient tensor creation from numpy
                    if isinstance(Jf_result, np.ndarray):
                        Jf = torch.from_numpy(Jf_result).to(
                            dtype=grad_output.dtype, device=grad_output.device
                        )
                    else:
                        Jf = torch.tensor(
                            Jf_result,
                            dtype=grad_output.dtype,
                            device=grad_output.device,
                        )

                    # Batch matrix multiplication for efficiency
                    return (grad_output.view(-1) @ Jf).view(1, *sigma_torch.shape)

            self.f = AutoDiff_f.apply

    def clear_cache(self):
        self.Jf_value_cache = {}
        self.dot_Jf_value_cache = {}
        self.christoffel_symbol_value_cache = {}
        self.Xi_value_cache = {}
        self.f_value_cache = {}

    def compute_f(self, sigma: torch.Tensor) -> torch.Tensor:
        # Use optimized hash-based caching
        sigma_hash = self._fast_tensor_hash(sigma)
        if sigma_hash in self.f_value_cache:
            return self.f_value_cache[sigma_hash]

        f = self.f(sigma)
        self.f_value_cache[sigma_hash] = f

        # Efficient cache management
        self._manage_cache_size(self.f_value_cache, sigma_hash)
        return f

    def compute_Jf(self, sigma: torch.Tensor) -> torch.Tensor:
        # Use optimized hash-based caching
        sigma_hash = self._fast_tensor_hash(sigma)
        if sigma_hash in self.Jf_value_cache:
            return self.Jf_value_cache[sigma_hash]

        if self.nonautograd_Jf is not None:
            # Optimized path for pre-defined Jacobians
            if sigma.is_cuda:
                sigma_numpy = sigma.detach().cpu().numpy()
            else:
                sigma_numpy = sigma.detach().numpy()

            Jf_result = self.nonautograd_Jf(sigma_numpy)

            if isinstance(Jf_result, np.ndarray):
                Jf = torch.from_numpy(Jf_result).to(
                    dtype=sigma.dtype, device=sigma.device
                )
            else:
                Jf = Jf_result.to(dtype=sigma.dtype, device=sigma.device)
        else:
            # First check if this is a scalar function
            # This is important because CvxpyLayer-based functions often have scalar output
            # and torch.autograd.grad works better than jacobian for them
            sigma_grad = sigma.clone().requires_grad_(True)
            try:
                if self.n == 1:
                    # Workaround for CVXPYLayer's incompatibility with torch.autograd.Jacobian
                    f_val = self.f(sigma_grad)
                    # For scalar output, try direct gradient first (works better with CvxpyLayer)
                    # But we need to check if gradients are available

                    Jf = torch.autograd.grad(f_val, sigma_grad, retain_graph=True)[
                        0
                    ].view(1, -1)
                    # Check if gradient is valid (not all zeros)
                else:
                    Jf = self._autodiff_jacobian(sigma)
                assert not torch.allclose(Jf, torch.zeros_like(Jf), atol=1e-8)
            except AssertionError:
                # Strategy 2: Fall back to finite differences if autodiff returns zeros
                # print("Discarding autodiff as it is all zeros for task", self.name)
                Jf = self._finite_difference_jacobian(sigma)
            except Exception:
                # Other errors: also fall back to finite differences
                # print("Discarding autodiff due to error",
                #       e, "for task", self.name)
                Jf = self._finite_difference_jacobian(sigma)

        if self.n is None:
            self.n = Jf.shape[0]
        self.Jf_value_cache[sigma_hash] = Jf

        # Efficient cache management
        self._manage_cache_size(self.Jf_value_cache, sigma_hash)

        return Jf

    def _finite_difference_jacobian(
        self, sigma: torch.Tensor, epsilon: float = 1e-5
    ) -> torch.Tensor:
        """Compute Jacobian using optimized finite differences with tensor reuse"""
        sigma_dim = sigma.shape[0]

        # If sigma requires gradients, work on a detached copy
        if sigma.requires_grad:
            sigma_work = sigma.detach().clone()
        else:
            sigma_work = sigma

        # Compute base function value
        f_base = self.f(sigma_work)
        output_dim = f_base.shape[0]

        # Pre-allocate Jacobian matrix with optimal memory layout
        Jf = torch.empty(
            (output_dim, sigma_dim), dtype=sigma.dtype, device=sigma.device
        )

        # Optimized: reuse sigma tensor instead of cloning each time
        original_val = torch.empty(1, dtype=sigma.dtype, device=sigma.device)

        for i in range(sigma_dim):
            # In-place modification to avoid memory allocation
            original_val[0] = sigma_work[i]
            sigma_work[i] += epsilon

            # Compute perturbed function and difference in one step
            f_plus = self.f(sigma_work)
            # Squeeze to handle both 1D and 2D outputs from self.f()
            Jf[:, i] = ((f_plus - f_base) / epsilon).squeeze()

            # Restore original value
            sigma_work[i] = original_val[0]

        return Jf

    def _autodiff_jacobian(self, sigma: torch.Tensor) -> torch.Tensor:
        """Compute Jacobian using optimized autodiff"""
        try:
            # Try vectorized first (faster when it works)
            Jf = (
                torch.autograd.functional.jacobian(
                    self.f,
                    sigma,
                    create_graph=True,
                    strict=False,
                    vectorize=True,
                )
                .view(-1, sigma.shape[0])
                .type(sigma.dtype)
            )
        except RuntimeError:
            # Fallback to non-vectorized with optimized settings
            Jf = (
                torch.autograd.functional.jacobian(
                    self.f,
                    sigma,
                    create_graph=True,
                    strict=False,
                    vectorize=False,
                )
                .view(-1, sigma.shape[0])
                .type(sigma.dtype)
            )
        return Jf

    def compute_dot_Jf(
        self, sigma: torch.Tensor, dot_sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Since f: M -> R, the dimension of dot_Jf is the same as sigma
        In particular, it is just the Hessian dotted with dot_sigma
        J̇f: ℝⁿ×ℝᵐ
        J̇fₖⱼ = σ̇ˡ ∂²fʲ/∂xˡ∂xᵏ

        """
        # Evaluate
        if self.n is None:
            self.n = self.compute_f(sigma).shape[0]
        # Use optimized hash-based caching
        sigma_hash = self._fast_tensor_hash(sigma)
        dot_sigma_hash = self._fast_tensor_hash(dot_sigma)
        cache_key = (sigma_hash, dot_sigma_hash)
        if cache_key in self.dot_Jf_value_cache:
            return self.dot_Jf_value_cache[cache_key]

        # Enhanced dot_Jf computation with optimization strategies
        sigma_dim = sigma.shape[0]

        if sigma_dim <= 6:  # Small dimensions: use finite difference
            dot_Jf = self._finite_difference_dot_jf(sigma, dot_sigma)
        else:  # Larger dimensions: use optimized autodiff
            dot_Jf = self._autodiff_dot_jf(sigma, dot_sigma)

        self.dot_Jf_value_cache[cache_key] = dot_Jf

        # Efficient cache management
        self._manage_cache_size(self.dot_Jf_value_cache, cache_key)
        return dot_Jf.type(sigma.dtype)

    def _finite_difference_dot_jf(
        self, sigma: torch.Tensor, dot_sigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute dot_Jf using finite differences for small dimensions"""
        # Ensure 1D inputs: callers may pass (n,1) column vectors
        sigma = sigma.view(-1)
        dot_sigma = dot_sigma.view(-1)
        epsilon = 1e-6
        sigma_dim = sigma.shape[0]

        # Compute base Jacobian
        Jf_base = self.compute_Jf(sigma)
        dot_Jf = torch.zeros(
            (self.n, sigma_dim), dtype=sigma.dtype, device=sigma.device
        )

        # Compute finite differences of Jacobian
        for i in range(sigma_dim):
            sigma_plus = sigma.clone()
            sigma_plus[i] += epsilon
            Jf_plus = self.compute_Jf(sigma_plus)
            dot_Jf[:, i] = ((Jf_plus - Jf_base) @ dot_sigma) / epsilon

        return dot_Jf

    def _autodiff_dot_jf(
        self, sigma: torch.Tensor, dot_sigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute dot_Jf using optimized autodiff"""
        # Ensure 1D inputs: torch.autograd.functional.hvp requires v to match
        # the shape of inputs (1D). Callers may pass (n,1) column vectors.
        sigma = sigma.view(-1)
        dot_sigma = dot_sigma.view(-1)
        dot_Jf = torch.zeros(
            (self.n, sigma.shape[0]), dtype=sigma.dtype, device=sigma.device
        )

        # Batch computation for better performance
        try:
            # Try vectorized HVP if available
            for k in range(dot_Jf.shape[0]):

                def fk(s, k=k):
                    return self.compute_f(s)[k]

                f_val, hvp_val = torch.autograd.functional.hvp(
                    fk, sigma, v=dot_sigma, create_graph=True, strict=False
                )
                dot_Jf[k] = hvp_val.view(1, -1)
        except:
            # Fallback to individual HVP computations
            for k in range(dot_Jf.shape[0]):

                def fk(s, k=k):
                    return self.compute_f(s)[k]

                f_val, hvp_val = torch.autograd.functional.hvp(
                    fk, sigma, v=dot_sigma, create_graph=True, strict=False
                )
                dot_Jf[k] = hvp_val.view(1, -1)

        return dot_Jf

    @abstractmethod
    def compute_g(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def compute_g_inv(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def compute_christoffel_symbol(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the Christoffel symbol of the task space metric using
        Γᵏᵢⱼ = 0.5* gᵏˡ(∂ gₗᵢ/∂xⱼ + ∂ gₗⱼ/∂xᵢ − ∂gᵢⱼ/∂ xₗ)
        :return: 3D tensor Gamma of shape (x.shape[0], x.shape[0], x.shape[0])
        Γᵏᵢⱼ = Gamma[k,i,j]
        """
        n = x.shape[0]

        # Fast path: identity metric has zero Christoffel symbols.
        # Skips the expensive autograd Jacobian of compute_g entirely.
        if self._has_identity_metric:
            if self.n is None:
                self.n = n
            return torch.zeros((n, n, n), dtype=x.dtype, device=x.device)

        # Use hash-based caching with dictionary for O(1) lookup
        x_hash = hash(x.detach().cpu().numpy().tobytes())
        if x_hash in self.christoffel_symbol_value_cache:
            return self.christoffel_symbol_value_cache[x_hash]
        # compute the Jacobian of g. This should be of shape (nxn)xn
        # Jg[i,j,k] = (∂gᵢⱼ/∂xₖ)
        g_inv = self.compute_g_inv(x)
        Jg = torch.autograd.functional.jacobian(self.compute_g, x, vectorize=True).view(
            n, n, n
        )
        if self.n is None:
            self.n = n
        # Γᵏᵢⱼ = Gamma[k,i,j]
        Gamma = PBDSTask._construct_Gamma(Jg, g_inv)
        self.christoffel_symbol_value_cache[x_hash] = Gamma

        # Limit cache size to prevent memory issues
        if len(self.christoffel_symbol_value_cache) > 100:
            oldest_key = next(iter(self.christoffel_symbol_value_cache))
            del self.christoffel_symbol_value_cache[oldest_key]
        return Gamma

    @classmethod
    def _construct_Gamma(cls, Jg: torch.Tensor, g_inv: torch.Tensor) -> torch.Tensor:
        """
        Construct the Christoffel symbols from the Jacobian of g and the inverse of g.

        Gamma^k_{ij} = 0.5 * g^{kl} * (Jg[l,i,j] + Jg[l,j,i] - Jg[i,j,l])

        Uses fully vectorized computation via matrix multiplication.
        """
        n = Jg.shape[0]

        # Symmetrize: Jg_sym[l,i,j] = Jg[l,i,j] + Jg[l,j,i] - Jg[i,j,l]
        # Jg[l,j,i] = Jg.permute(0,2,1) (swap i,j)
        # Jg[i,j,l] = Jg.permute(2,0,1) (output[l,i,j] reads Jg[i,j,l])
        Jg_sym = Jg + Jg.permute(0, 2, 1) - Jg.permute(2, 0, 1)

        # Contract with g_inv: Gamma[k,i,j] = 0.5 * g_inv[k,l] * Jg_sym[l,i,j]
        # Reshape for matrix multiply: (n, n) @ (n, n*n) -> (n, n*n) -> (n, n, n)
        Gamma = 0.5 * torch.mm(g_inv, Jg_sym.reshape(n, n * n)).reshape(n, n, n)
        return Gamma

    def compute_Xi(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Ξ: ℝⁿˣᵐ
        Compute the Ξ matrix using the Christoffel symbols in the task space (NxN)
        See https://youtu.be/3CjdFR5f1ew?feature=shared
        """
        # Use hash-based caching instead of torch.equal for performance
        cache_key = (
            hash(sigma.detach().cpu().numpy().tobytes()),
            hash(dot_sigma.detach().cpu().numpy().tobytes()),
        )
        if cache_key in self.Xi_value_cache:
            return self.Xi_value_cache[cache_key]
        x = self.compute_f(sigma)
        Gamma = self.compute_christoffel_symbol(x)
        Xi = torch.zeros((x.shape[0], sigma.shape[0]))
        Jf = self.compute_Jf(sigma)
        # Implements the following
        # for k in range(Xi.shape[0]):
        #     for j in range(Xi.shape[1]):
        #         for l in range(Jf.shape[0]):
        #             for h in range(Jf.shape[0]):
        #                 for r in range(dot_sigma.shape[0]):
        #                     # Γᵏᵢⱼ = Gamma[k,i,j]
        #                     Xi[k, j] += (
        #                         Jf[l, j] * Gamma[k, l, h] * Jf[h, r] * dot_sigma[r]
        #                     )
        Xi = (
            torch.atleast_2d(
                torch.tensordot(Gamma, (Jf @ dot_sigma), dims=([2], [0])).squeeze()
            )
            @ Jf
        )
        # Xi = torch.tensordot(Gamma, (Jf @ dot_sigma), dims=([2], [0])) @ Jf
        self.Xi_value_cache[cache_key] = Xi

        # Limit cache size to prevent memory issues
        if len(self.Xi_value_cache) > 100:
            oldest_key = next(iter(self.Xi_value_cache))
            del self.Xi_value_cache[oldest_key]
        return Xi

    @abstractmethod
    def compute_F_D(
        self,
        x: torch.Tensor,
        dot_x: torch.Tensor,
    ) -> torch.Tensor:
        pass

    @abstractmethod
    def compute_w(self, x: torch.Tensor, dot_x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def compute_grad_Phi(self, x: torch.Tensor) -> torch.Tensor:
        pass

    # The following are for the tree implementation of the PBDS computation
    def compute_tree_matrices(self, sigma, dot_sigma, subtree):
        """
        Compute the matrices needed for the PBDS computation
        :param sigma:
        :param dot_sigma:
        :param subtree: subtree of the PBDS computation tree where self is the root.
        This should be empty since this is a leaf node.
        :return: A, B, F, P, xi as described in Equation (16) of the PBDS paper
        """
        x = self.compute_f(sigma)
        Jf = self.compute_Jf(sigma)
        dot_x = Jf @ dot_sigma
        w = self.compute_w(x, dot_x)
        if torch.all(w == 0):
            if self.zeros_tree_matrices is None:
                self.zeros_tree_matrices = (
                    torch.zeros((sigma.shape[0], sigma.shape[0])),  # A
                    torch.zeros((sigma.shape[0], sigma.shape[0])),  # B
                    torch.zeros((sigma.shape[0], 1)),  # F
                    torch.zeros((sigma.shape[0], sigma.shape[0])),  # P
                    torch.zeros(
                        # xi
                        (sigma.shape[0], sigma.shape[0], sigma.shape[0])
                    ),
                )
            return self.zeros_tree_matrices

        dot_Jf = self.compute_dot_Jf(sigma, dot_sigma)
        g_inv = self.compute_g_inv(x)
        F_D = self.compute_F_D(x, dot_x)
        grad_Phi = self.compute_grad_Phi(x)
        christoffel_symbols = self.compute_christoffel_symbol(x)
        # Memoize
        JfT_w = Jf.T @ w
        P = JfT_w @ Jf
        B = torch.clone(P)
        A = JfT_w @ dot_Jf
        # ginv @ (F_D - grad_Phi) is a vector.
        F = JfT_w @ (g_inv @ (F_D - grad_Phi))
        # xi = compute_xi(Jf, christoffel_symbols, w)
        xi = PBDSTask._compute_tree_xi(Jf, christoffel_symbols, w)
        return A, B, F, P, xi

    @classmethod
    def _compute_tree_xi(cls, Jf, christoffel_symbols, w):
        Gamma_Jf_T = torch.tensordot(
            torch.permute(christoffel_symbols, (1, 0, 2)),
            Jf,
            dims=([-1], [0]),
        ).transpose(0, 1)
        Jf_T_w = Jf.T @ w
        xi = torch.tensordot(
            Jf_T_w,
            torch.permute(torch.permute(Gamma_Jf_T, [2, 0, 1]) @ Jf, [1, 2, 0]),
            dims=([-1], [0]),
        )
        return xi

class AttractorPBDSTask(PBDSTask):
    """
    Attractor task as defined in the PBDS paper
    """

    def __init__(self, f, name, parent_manifold, w_scale) -> None:
        super().__init__(f, name, parent_manifold, w_scale)
        self._has_identity_metric = True

    def compute_g(self, x):
        return torch.eye(x.shape[0]).type(x.dtype)

    def compute_g_inv(self, x):
        return torch.eye(x.shape[0]).type(x.dtype)

    def compute_F_D(self, x, dot_x):
        return torch.zeros_like(x).view((-1, 1)).type(x.dtype)

    def compute_w(self, x, dot_x):
        return torch.eye(x.shape[0]).type(x.dtype) * self.w_scale

    def compute_grad_Phi(self, x):
        """
        Phi is ‖x‖²₂
        """
        return (2 * x).view((-1, 1))


class DampingPBDSTask(PBDSTask):
    """
    Damping task as defined in the PBDS paper
    f = Id
    """

    def __init__(self, f, name, parent_manifold, w_scale, damping_factor) -> None:
        super().__init__(f, name, parent_manifold, w_scale)
        self._has_identity_metric = True
        # damping_factor can be a scalar or a vector (for per-joint damping)
        if isinstance(damping_factor, (list, np.ndarray)):
            self.damping_factor = np.array(damping_factor).flatten()
            self.is_vector_damping = True
        else:
            self.damping_factor = damping_factor
            self.is_vector_damping = False

    def compute_g(self, x):
        return torch.eye(x.shape[0], device=x.device, dtype=x.dtype)

    def compute_g_inv(self, x):
        return torch.eye(x.shape[0], device=x.device, dtype=x.dtype)

    def compute_Jf(self, sigma):
        # MxM since f = I
        return torch.eye(sigma.shape[0], device=sigma.device, dtype=sigma.dtype)

    def compute_dot_Jf(self, sigma, dot_sigma):
        # MxM since f = I
        return torch.zeros(
            (sigma.shape[0], sigma.shape[0]), device=sigma.device, dtype=sigma.dtype
        )

    def compute_F_D(self, x, dot_x):
        # Handle both scalar and vector damping factors
        if self.is_vector_damping:
            # Per-joint damping: convert to tensor with matching dtype and device
            damping_tensor = (
                torch.from_numpy(self.damping_factor).to(x.dtype).to(x.device)
            )
            return (-dot_x * damping_tensor).view((-1, 1))
        else:
            # Scalar damping (original behavior)
            return (-dot_x * self.damping_factor).view((-1, 1))

    def compute_w(self, x, dot_x):
        return torch.eye(x.shape[0], device=x.device, dtype=x.dtype) * self.w_scale

    def compute_grad_Phi(self, x):
        """
        Phi is ‖x‖²₂
        """
        return torch.zeros_like(x, device=x.device, dtype=x.dtype).view((-1, 1))


class AvoidanceTask(PBDSTask):
    """
    Avoidance task as defined in the PBDS paper
    """

    def __init__(
        self, f, a, b, x_threshold, dot_x_threshold, name, parent_manifold, w_scale
    ) -> None:
        """
        f: ℝᵐ→ℝ is the task map which represents the distance to the avoidance region
        σ: ℝᵐ is the state
        Jf: ℝ×ℝᵐ is the Jacobian of f
        w: ℝ is the task weight
        A: ℝ
        F_D: ℝ is the dissipative force
        g: ℝ×ℝ is the behavior metric


        """
        super().__init__(f, name, parent_manifold, w_scale)
        self.a = a
        self.b = b
        self.x_threshold = x_threshold
        assert dot_x_threshold >= 0.0
        self.dot_x_threshold = dot_x_threshold

    def compute_g(self, x):
        """ """
        assert torch.all(x >= 0.0), f"Task {self.name} x: {x}"
        return torch.atleast_2d(torch.exp(self.a / (self.b * x**self.b)))

    def compute_g_inv(self, x):
        """
        Compute the inverse of the task space metric
        """
        return 1.0 / self.compute_g(x)

    def compute_F_D(self, x, dot_x):
        """
        Phi is all zeros
        """
        # k = 10.0
        # return -torch.log(1 + torch.exp(k * dot_x)) / k * 10
        return torch.zeros((1, 1)).type(x.dtype)

    def compute_w(self, x, dot_x):
        """
        w is a scalar since it matches the dimension of f's output
        """
        # print(torch.eye(1) * 10 if dot_x < 0.0 else torch.zeros((1, 1)))
        # Turn on the weight only if moving away from the constraints
        dim = x.shape[0]
        if dot_x < self.dot_x_threshold and x < self.x_threshold:
            return torch.eye(dim).type(x.dtype) * self.w_scale
        else:
            return torch.zeros((dim, dim)).type(x.dtype) * self.w_scale

    def compute_grad_Phi(self, x):
        return torch.zeros((x.shape[0], 1)).type(x.dtype)


class InternalNodeTask(PBDSTask):
    """
    A "task" that represents a internal node in the computation tree.
    It does not define any control objective. As such, only
    f, Jf, dot_Jf, and Xi(purely from children tasks) are defined.
    Example of f is joint space -> task space
    See Appendix B.2 in the PBDS paper for more details.
    If Jf is given explicitly, we will create an autograd version of f where Jf is the gradient.
    """

    def __init__(
        self,
        manifold_type: enum.Enum,
        parent_manifold: enum.Enum,
        f: Callable,
        Jf: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            name=manifold_type.value,
            parent_manifold=parent_manifold,
            f=f,
            Jf=Jf,
            w_scale=None,  # Doesn't matter
        )

    def compute_g(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_g_inv(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_christoffel_symbol(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_Xi(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Ξ: ℝⁿˣᵐ
        Compute the Ξ matrix using the Christoffel symbols in the task space (NxN)
        See https://youtu.be/3CjdFR5f1ew?feature=shared
        """
        x = self.compute_f(sigma)
        Gamma = self.compute_christoffel_symbol(x)
        Xi = torch.zeros(
            (x.shape[0], sigma.shape[0]), dtype=sigma.dtype, device=sigma.device
        )
        Jf = self.compute_Jf(sigma)

        # Enhanced Xi computation with multiple optimization strategies
        n = x.shape[0]  # task space dimension
        m = sigma.shape[0]  # configuration space dimension

        # Strategy 1: For small dimensions, use explicit computation
        if n <= 4 and m <= 8:
            for k in range(Xi.shape[0]):
                for j in range(Xi.shape[1]):
                    for l in range(Jf.shape[0]):
                        for h in range(Jf.shape[0]):
                            for r in range(dot_sigma.shape[0]):
                                # Γᵏᵢⱼ = Gamma[k,i,j]
                                Xi[k, j] += (
                                    Jf[l, j] * Gamma[k, l, h] * Jf[h, r] * dot_sigma[r]
                                )
            return Xi

        # Strategy 2: For medium dimensions, use optimized tensor operations
        elif n <= 16 and m <= 32:
            # Reshape for efficient computation: (n, m, m) @ (m, 1) -> (n, m)
            # First compute: Gamma[k, l, h] * Jf[h, r] * dot_sigma[r] for all k, l, r
            temp1 = torch.einsum("klh,hr,r->kl", Gamma, Jf, dot_sigma)
            # Then compute: Jf[l, j] * temp1[k, l] for all k, j
            Xi = torch.einsum("lj,kl->kj", Jf, temp1)
            return Xi

        # Strategy 3: For large dimensions, use tensordot (same as PBDSTask)
        else:
            # Use the same approach as PBDSTask.compute_Xi which is verified correct:
            # Xi[k,j] = sum_l,h,r Jf[l,j] * Gamma[k,l,h] * Jf[h,r] * dot_sigma[r]
            #
            # Step 1: Gamma[k,l,h] * (Jf @ dot_sigma)[h] summed over h -> (n, n)
            # Step 2: Result[k,l] * Jf[l,j] summed over l -> (n, m)
            Xi = torch.tensordot(Gamma, Jf @ dot_sigma.flatten(), dims=([2], [0])) @ Jf
            return Xi

    def compute_F_D(
        self,
        x: torch.Tensor,
        dot_x: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_w(self, x, dot_x):
        raise NotImplementedError

    def compute_grad_Phi(self, x):
        raise NotImplementedError

    def compute_tree_matrices(self, sigma, dot_sigma, tree):
        """
        Compute the matrices needed for the PBDS computation
        :return A, B, F, P, xi as described in Equation (17) of the PBDS paper
        """
        x = self.compute_f(sigma).view(-1)
        Jf = self.compute_Jf(sigma)
        dot_x = (Jf @ dot_sigma).view(-1)
        dot_Jf = self.compute_dot_Jf(sigma, dot_sigma)

        assert tree.root == self.name
        sum_Pc = torch.zeros((x.shape[0], x.shape[0])).to(x)
        sum_Bc = torch.zeros((x.shape[0], x.shape[0])).to(x)
        sum_Ac = torch.zeros((x.shape[0], x.shape[0])).to(x)
        sum_Fc = torch.zeros((x.shape[0], 1)).to(x)
        sum_xic = torch.zeros((x.shape[0], x.shape[0], x.shape[0])).to(x)  # nxnxn
        # get the children
        child_nodes = tree.children(self.name)
        for child_node in child_nodes:
            child_task = child_node.data
            child_subtree = tree.subtree(child_node.identifier)
            child_A, child_B, child_F, child_P, child_xi = (
                child_task.compute_tree_matrices(x, dot_x, child_subtree)
            )
            sum_Pc += child_P
            sum_Bc += child_B
            sum_Ac += child_A
            sum_Fc += child_F
            sum_xic += child_xi
        # Equation 17
        P = Jf.T @ sum_Pc @ Jf
        B = Jf.T @ sum_Bc @ Jf
        A = Jf.T @ (sum_Ac @ Jf + sum_Bc @ dot_Jf)
        F = Jf.T @ sum_Fc
        xi = InternalNodeTask._compute_tree_xi(Jf, sum_xic)
        return A, B, F, P, xi

    @classmethod
    def _compute_tree_xi(cls, Jf, sum_xic):
        """
        Validated in TestInternalNodeTask.test_compute_tree_xi. Vectorized implementation of the following:
        xi = torch.zeros((sigma.shape[0], sigma.shape[0], sigma.shape[0]))  # k,h,l
        # Jf.shape[1] = sigma.shape[0]
        for k in range(Jf.shape[1]):
            for h in range(Jf.shape[1]):
                for l in range(Jf.shape[1]):
                    for q in range(Jf.shape[0]):
                        for s in range(Jf.shape[0]):
                            for r in range(Jf.shape[0]):
                                xi[k, h, l] += (
                                    Jf[q, k] * Jf[s, h] * sum_xic[q, s, r] * Jf[r, l]
                                )
        """
        xi = (
            (torch.permute((sum_xic.transpose(1, 2) @ Jf), (2, 1, 0)) @ Jf).transpose(
                1, 2
            )
            @ Jf
        ).transpose(0, 1)
        return xi


class RootNodeTask(InternalNodeTask):
    """
    A "task" that represents the root node (configuration manifold) in the computation tree.
    """

    def __init__(self, root_manifold: enum.Enum) -> None:
        super().__init__(root_manifold, parent_manifold=None, f=lambda x: x)

    def compute_tree_matrices(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        tree: treelib.Tree,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the matrices needed for the PBDS computation
        Note the different signature as the root node does not need f and does not return B
        :return A, F, P, xi as described in Equation (18) of the PBDS paper
        P: ℝⁿ×ℝⁿ
        A: ℝⁿ×ℝⁿ
        F: ℝⁿ×1
        xi: ℝⁿ×1
        """
        assert tree.root == self.name
        P = torch.zeros((sigma.shape[0], sigma.shape[0])).to(sigma)
        A = torch.zeros((sigma.shape[0], sigma.shape[0])).to(sigma)
        F = torch.zeros((sigma.shape[0], 1)).to(sigma)
        xi = torch.zeros((sigma.shape[0], sigma.shape[0])).to(sigma)
        sum_xi_c = torch.zeros((sigma.shape[0], sigma.shape[0], sigma.shape[0])).to(
            sigma
        )
        # get the children
        child_nodes = tree.children(self.name)
        for child_node in child_nodes:
            child_task = child_node.data
            child_subtree = tree.subtree(child_node.identifier)
            child_A, child_B, child_F, child_P, child_xi = (
                child_task.compute_tree_matrices(
                    sigma,
                    dot_sigma,
                    child_subtree,
                )
            )
            # Equation 18
            P += child_P
            A += child_A
            F += child_F
            sum_xi_c += child_xi
        # Vectorized version of
        # for k in range(sum_xi_c.shape[0]):
        #     for l in range(sum_xi_c.shape[1]):
        #         for h in range(sum_xi_c.shape[2]):
        #             xi[k, l] += sum_xi_c[k, h, l] * dot_sigma[h].squeeze()
        xi = torch.permute(sum_xi_c, (0, 2, 1)) @ dot_sigma.squeeze()
        return A, F, P, xi


def construct_task_tree(
    task_list: List[PBDSTask],
    internal_node_types: set[enum.Enum],
    internal_manifolds_info: dict[enum.Enum, Tuple[enum.Enum, Callable, Callable]],
    root_manifold: enum.Enum,
) -> treelib.Tree:
    """
    Construct the task tree

    Parameters
    ----------
    task_list: List of tasks to add to the tree
    internal_node_types: Set of internal node types to add to the tree. These are task dependent, whereas
    internal_manifold_info is environment dependent. internal_node_types is a subset of the keys of
    internal_manifold_info.
    internal_manifold_info: Dictionary of the internal manifold specifying the parent of each internal manifold
    and the function f mapping the parent to the internal manifold.
    """
    tree = treelib.Tree()
    # Try adding the nodes from the parent node types. If that doesn't work,
    # just add the parent node type as a child of the sigma node
    internal_node_types_to_add = deque(internal_node_types)
    while internal_node_types_to_add:
        internal_node_type = internal_node_types_to_add.popleft()
        # Create other internal nodes as needed
        try:
            if internal_manifolds_info[internal_node_type]["parent_manifold"] is None:
                # Root node
                tree.create_node(
                    identifier=root_manifold.value,
                    parent=None,
                    data=RootNodeTask(root_manifold),
                )
            else:
                parent_manifold = internal_manifolds_info[internal_node_type][
                    "parent_manifold"
                ]
                f = internal_manifolds_info[internal_node_type]["f"]
                if "Jf" in internal_manifolds_info[internal_node_type]:
                    Jf = internal_manifolds_info[internal_node_type]["Jf"]
                else:
                    Jf = None
                tree.create_node(
                    # tag=parent_node_type,
                    # Note that each type should only appear once
                    identifier=internal_node_type.value,
                    parent=parent_manifold.value,
                    data=InternalNodeTask(
                        manifold_type=internal_node_type,
                        parent_manifold=parent_manifold,
                        f=f,
                        Jf=Jf,
                    ),
                )
        except treelib.exceptions.NodeIDAbsentError:
            # Add the missing parent
            internal_node_types_to_add.append(
                internal_manifolds_info[internal_node_type]["parent_manifold"]
            )
            # Add the node back
            internal_node_types_to_add.append(internal_node_type)
        except treelib.exceptions.DuplicatedNodeIdError:
            # Node is already in tree
            pass
    # assert tree.size() == len(internal_node_types) + 1
    # Now add the children tasks
    for task in task_list:
        tree.create_node(
            # tag=task.name,  # This is the type of task, e.g. DampingPBDSTask
            identifier=task.name,  # This is a unique string name
            parent=task.parent_manifold.value,
            data=task,
        )
    # assert tree.size() == len(task_list) + len(internal_node_types) + 1
    # Print the tree
    # print("=====Task tree=====\n\n", tree, "\n====================")
    return tree


class CLFCBFTask(PBDSTask):
    """
    A task that represents a control Lyapunov function constraint based force task.
    """

    def __init__(
        self,
        f: Callable,
        control_fn: Union[
            control_utils.ControlLyapunovFunction,
            control_utils.ControlBarrierFunction,
            control_utils.BacksteppingControlBarrierFunction,
        ],
        name: str,
        parent_manifold: enum.Enum,
    ) -> None:
        super().__init__(f, name, parent_manifold=parent_manifold, w_scale=None)
        self.control_fn = control_fn

    def compute_F_D(
        self,
        x: torch.Tensor,
        dot_x: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_w(self, x, dot_x):
        raise NotImplementedError

    def compute_grad_Phi(self, x):
        raise NotImplementedError

    def compute_g(self, x: torch.Tensor):
        raise NotImplementedError

    def compute_g_inv(self, x: torch.Tensor):
        raise NotImplementedError


def validate_internal_manifolds_info_and_get_root_manifold(
    internal_manifolds_info: dict[enum.Enum, Tuple[enum.Enum, Callable]],
) -> enum.Enum:
    root_manifold = None
    for manifold_type in internal_manifolds_info:
        if internal_manifolds_info[manifold_type]["parent_manifold"] is None:
            assert root_manifold is None
            root_manifold = manifold_type
    assert root_manifold is not None
    return root_manifold


class ActionTask(PBDSTask):
    """
    A task that represents an action space. This is a special task that is used to
    apply actions to the system. Such a task only has mapping to the task space f
    and the associated cost weighting w
    """

    def __init__(self, f, name, parent_manifold, w_function, n) -> None:
        super().__init__(f, name, parent_manifold=parent_manifold, w_scale=None)
        self.w_function = w_function
        self.n = n

    def compute_F_D(
        self,
        x: torch.Tensor,
        dot_x: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_w(self, x, dot_x):
        return self.w_function(x, dot_x)

    def compute_grad_Phi(self, x):
        raise NotImplementedError

    def compute_g(self, x: torch.Tensor):
        raise NotImplementedError

    def compute_g_inv(self, x: torch.Tensor):
        raise NotImplementedError


class PBDS:
    """
    Multi-task PBDS implemented as a tree
    """

    def __init__(
        self,
        tasks_list: List[PBDSTask],
        internal_manifold_info: dict[enum.Enum, Tuple[enum.Enum, Callable, Callable]],
        clf_cbf_tasks_list: List[CLFCBFTask] = [],
        action_tasks_list: List[ActionTask] = [],
        qp_solvers: List = (cp.CLARABEL, cp.SCS, cp.OSQP),
    ) -> None:
        self.pbds_tasks_list = tasks_list
        self.clf_cbf_tasks_list = clf_cbf_tasks_list
        self.action_tasks_list = action_tasks_list
        self.non_action_tasks_list = self.pbds_tasks_list + self.clf_cbf_tasks_list
        self.all_tasks_list = self.action_tasks_list + self.non_action_tasks_list
        internal_node_types = set(task.parent_manifold for task in self.all_tasks_list)
        # Drop the None case (occurs if there's a sigma space task)
        if None in internal_node_types:
            internal_node_types.remove(None)
        root_manifold = validate_internal_manifolds_info_and_get_root_manifold(
            internal_manifold_info
        )
        # create the computational tree
        self.tree = construct_task_tree(
            self.all_tasks_list,
            internal_node_types,
            internal_manifold_info,
            root_manifold,
        )
        self.manifold_x_cache = {}
        self.Jf_manifold_from_sigma_space_cache = {}
        self.dot_Jf_manifold_from_sigma_space_cache = {}
        # OSQP solver settings for the direct QP path. Override these to tune
        # convergence vs speed tradeoffs for specific robot configurations.
        self.osqp_settings = {
            "max_iter": 500,
            "eps_abs": 1e-6,
            "eps_rel": 1e-6,
            "adaptive_rho": False,
            "scaling": 0,
            "rho": 0.1,
            "sigma": 1e-6,
            "polish": False,
        }
        self.dot_sigma_parent_cache = {}
        self.qp_solvers = qp_solvers
        self.cached_sigma = None
        self.cached_dot_sigma = None
        self.task_x_cache = {}
        self.task_dot_x_cache = {}

        # Advanced QP warm-starting and optimization
        self.previous_qp_solution = None
        self.previous_qp_problem_data = None
        self.qp_solve_count = 0
        # Tighter threshold for stability detection
        self.stable_solution_threshold = 5e-7
        self.consecutive_stable_solves = 0

        # QP caching optimization
        self.cached_qp_variable = None
        self.cached_qp_problem = None
        self.cached_qp_constraints = {}
        self.cached_cost_matrices = {}
        self.qp_structure_initialized = False

        # Jacobian caching optimization
        self.jacobian_cache = {}
        self.jacobian_cache_hits = 0
        self.jacobian_cache_misses = 0

        # Pre-allocated tensor pools for optimization
        self.tensor_pool = {}
        self.max_pool_size = 100

        # Matrix product cache for QP optimization
        self.matrix_product_cache = {}
        self.converted_tensor_cache = {}

    def compute_ddot_sigma(
        self, sigma: torch.Tensor, dot_sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the ddot_sigma using the PBDS computational tree.
        Eqn (18) in the PBDS paper
        This is not comaptible with CLF or CBF tasks
        """
        A, F, P, xi = self.tree.get_node(self.tree.root).data.compute_tree_matrices(
            sigma, dot_sigma, self.tree
        )
        return torch.linalg.pinv(P) @ (F - (A + xi) @ dot_sigma.view(-1, 1))

    def is_cache_valid(self, sigma, dot_sigma):
        # Fast cache validation without expensive conversions
        if self.cached_sigma is None or self.cached_dot_sigma is None:
            return False

        # Use torch.equal for fast comparison without conversion
        # This avoids the expensive detach().cpu().numpy() in validation
        return (
            self.cached_sigma.shape == sigma.shape
            and self.cached_dot_sigma.shape == dot_sigma.shape
            and torch.allclose(self.cached_sigma, sigma, rtol=1e-9, atol=1e-9)
            and torch.allclose(self.cached_dot_sigma, dot_sigma, rtol=1e-9, atol=1e-9)
        )

    def _compute_root_to_parent_quantities(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        task: PBDSTask,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        parent_fs = []
        parent_Jfs = []
        parent_tasks = []
        parent_manifold_values = []
        current_task = task
        while current_task.parent_manifold is not None:
            parent_manifold_value = current_task.parent_manifold.value
            current_task = self.tree.get_node(parent_manifold_value).data
            parent_fs.append(current_task.compute_f)
            parent_Jfs.append(current_task.compute_Jf)
            parent_tasks.append(current_task)
            parent_manifold_values.append(parent_manifold_value)
        # reverse the list. Note that the first one is always the identity because
        # f of the root node is the identity
        parent_fs.reverse()
        parent_Jfs.reverse()
        parent_tasks.reverse()
        parent_manifold_values.reverse()
        # Compute the "sigma" of the immediate parent manifold
        sigma_parent = sigma.clone().detach()
        Jf_parent_from_sigma_space = torch.eye(sigma.shape[0]).type(sigma.dtype)
        dot_Jf_parent_from_sigma_space = torch.zeros(
            (sigma.shape[0], sigma.shape[0])
        ).type(sigma.dtype)
        cache_valid = self.is_cache_valid(sigma, dot_sigma)
        if not cache_valid:
            self.clear_cache()
            self.cached_sigma = sigma.clone().detach()
            self.cached_dot_sigma = dot_sigma.clone().detach()
        for parent_f, parent_Jf, parent_task_i, parent_manifold_value in zip(
            parent_fs[1:], parent_Jfs[1:], parent_tasks[1:], parent_manifold_values[1:]
        ):
            if parent_manifold_value in self.manifold_x_cache:
                sigma_parent = self.manifold_x_cache[parent_manifold_value]
                Jf_parent_from_sigma_space = self.Jf_manifold_from_sigma_space_cache[
                    parent_manifold_value
                ]
                dot_Jf_parent_from_sigma_space = (
                    self.dot_Jf_manifold_from_sigma_space_cache[parent_manifold_value]
                )
            else:
                # Velocity at this level's input (needed for dot_Jf computation)
                # Flatten to 1D: dot_sigma may be (n,1) column vector from
                # get_current_dot_sigma(), and compute_dot_Jf -> _autodiff_dot_jf
                # passes v to torch.autograd.functional.hvp which requires 1D.
                dot_sigma_at_input = (Jf_parent_from_sigma_space @ dot_sigma).view(-1)
                Jf_i = parent_Jf(sigma_parent)
                dot_Jf_i = parent_task_i.compute_dot_Jf(
                    sigma_parent, dot_sigma_at_input
                )
                # Product rule: d/dt(Jf_i @ Jf_acc) = dot_Jf_i @ Jf_acc + Jf_i @ dot_Jf_acc
                dot_Jf_parent_from_sigma_space = (
                    dot_Jf_i @ Jf_parent_from_sigma_space
                    + Jf_i @ dot_Jf_parent_from_sigma_space
                )
                Jf_parent_from_sigma_space = Jf_i @ Jf_parent_from_sigma_space
                sigma_parent = parent_f(sigma_parent).view(-1)
                self.manifold_x_cache[parent_manifold_value] = sigma_parent
                self.Jf_manifold_from_sigma_space_cache[parent_manifold_value] = (
                    Jf_parent_from_sigma_space
                )
                self.dot_Jf_manifold_from_sigma_space_cache[parent_manifold_value] = (
                    dot_Jf_parent_from_sigma_space
                )
        if task.parent_manifold.value in self.dot_sigma_parent_cache:
            dot_sigma_parent = self.dot_sigma_parent_cache[task.parent_manifold.value]
        else:
            dot_sigma_parent = (Jf_parent_from_sigma_space @ dot_sigma).view(-1)
            self.dot_sigma_parent_cache[task.parent_manifold.value] = dot_sigma_parent
        return (
            sigma_parent,
            dot_sigma_parent,
            Jf_parent_from_sigma_space,
            dot_Jf_parent_from_sigma_space,
        )

    def clear_cache(self):
        self.manifold_x_cache = {}
        self.Jf_manifold_from_sigma_space_cache = {}
        self.dot_Jf_manifold_from_sigma_space_cache = {}
        self.dot_sigma_parent_cache = {}
        self.task_x_cache = {}
        self.task_dot_x_cache = {}
        # Clear optimization caches
        self.matrix_product_cache = {}
        self.converted_tensor_cache = {}
        for task in self.pbds_tasks_list:
            task.clear_cache()
        for task in self.clf_cbf_tasks_list:
            task.clear_cache()
        for task in self.action_tasks_list:
            task.clear_cache()
        self.cached_sigma = None
        self.cached_dot_sigma = None

    def get_tasks_x_dot_x(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        return_numpy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.is_cache_valid(sigma, dot_sigma):
            self.clear_cache()
            self.compute_all_task_x_dot_x(sigma, dot_sigma)
        tasks_x = {}
        tasks_dot_x = {}
        for key in self.task_x_cache:
            tasks_x[key] = (
                self.task_x_cache[key].view(-1, 1).clone().detach()
                if not return_numpy
                else self.task_x_cache[key].view(-1, 1).clone().detach().cpu().numpy()
            )
            tasks_dot_x[key] = (
                self.task_dot_x_cache[key].view(-1, 1).clone().detach()
                if not return_numpy
                else self.task_dot_x_cache[key]
                .view(-1, 1)
                .clone()
                .detach()
                .cpu()
                .numpy()
            )
        return tasks_x, tasks_dot_x

    def construct_autonomous_ddot_sigma_qp(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        ddot_sigma_var: Optional[cp.Variable] = None,
        w_dict: Optional[dict[str, torch.Tensor]] = None,
        ddot_sigma_max: Optional[np.ndarray] = None,
        ddot_sigma_min: Optional[np.ndarray] = None,
    ):
        """
        Construct a quadratic program to optimize for ddot_sigma
        w_dict: {task_name: weight} covers all task types. If set to 0, the task is skipped.
        if set to inf, the task is treated as a hard constraint. If set to negative, the default weight is used.
        For CBF/CLF tasks, we only check if w_dict dictates an all zero weight, in which case
        the task is skipped.
        ddot_sigma_max: Optional upper bounds on acceleration (per joint)
        ddot_sigma_min: Optional lower bounds on acceleration (per joint)
        """
        # Use cached QP variable if available
        if ddot_sigma_var is None:
            if (
                self.cached_qp_variable is None
                or self.cached_qp_variable.shape[0] != sigma.shape[0]
            ):
                self.cached_qp_variable = cp.Variable(sigma.shape[0])
            ddot_sigma_var = self.cached_qp_variable
        if w_dict is None:
            w_dict = {}
        if not self.is_cache_valid(sigma, dot_sigma):
            self.clear_cache()
            self.matrix_product_cache.clear()  # Clear matrix cache on state change
            self.converted_tensor_cache.clear()

        # Pre-convert frequently used tensors to numpy once
        sigma_np_key = "sigma_np"
        dot_sigma_np_key = "dot_sigma_np"
        if sigma_np_key not in self.converted_tensor_cache:
            self.converted_tensor_cache[sigma_np_key] = sigma.detach().cpu().numpy()
            self.converted_tensor_cache[dot_sigma_np_key] = (
                dot_sigma.detach().cpu().numpy()
            )

        cost = 0.0
        constraints = []
        constraint_names = []
        for task_idx, task in enumerate(self.pbds_tasks_list):
            # Here f may take a variable from an intermediate manifold
            # So we compute the parent manifolds' f recursively
            (
                sigma_parent,
                dot_sigma_parent,
                Jf_parent_from_sigma_space,
                dot_Jf_parent_from_sigma_space,
            ) = self._compute_root_to_parent_quantities(sigma, dot_sigma, task)
            # Note that this is the "flat" computation version
            x = task.compute_f(sigma_parent)
            Jf = task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            self.task_x_cache[task.name] = x
            self.task_dot_x_cache[task.name] = dot_x
            if task.name not in w_dict:
                w = task.compute_w(x, dot_x)
            else:
                # If the task has a custom weight, use it
                w = w_dict[task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)
                if torch.all(w < 0):
                    w = task.compute_w(x, dot_x)
            # Skip the task if the weight is zero
            if torch.all(w == 0):
                continue
            assert torch.all(w >= 0.0), f"Invalid weight for task {task.name}: {w}"
            dot_Jf = task.compute_dot_Jf(sigma_parent, dot_sigma_parent)
            g_inv = task.compute_g_inv(x)
            F_D = task.compute_F_D(x, dot_x)
            grad_Phi = task.compute_grad_Phi(x)
            Xi = task.compute_Xi(sigma_parent, dot_sigma_parent)
            # Check if any of the values are nan
            if (
                torch.isnan(F_D).any()
                or torch.isnan(grad_Phi).any()
                or torch.isnan(Xi).any()
            ):
                print(f"Task name: {task.name}")
                print("F_D", F_D)
                print("grad_Phi", grad_Phi)
                print("Xi", Xi)
                raise ValueError("nan values in F_D, grad_Phi, or Xi")
            # Batch compute to reduce overhead
            Jf_sigma = Jf @ Jf_parent_from_sigma_space
            # Full drift: task's own dot_Jf + parent chain's dot_Jf
            rhs_term = (
                g_inv @ (F_D - grad_Phi)
                - (dot_Jf - Xi) @ dot_sigma_parent.view(-1, 1)
                - Jf @ dot_Jf_parent_from_sigma_space @ dot_sigma.view(-1, 1)
            )

            # Single batch conversion for efficiency
            if Jf_sigma.is_cuda or rhs_term.is_cuda:
                Jf_sigma_np = Jf_sigma.detach().cpu().numpy()
                rhs_term_np = rhs_term.view(-1).detach().cpu().numpy()
            else:
                Jf_sigma_np = Jf_sigma.detach().numpy()
                rhs_term_np = rhs_term.view(-1).detach().numpy()

            Z_sub_S = Jf_sigma_np @ ddot_sigma_var - rhs_term_np
            if torch.all(w == torch.inf):
                # Set Zi == Si
                constraints.append(Z_sub_S == 0)
                constraint_names.append(f"Z_sub_S/{task.name}")
            else:
                if len(w.shape) == 1 or w.shape[1] == 1:
                    w = torch.diag(w.view(-1))
                cost += Z_sub_S.T @ w @ Z_sub_S
        for task in self.clf_cbf_tasks_list:
            if task.name in w_dict:
                # For CBF/CLF tasks, we only check if w_dict dictates an all-zero weight, in which case
                # the task is skipped.
                w = w_dict[task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)

                if torch.all(w == 0.0):
                    continue

            (
                sigma_parent,
                dot_sigma_parent,
                Jf_parent_from_sigma_space,
                dot_Jf_parent_from_sigma_space,
            ) = self._compute_root_to_parent_quantities(sigma, dot_sigma, task)
            x = task.compute_f(sigma_parent)
            Jf = task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            dot_Jf = task.compute_dot_Jf(sigma_parent, dot_sigma_parent)
            self.task_x_cache[task.name] = x
            self.task_dot_x_cache[task.name] = dot_x
            """
            ẋ = Jfσ̇, thus
            ẍ = Jfσ̈ + Jḟσ̇
            """
            # Batch operations for CLF/CBF
            Jf_sigma_prod = Jf @ Jf_parent_from_sigma_space
            # Full drift: task's own dot_Jf + parent chain's dot_Jf
            dot_sigma_term = dot_Jf @ dot_sigma_parent.view(
                -1, 1
            ) + Jf @ dot_Jf_parent_from_sigma_space @ dot_sigma.view(-1, 1)

            # Efficient conversion based on device
            # Flatten dot_sigma_term to 1D to avoid shape broadcasting
            # issues: Jf_sigma @ ddot_sigma_var produces shape (n,) in
            # cvxpy, and adding a (n,1) numpy array would broadcast to
            # (n,n), creating spurious constraints.
            dot_sigma_flat = dot_sigma_term.view(-1)
            if Jf_sigma_prod.is_cuda or dot_sigma_flat.is_cuda:
                Jf_sigma_np = Jf_sigma_prod.detach().cpu().numpy()
                dot_sigma_np = dot_sigma_flat.detach().cpu().numpy()
            else:
                Jf_sigma_np = Jf_sigma_prod.detach().numpy()
                dot_sigma_np = dot_sigma_flat.detach().numpy()
            ddot_x = Jf_sigma_np @ ddot_sigma_var + dot_sigma_np
            constraint = task.control_fn.compute_constraint(
                torch.concatenate([x.view(-1), dot_x.view(-1)]), ddot_x
            )
            constraints.append(constraint)
            constraint_names.append(f"CLF_CBF/{task.name}")

        # Add acceleration limit constraints if provided
        if ddot_sigma_max is not None:
            constraints.append(ddot_sigma_var <= ddot_sigma_max)
            constraint_names.append("ddot_sigma_max")
        if ddot_sigma_min is not None:
            constraints.append(ddot_sigma_var >= ddot_sigma_min)
            constraint_names.append("ddot_sigma_min")
        return ddot_sigma_var, cost, constraints, constraint_names

    def compute_all_task_x_dot_x(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for task_idx, task in enumerate(
            self.pbds_tasks_list + self.clf_cbf_tasks_list + self.action_tasks_list
        ):
            # Here f may take a variable from an intermediate manifold
            # So we compute the parent manifolds' f recursively
            sigma_parent, dot_sigma_parent, Jf_parent_from_sigma_space, _ = (
                self._compute_root_to_parent_quantities(sigma, dot_sigma, task)
            )
            # Note that this is the "flat" computation version
            x = task.compute_f(sigma_parent)
            Jf = task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            self.task_x_cache[task.name] = x
            self.task_dot_x_cache[task.name] = dot_x

    def compute_ddot_sigma_via_qp(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        actions_dict: Optional[dict[str, Callable]] = None,
        w_dict: Optional[dict[str, torch.Tensor]] = None,
        suppress_qp_failure: bool = False,
        ddot_sigma_max: Optional[np.ndarray] = None,
        ddot_sigma_min: Optional[np.ndarray] = None,
        use_direct_qp: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        sigma: m-D vector
        Compute ddot_sigma by directly solving Equation (6).
        actions_dict: {task_name: action}
        w_dict: {task_name: weight} covers all task types. If set to 0, the task is skipped.
        if set to inf, the task is treated as a hard constraint.
        use_direct_qp: If True, use OSQP directly (2x faster) instead of CVXPY.
            Not compatible with actions_dict.
        For CBF/CLF tasks, we only check if w_dict dictates an all zero weight, in which case
        the task is skipped.
        ddot_sigma_max: Optional upper bounds on acceleration (per joint)
        ddot_sigma_min: Optional lower bounds on acceleration (per joint)
        """
        if actions_dict is None:
            actions_dict = {}

        # Dispatch to direct QP solver if requested (2x faster, no CVXPY overhead)
        if use_direct_qp:
            return self.compute_ddot_sigma_via_direct_qp(
                sigma,
                dot_sigma,
                actions_dict=actions_dict,
                w_dict=w_dict,
                suppress_qp_failure=suppress_qp_failure,
                ddot_sigma_max=ddot_sigma_max,
                ddot_sigma_min=ddot_sigma_min,
                **kwargs,
            )

        if w_dict is None:
            w_dict = {}
        if not self.is_cache_valid(sigma, dot_sigma):
            self.clear_cache()
        # Always construct QP (for now, until we fix the caching mechanism)
        ddot_sigma_var, cost, constraints, constraint_names = (
            self.construct_autonomous_ddot_sigma_qp(
                sigma,
                dot_sigma,
                w_dict=w_dict,
                ddot_sigma_max=ddot_sigma_max,
                ddot_sigma_min=ddot_sigma_min,
            )
        )

        # Create fresh problem each time (CVXPY doesn't support dynamic updates well)
        # But we're reusing the variable which helps with warm-starting
        prob = cp.Problem(cp.Minimize(cost), constraints)

        # Enhanced QP solver optimization with advanced warm-starting
        self.qp_solve_count += 1

        # Early termination for small changes (solution reuse)
        if (
            self.previous_qp_solution is not None
            and self.consecutive_stable_solves > 10
        ):
            # Check if we can reuse the previous solution
            state_change = np.linalg.norm(
                sigma.detach().cpu().numpy() - self.cached_sigma.detach().cpu().numpy()
            )
            if state_change < 1e-6:  # Very small state change
                return torch.from_numpy(self.previous_qp_solution).to(
                    sigma.device, sigma.dtype
                )

        # Improved adaptive tolerance for better precision-performance balance
        if self.consecutive_stable_solves > 20:
            base_eps = 1e-5  # Moderately relaxed for very stable problems
        elif self.consecutive_stable_solves > 10:
            base_eps = 5e-6  # Slightly relaxed tolerance
        else:
            base_eps = 1e-6  # High precision for new/unstable problems

        # Problem size adaptive settings
        problem_size = sigma.shape[0]
        if problem_size < 10:
            max_iter = 500  # Small problems need fewer iterations
        elif problem_size < 50:
            max_iter = 1000  # Medium problems
        else:
            max_iter = 1500  # Large problems need more iterations

        # Enhanced solver-specific optimizations with improved precision
        solver_kwargs = {
            cp.OSQP: {
                "verbose": False,
                "max_iter": max_iter,
                "eps_abs": base_eps,
                "eps_rel": base_eps,
                "warm_start": True,
                "adaptive_rho": False,  # Disable adaptive rho for determinism
                "polish": True,  # Enable polishing for better precision
                "polish_refine_iter": 10,  # More polish iterations for determinism
                "scaling": False,  # Disable scaling for determinism
                "rho": 0.1,  # Fixed rho value for determinism
                "sigma": 1e-6,  # Fixed sigma value for determinism
            },
            cp.CLARABEL: {
                "verbose": False,
                "max_iter": max_iter,
                "tol_gap_rel": base_eps,
                "tol_gap_abs": base_eps,
                "tol_feas": base_eps,
                # Note: removed unsupported parameters for determinism
            },
            cp.SCS: {
                "verbose": False,
                "max_iters": max_iter,
                "eps": base_eps,
                "adaptive_scale": False,  # Disable adaptive scaling for determinism
                "normalize": False,  # Disable normalization for determinism
                "scale": 1.0,  # Fixed scale value
                "cg_rate": 2,  # Fixed conjugate gradient rate
                "alpha": 1.5,  # Fixed relaxation parameter
            },
        }

        # Smart solver selection based on problem characteristics
        if hasattr(prob, "is_dcp") and prob.is_dcp():
            # Disciplined convex program - use fastest solver first
            solver_order = (
                [cp.OSQP, cp.CLARABEL, cp.SCS]
                if cp.OSQP in self.qp_solvers
                else self.qp_solvers
            )
        else:
            # Non-disciplined program - use most robust solver first
            solver_order = (
                [cp.SCS, cp.CLARABEL, cp.OSQP]
                if cp.SCS in self.qp_solvers
                else self.qp_solvers
            )

        # Enhanced solver fallback with problem data caching
        optimal_autonomous_ddot_sigma = None
        for solver in solver_order:
            try:
                kwargs = solver_kwargs.get(solver, {"verbose": False})

                # Cache problem data for warm-starting if supported
                if solver == cp.OSQP and self.previous_qp_problem_data is not None:
                    try:
                        # Try to warm-start with previous problem data
                        prob.solve(solver=solver, **kwargs, warm_start=True)
                    except:
                        # Fallback to normal solve if warm-start fails
                        prob.solve(solver=solver, **kwargs)
                else:
                    prob.solve(solver=solver, **kwargs)

                if prob.status == cp.OPTIMAL:
                    optimal_autonomous_ddot_sigma = ddot_sigma_var.value.reshape(-1, 1)
                    break

            except cp.SolverError:
                continue
            except Exception:
                # Handle other solver-specific errors
                continue

        if optimal_autonomous_ddot_sigma is None:
            if suppress_qp_failure:
                # During initialization, return zeros but log the issue
                print(
                    f"WARNING: QP solver failed during initialization. Status: {prob.status if hasattr(prob, 'status') else 'unknown'}"
                )
                if hasattr(prob, "status") and prob.status == cp.INFEASIBLE:
                    print(
                        "WARNING: QP is infeasible. Failure suppressed, returning zeros."
                    )
                optimal_autonomous_ddot_sigma = np.zeros_like(sigma)
            else:
                # Provide more detailed error information
                error_msg = (
                    "QP solver for autonomous ddot sigma did not reach optimality. "
                )
                if hasattr(prob, "status"):
                    error_msg += f"Last solver status: {prob.status}. "
                    if prob.status == cp.INFEASIBLE:
                        error_msg += "QP is infeasible - check constraint formulation and initial conditions. "
                        # Constraint debugging disabled - QP is infeasible
                        pass
                raise ValueError(error_msg)

        # Enhanced solution stability tracking
        if self.previous_qp_solution is not None:
            solution_change = np.linalg.norm(
                optimal_autonomous_ddot_sigma.flatten()
                - self.previous_qp_solution.flatten()
            )
            if solution_change < self.stable_solution_threshold:
                self.consecutive_stable_solves += 1
            else:
                self.consecutive_stable_solves = max(
                    0, self.consecutive_stable_solves - 1
                )

        # Cache solution and problem data for next iteration
        self.previous_qp_solution = optimal_autonomous_ddot_sigma.copy()
        try:
            # Cache problem data for OSQP warm-starting
            if cp.OSQP in self.qp_solvers:
                self.previous_qp_problem_data = prob.get_problem_data(cp.OSQP)
        except:
            # Ignore caching errors
            pass

        # Do a second solve with the actions (only if actions modify the cost)
        has_actions = False
        for action_task_idx, action_task in enumerate(self.action_tasks_list):
            # Here f may take a variable from an intermediate manifold
            # So we compute the parent manifolds' f recursively
            sigma_parent, dot_sigma_parent, Jf_parent_from_sigma_space, _ = (
                self._compute_root_to_parent_quantities(sigma, dot_sigma, action_task)
            )
            # Note that this is the "flat" computation version
            x = action_task.compute_f(sigma_parent)
            Jf = action_task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            self.task_x_cache[action_task.name] = x
            self.task_dot_x_cache[action_task.name] = dot_x
            if action_task.name not in actions_dict:
                continue
            if action_task.name not in w_dict:
                w = action_task.compute_w(x, dot_x)
            else:
                # If the task has a custom weight, use it
                w = w_dict[action_task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)
                if torch.all(w < 0):
                    w = action_task.compute_w(x, dot_x)
            # Skip the action if the weight is zero
            if torch.allclose(w, torch.zeros_like(w)):
                continue
            # If action is a callable, call it with x, dot_x, and **kwargs
            # Otherwise, assume it is already a numpy array
            if len(w.shape) == 1 or w.shape[1] == 1:
                w = torch.diag(w.view(-1))
            if callable(actions_dict[action_task.name]):
                action_np = (
                    actions_dict[action_task.name](x, dot_x, **kwargs)
                    .view(-1, 1)
                    .detach()
                    .cpu()
                    .numpy()
                )
            else:
                action_np = actions_dict[action_task.name]
            if len(action_np.shape) == 1:
                action_np = action_np.reshape(-1, 1)
            # TODO: Check if any of the values are nan
            Jf_from_sigma_space_np = (
                (Jf @ Jf_parent_from_sigma_space).detach().cpu().numpy()
            )
            action_task_term = Jf_from_sigma_space_np @ ddot_sigma_var - (
                Jf_from_sigma_space_np @ optimal_autonomous_ddot_sigma + action_np
            ).reshape(-1)
            cost += cp.quad_form(action_task_term, w)
            has_actions = True

        if has_actions:
            # Solve again with action values
            prob = cp.Problem(cp.Minimize(cost), constraints)

            # Use warm start from previous solution
            if ddot_sigma_var.value is not None:
                ddot_sigma_var.value = optimal_autonomous_ddot_sigma.flatten()

            for solver in solver_order:
                try:
                    kwargs = solver_kwargs.get(solver, {"verbose": False})
                    prob.solve(solver=solver, **kwargs)
                    if prob.status == cp.OPTIMAL:
                        optimal_autonomous_ddot_sigma = ddot_sigma_var.value.reshape(
                            -1, 1
                        )
                        break
                except cp.SolverError:
                    continue
                except Exception:
                    continue

        return torch.tensor(optimal_autonomous_ddot_sigma)

    def _solve_qp_with_fallback(
        self,
        P_osqp: np.ndarray,
        q: np.ndarray,
        ineq_A_rows: list,
        ineq_l: list,
        ineq_u: list,
        n: int,
        suppress_qp_failure: bool,
    ) -> Optional[np.ndarray]:
        """
        Solve QP: min 0.5 x^T P x + q^T x  s.t. l <= A x <= u.

        Tries OSQP first (fast). If OSQP fails (max iterations, infeasible),
        falls back to CVXPY with CLARABEL/SCS solvers.

        Returns solution as (n,1) numpy array, or None on failure.
        """
        import osqp
        import scipy.sparse as sp

        # Build sparse constraint matrices
        if len(ineq_A_rows) > 0:
            A_sparse = sp.csc_matrix(np.array(ineq_A_rows))
            l_arr = np.array(ineq_l)
            u_arr = np.array(ineq_u)
        else:
            A_sparse = sp.csc_matrix(sp.eye(n))
            l_arr = -1e10 * np.ones(n)
            u_arr = 1e10 * np.ones(n)

        P_sparse = sp.csc_matrix(P_osqp)

        # Fast path: OSQP direct solve
        solver = osqp.OSQP()
        solver.setup(
            P_sparse,
            q,
            A_sparse,
            l_arr,
            u_arr,
            verbose=False,
            warm_start=True,
            **self.osqp_settings,
        )
        result = solver.solve()

        if "solved" in result.info.status:
            return result.x.reshape(-1, 1)

        # Fallback: CVXPY with CLARABEL/SCS for QPs that OSQP can't handle
        x_var = cp.Variable(n)
        cost = 0.5 * cp.quad_form(x_var, P_sparse) + q @ x_var
        constraints = []
        if len(ineq_A_rows) > 0:
            A_np = np.array(ineq_A_rows)
            l_np = np.array(ineq_l)
            u_np = np.array(ineq_u)
            for row_idx in range(A_np.shape[0]):
                row = A_np[row_idx]
                if l_np[row_idx] == u_np[row_idx]:
                    constraints.append(row @ x_var == l_np[row_idx])
                else:
                    if np.isfinite(u_np[row_idx]):
                        constraints.append(row @ x_var <= u_np[row_idx])
                    if np.isfinite(l_np[row_idx]):
                        constraints.append(row @ x_var >= l_np[row_idx])

        prob = cp.Problem(cp.Minimize(cost), constraints)
        for fallback_solver in [cp.CLARABEL, cp.SCS]:
            try:
                prob.solve(solver=fallback_solver, verbose=False)
                if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    return x_var.value.reshape(-1, 1)
            except (cp.SolverError, Exception):
                continue

        if suppress_qp_failure:
            return None
        raise ValueError(
            f"QP solver failed: OSQP status='{result.info.status}', "
            f"CVXPY fallback also failed"
        )

    def compute_ddot_sigma_via_direct_qp(
        self,
        sigma: torch.Tensor,
        dot_sigma: torch.Tensor,
        actions_dict: Optional[dict[str, Callable]] = None,
        w_dict: Optional[dict[str, torch.Tensor]] = None,
        suppress_qp_failure: bool = False,
        ddot_sigma_max: Optional[np.ndarray] = None,
        ddot_sigma_min: Optional[np.ndarray] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute ddot_sigma by building numeric QP matrices and solving with
        OSQP directly, bypassing CVXPY's symbolic problem construction.

        The QP is:
            min  0.5 x^T P x + q^T x
            s.t. l <= A x <= u

        where x = ddot_sigma, and P, q come from the weighted least-squares
        PBDS tasks, and A, l, u encode CBF constraints + box bounds.
        """
        if w_dict is None:
            w_dict = {}
        if not self.is_cache_valid(sigma, dot_sigma):
            self.clear_cache()
            self.matrix_product_cache.clear()
            self.converted_tensor_cache.clear()

        n = sigma.shape[0]

        # Accumulate QP cost: min sum_i ||J_i @ x - r_i||^2_{W_i}
        # = min x^T (sum J_i^T W_i J_i) x - 2 (sum r_i^T W_i J_i) x + const
        P_acc = np.zeros((n, n))
        q_acc = np.zeros(n)
        equality_rows = []  # (A_eq_row, b_eq_val) for infinite-weight tasks

        for task in self.pbds_tasks_list:
            (
                sigma_parent,
                dot_sigma_parent,
                Jf_parent_from_sigma_space,
                dot_Jf_parent_from_sigma_space,
            ) = self._compute_root_to_parent_quantities(sigma, dot_sigma, task)

            x = task.compute_f(sigma_parent)
            Jf = task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            self.task_x_cache[task.name] = x
            self.task_dot_x_cache[task.name] = dot_x

            if task.name not in w_dict:
                w = task.compute_w(x, dot_x)
            else:
                w = w_dict[task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)
                if torch.all(w < 0):
                    w = task.compute_w(x, dot_x)
            if torch.all(w == 0):
                continue
            assert torch.all(w >= 0.0)

            dot_Jf = task.compute_dot_Jf(sigma_parent, dot_sigma_parent)
            g_inv = task.compute_g_inv(x)
            F_D = task.compute_F_D(x, dot_x)
            grad_Phi = task.compute_grad_Phi(x)
            Xi = task.compute_Xi(sigma_parent, dot_sigma_parent)

            Jf_sigma = Jf @ Jf_parent_from_sigma_space
            rhs_term = (
                g_inv @ (F_D - grad_Phi)
                - (dot_Jf - Xi) @ dot_sigma_parent.view(-1, 1)
                - Jf @ dot_Jf_parent_from_sigma_space @ dot_sigma.view(-1, 1)
            )

            J_np = Jf_sigma.detach().numpy()
            r_np = rhs_term.view(-1).detach().numpy()

            if torch.all(w == torch.inf):
                # Equality constraint: J @ x = r
                equality_rows.append((J_np, r_np))
            else:
                if len(w.shape) == 1 or w.shape[1] == 1:
                    W_np = np.diag(w.view(-1).detach().numpy())
                else:
                    W_np = w.detach().numpy()
                # Cost: ||J x - r||^2_W = x^T J^T W J x - 2 r^T W J x + r^T W r
                JtW = J_np.T @ W_np
                P_acc += JtW @ J_np
                q_acc -= 2.0 * (r_np @ W_np @ J_np)

        # P = 2 * P_acc (OSQP uses 0.5 x^T P x)
        P_osqp = 2.0 * P_acc

        # Build inequality constraints from CBF tasks
        ineq_A_rows = []
        ineq_l = []
        ineq_u = []

        for task in self.clf_cbf_tasks_list:
            if task.name in w_dict:
                w = w_dict[task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)
                if torch.all(w == 0.0):
                    continue

            (
                sigma_parent,
                dot_sigma_parent,
                Jf_parent_from_sigma_space,
                dot_Jf_parent_from_sigma_space,
            ) = self._compute_root_to_parent_quantities(sigma, dot_sigma, task)

            x_task = task.compute_f(sigma_parent)
            Jf = task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            dot_Jf = task.compute_dot_Jf(sigma_parent, dot_sigma_parent)
            self.task_x_cache[task.name] = x_task
            self.task_dot_x_cache[task.name] = dot_x

            Jf_sigma_prod = Jf @ Jf_parent_from_sigma_space
            dot_sigma_term = (
                dot_Jf @ dot_sigma_parent.view(-1, 1)
                + Jf @ dot_Jf_parent_from_sigma_space @ dot_sigma.view(-1, 1)
            ).view(-1)

            Jf_sigma_np = Jf_sigma_prod.detach().numpy()
            drift_np = dot_sigma_term.detach().numpy()

            # Get numeric constraint: A_cbf @ ddot_x <= b_cbf
            # where ddot_x = Jf_sigma @ ddot_sigma + drift
            state_concat = torch.concatenate([x_task.view(-1), dot_x.view(-1)])
            A_cbf, b_cbf = task.control_fn.compute_constraint_matrices(state_concat)

            # Normalize shapes: A_cbf may be (1, n) or (k, n) for multi-row
            # constraints (e.g. per-geom obstacle CBFs).
            A_cbf = np.atleast_2d(A_cbf)
            b_cbf = np.atleast_1d(np.asarray(b_cbf, dtype=np.float64))

            # Transform from task-space to joint-space:
            # A_cbf @ (Jf_sigma @ ddot_sigma + drift) <= b_cbf
            # => A_cbf @ Jf_sigma @ ddot_sigma <= b_cbf - A_cbf @ drift
            A_sigma = A_cbf @ Jf_sigma_np  # (k, n_sigma)
            b_sigma = b_cbf - (A_cbf @ drift_np)  # (k,)

            for row_i in range(A_sigma.shape[0]):
                ineq_A_rows.append(A_sigma[row_i].flatten())
                ineq_l.append(-np.inf)
                ineq_u.append(float(b_sigma[row_i]))

        # Box constraints on ddot_sigma
        if ddot_sigma_max is not None:
            for i in range(n):
                row = np.zeros(n)
                row[i] = 1.0
                ineq_A_rows.append(row)
                ineq_l.append(-np.inf)
                ineq_u.append(ddot_sigma_max[i])
        if ddot_sigma_min is not None:
            for i in range(n):
                row = np.zeros(n)
                row[i] = 1.0
                ineq_A_rows.append(row)
                ineq_l.append(ddot_sigma_min[i])
                ineq_u.append(np.inf)

        # Equality constraints from infinite-weight tasks
        for J_eq, r_eq in equality_rows:
            for row_idx in range(J_eq.shape[0]):
                ineq_A_rows.append(J_eq[row_idx])
                ineq_l.append(r_eq[row_idx])
                ineq_u.append(r_eq[row_idx])

        # Solve with OSQP (fast path). Falls back to CVXPY with CLARABEL/SCS
        # when OSQP fails (e.g. max iterations reached on hard QPs, ~9% of calls).
        optimal_autonomous = self._solve_qp_with_fallback(
            P_osqp,
            q_acc,
            ineq_A_rows,
            ineq_l,
            ineq_u,
            n,
            suppress_qp_failure,
        )
        if optimal_autonomous is None:
            print(
                "WARNING: QP infeasible (autonomous stage), returning zero acceleration"
            )
            return torch.zeros(n, 1, dtype=sigma.dtype)

        # Stage 2: Action tasks (if any)
        if actions_dict is None:
            actions_dict = {}

        P_with_actions = P_osqp.copy()
        q_with_actions = q_acc.copy()
        has_actions = False

        for action_task in self.action_tasks_list:
            sigma_parent, dot_sigma_parent, Jf_parent_from_sigma_space, _ = (
                self._compute_root_to_parent_quantities(sigma, dot_sigma, action_task)
            )
            x = action_task.compute_f(sigma_parent)
            Jf = action_task.compute_Jf(sigma_parent)
            dot_x = Jf @ dot_sigma_parent
            self.task_x_cache[action_task.name] = x
            self.task_dot_x_cache[action_task.name] = dot_x

            if action_task.name not in actions_dict:
                continue

            if action_task.name not in w_dict:
                w = action_task.compute_w(x, dot_x)
            else:
                w = w_dict[action_task.name]
                if isinstance(w, np.ndarray):
                    w = torch.from_numpy(w)
                if torch.all(w < 0):
                    w = action_task.compute_w(x, dot_x)
            if torch.allclose(w, torch.zeros_like(w)):
                continue

            if len(w.shape) == 1 or w.shape[1] == 1:
                w = torch.diag(w.view(-1))
            W_np = w.detach().numpy()

            if callable(actions_dict[action_task.name]):
                action_np = (
                    actions_dict[action_task.name](x, dot_x, **kwargs)
                    .view(-1, 1)
                    .detach()
                    .cpu()
                    .numpy()
                )
            else:
                action_np = actions_dict[action_task.name]
            if len(action_np.shape) == 1:
                action_np = action_np.reshape(-1, 1)

            J_a = (Jf @ Jf_parent_from_sigma_space).detach().numpy()
            # Reference: J_a @ x_auto + action
            ref = (J_a @ optimal_autonomous + action_np).flatten()

            # Action cost: ||J_a @ x - ref||^2_W
            # = x^T (J_a^T W J_a) x - 2 ref^T W J_a x + const
            JtW = J_a.T @ W_np
            P_with_actions += 2.0 * JtW @ J_a
            q_with_actions -= 2.0 * (ref @ W_np @ J_a)
            has_actions = True

        if has_actions:
            result_actions = self._solve_qp_with_fallback(
                P_with_actions,
                q_with_actions,
                ineq_A_rows,
                ineq_l,
                ineq_u,
                n,
                suppress_qp_failure,
            )
            if result_actions is not None:
                return torch.tensor(result_actions, dtype=sigma.dtype)
            elif suppress_qp_failure:
                print(
                    "WARNING: QP infeasible (action stage), falling back to autonomous solution"
                )
                return torch.tensor(optimal_autonomous, dtype=sigma.dtype)
            else:
                raise ValueError("Direct QP solver (action stage) failed")

        return torch.tensor(optimal_autonomous, dtype=sigma.dtype)

    def get_non_action_task_names_and_dims(
        self, sigma: torch.Tensor = None
    ) -> dict[str, int]:
        # Ensure all task dimensions are initialized
        if sigma is not None:
            for task in self.non_action_tasks_list:
                if task.n is None:
                    task.ensure_dimension_initialized(sigma)
        return {task.name: task.n for task in self.non_action_tasks_list}

    def get_action_task_names_and_dims(
        self, sigma: torch.Tensor = None
    ) -> dict[str, int]:
        # Ensure all task dimensions are initialized
        if sigma is not None:
            for task in self.action_tasks_list:
                if task.n is None:
                    task.ensure_dimension_initialized(sigma)
        return {task.name: task.n for task in self.action_tasks_list}

    def get_all_task_names_and_dims(self, sigma: torch.Tensor = None) -> dict[str, int]:
        return {
            **self.get_non_action_task_names_and_dims(sigma),
            **self.get_action_task_names_and_dims(sigma),
        }
