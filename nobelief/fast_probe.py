"""Evaluate the ridge probe and apply its implicit gradient using one factorization."""

import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve
import torch


class _RidgeScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, targets, ridge_strength, solve_dtype, stats):
        x = features.detach().cpu().numpy().astype(solve_dtype, copy=True)
        y = targets.detach().cpu().numpy().astype(solve_dtype, copy=True)
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)

        n, width = x.shape
        syrk = blas.get_blas_funcs("syrk", (x,))
        covariance = syrk(1 / n, x.T, lower=True)
        variance = covariance.diagonal().mean()
        diagonal = np.diag_indices(width)
        covariance[diagonal] += ridge_strength * max(variance, 1e-12)
        factor = cho_factor(covariance, lower=True, overwrite_a=True, check_finite=False)
        weights = cho_solve(factor, (x.T @ y) / n, check_finite=False)
        residual = y - x @ weights
        total_variance = max(np.vdot(y, y) / n, 1e-12)
        score = 1 - np.vdot(residual, residual) / (n * total_variance)
        if stats is not None:
            value = float(score)
            if not -1e-10 <= value <= 1 + 1e-10:
                raise FloatingPointError(f"Invalid in-sample ridge R2: {value}")
            stats["minimum_probe_r2"] = min(stats["minimum_probe_r2"], value)
            stats["maximum_probe_r2"] = max(stats["maximum_probe_r2"], value)

        # Solve the adjoint system with the same factor. All gradient products
        # use the belief dimension rather than forming a covariance derivative.
        adjoint = cho_solve(factor, (x.T @ residual) / n, check_finite=False)
        gradient = (residual - x @ adjoint) @ weights.T + residual @ adjoint.T
        if variance >= 1e-12:
            gradient -= (2 * ridge_strength * np.vdot(adjoint, weights) / width) * x
        gradient -= gradient.mean(axis=0)
        gradient *= 2 / (n * total_variance)
        ctx.save_for_backward(torch.from_numpy(gradient).to(dtype=features.dtype).to(features.device))
        return torch.tensor(score, dtype=features.dtype).to(features.device)

    @staticmethod
    def backward(ctx, grad_score):
        (gradient,) = ctx.saved_tensors
        return grad_score * gradient, None, None, None, None


def fast_ridge_r2(features, targets, *, ridge_strength, solve_dtype=np.float64, stats=None):
    return _RidgeScore.apply(features, targets, ridge_strength, solve_dtype, stats)
