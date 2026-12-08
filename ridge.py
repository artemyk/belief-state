"""Cross-validated affine ridge probes on weighted fitting data."""
from concurrent.futures import ThreadPoolExecutor

import torch


ALPHAS = torch.logspace(-8, 1, 19, dtype=torch.float64)


def ridge_path(gram: torch.Tensor, n_features: int) -> torch.Tensor:
    """Affine coefficients for each alpha. gram is the weighted Gram matrix of [1, features, targets]."""
    moment = gram / gram[0, 0]
    mean = moment[0, 1:]
    cov = moment[1:, 1:] - torch.outer(mean, mean)
    values, vectors = torch.linalg.eigh(cov[:n_features, :n_features])
    values = values.clamp_min(0)
    scale = values.mean()
    slopes = gram.new_zeros(len(ALPHAS), n_features, len(mean) - n_features)
    if scale > 0:
        projected = vectors.T @ cov[:n_features, n_features:]
        slopes = vectors @ (projected / (values + ALPHAS[:, None] * scale)[:, :, None])
    intercepts = mean[n_features:] - mean[:n_features] @ slopes
    return torch.cat((intercepts[:, None, :], slopes), 1)


def position_grams(x, y, weights):
    """Weighted Gram matrices of [1, features, targets], one per position.

    x and y have shape (training trajectories, positions, coordinates); weights has one entry per trajectory.
    These statistics can be reused for overlapping sets of fitting positions.
    """
    grams = []
    for position in range(x.shape[1]):
        features, targets = x[:, position], y[:, position]
        rows = torch.cat((torch.ones_like(features[:, :1]), features, targets), 1)
        rows *= weights.sqrt()[:, None]
        grams.append(rows.T @ rows)
    return torch.stack(grams)


def fit_ridge_cv(grams, n_features, target_sizes):
    """Choose alpha by mean weighted MSE on the supplied folds, then refit on all supplied positions.

    Each target block, described by target_sizes, selects its own alpha. The per-position Gram matrices
    suffice both to fit ridge and to evaluate validation error without predictions for every alpha.
    """
    if len(grams) == 1:
        # A single fitting trajectory at one position has only an intercept.
        return ridge_path(grams[0], n_features)[0], [float(ALPHAS[0])] * len(target_sizes)
    total = grams.sum(0)
    negative_identity = -torch.eye(sum(target_sizes), dtype=grams.dtype, device=grams.device)
    negative_identity = negative_identity.expand(len(ALPHAS), -1, -1)

    def fold_error(validation):
        coef = ridge_path(total - validation, n_features)
        # [1, x, y] @ residual_map equals prediction minus target.
        residual_map = torch.cat((coef, negative_identity), 1)
        squared_error = (residual_map * (validation @ residual_map)).sum(1)
        errors = torch.stack([block.sum(1) for block in squared_error.split(target_sizes, 1)], 1)
        return errors / validation[0, 0]

    cv_error = grams.new_zeros(len(ALPHAS), len(target_sizes))
    workers = min(4, torch.get_num_threads(), len(grams))
    # Larger shared fits benefit from parallel eigensolves. Keep the short per-position fits
    # serial so they can be run concurrently across lengths.
    if len(grams) >= 8 and n_features >= 64 and grams.device.type == "cpu" and workers > 1 and not grams.requires_grad:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for error in pool.map(fold_error, grams):
                cv_error += error
    else:
        for validation in grams:
            cv_error += fold_error(validation)
    cv_error /= len(grams)
    best = cv_error.argmin(0).tolist()
    final = ridge_path(total, n_features)
    coefficients = torch.cat([block[k] for block, k in zip(final.split(target_sizes, 2), best)], 1)
    return coefficients, [float(ALPHAS[k]) for k in best]
