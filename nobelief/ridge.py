"""Standardized affine ridge regression for the fixed MRRXOR probe split."""

import numpy as np


def fit_ridge(x_fit, target, weights, split, x_ref=None):
    """Standardized ridge with unpenalized intercept, penalty chosen by pooled validation MSE."""
    train, validation, _ = split
    if x_ref is None:
        x_ref = x_fit
    ws = weights[train] / weights[train].sum()
    x_mean = ws @ x_fit[train]
    y_mean = ws @ target[train]
    train_x = x_fit[train] - x_mean
    scale = np.sqrt(ws @ (train_x ** 2))
    keep = scale > 1e-8
    train_x = train_x[:, keep] / scale[keep]
    val_x = (x_fit[validation][:, keep] - x_mean[keep]) / scale[keep]
    gram = train_x.T @ (ws[:, None] * train_x)
    rhs = train_x.T @ (ws[:, None] * (target[train] - y_mean))
    eigenvalues, vectors = np.linalg.eigh(gram)
    penalties = np.r_[0., np.logspace(-9, 0, 19)]
    numer = vectors.T @ rhs
    denom = eigenvalues.clip(1e-12)[:, None, None] + penalties[None, None, :]
    transformed = (val_x @ vectors) @ (numer[:, :, None] / denom).reshape(len(eigenvalues), -1)
    val_prediction = transformed.reshape(len(validation), target.shape[1], len(penalties)) + y_mean[None, :, None]
    average_val = np.average(((val_prediction - target[validation, :, None]) ** 2).sum(axis=1),
                             axis=0, weights=weights[validation])
    best = average_val.argmin()
    coeff = vectors @ (numer / denom[:, :, best])
    prediction = ((x_ref[:, keep] - x_mean[keep]) / scale[keep]) @ coeff + y_mean
    return prediction, float(average_val[best]), float(penalties[best])

def metrics(target, prediction, weights):
    squared_error = (prediction - target) ** 2
    var = np.average((target - np.average(target, axis=0, weights=weights)) ** 2,
                     axis=0, weights=weights)
    mse = np.average(squared_error, axis=0, weights=weights)
    return dict(pooled_r2=1 - float(mse.sum() / var.sum()),
                per_state_r2=(1 - mse / var).tolist(),
                pooled_abc_r2=1 - float(mse[:3].sum() / var[:3].sum()),
                pooled_mse=float(mse.sum()), pooled_variance=float(var.sum()))
