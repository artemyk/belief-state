"""Reproduce the pooled, partial, and length-conditioned belief probes and affine bounds."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrrxor
from model import Config, Transformer
from probing import fit_ridge_cv, position_grams, ridge_path, split, trajectories, weighted_r2


def select_ridge(fit, validation, width):
    candidates = ridge_path(fit, width)
    target_width = candidates.shape[-1]
    target = -torch.eye(target_width, dtype=fit.dtype).expand(len(candidates), -1, -1)
    residual_map = torch.cat((candidates, target), dim=1)
    errors = (residual_map * (validation @ residual_map)).sum(dim=(1, 2))
    return ridge_path(fit + validation, width)[errors.argmin()]


def affine_ceiling(xtrain, xtest, ytrain, ytest):
    # QR preserves the residual norm. SVD of the small factor avoids forming normal equations.
    def compact(x, y):
        x, y = x.flatten(0, 1), y.flatten(0, 1)
        return torch.linalg.qr(torch.column_stack((torch.ones_like(y[:, 0]), x, y)), mode="r")[1]

    width = xtrain.shape[-1] + 1
    train, test = compact(xtrain, ytrain), compact(xtest, ytest)
    variance = (ytest - ytest.mean((0, 1))).square().sum()
    report = {}
    for label, rows in (("train_fit", train), ("test_oracle", test)):
        u, s, vh = torch.linalg.svd(rows[:width, :width], full_matrices=False)
        target = u.T @ rows[:width, width:]
        report[label] = []
        for rcond in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
            keep = s > s[0] * rcond
            coefficients = vh[keep].T @ (target[keep] / s[keep, None])
            error = (test[:, :width] @ coefficients - test[:, width:]).square().sum()
            report[label].append({"rcond": rcond, "rank": int(keep.sum()), "r2": float(1 - error / variance)})
    return report


@torch.inference_mode()
def evaluate(checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    config = Config(**state["config"])
    model = Transformer(config).eval()
    model.load_state_dict(state["model"])
    transition = mrrxor.transition_tensor(state["args"]["eps"])
    tokens, weights = trajectories(transition, config.context, "process", 8192, 0)
    weights = weights.double()
    test = split(len(tokens), .2, 0)
    beliefs = mrrxor.beliefs(transition, tokens)[:, 1:-1]
    outputs = [model(x, features=True) for x in tokens.split(512)]
    features = torch.cat([h[:, 1:] for _, h in outputs])
    logits = torch.cat([z[:, 1:] for z, _ in outputs]).double()
    del outputs
    log_odds = logits[..., 1] - logits[..., 0]
    controls = torch.stack((torch.ones_like(log_odds), tokens[:, :-1], log_odds), dim=-1)
    xtrain, xtest = features[~test].double(), features[test].double()
    del features
    ytrain, ytest = beliefs[~test], beliefs[test]
    width = xtrain.shape[-1]
    row_weights = weights[test, None].expand(-1, beliefs.shape[1]).flatten()

    def score(prediction):
        return weighted_r2(ytest.flatten(0, 1), prediction.reshape(-1, beliefs.shape[-1]), row_weights)

    grams = position_grams(xtrain, ytrain, weights[~test])
    coeff, alpha = fit_ridge_cv(grams, width, [beliefs.shape[-1]])
    report = {"step": state["step"], "shared_affine_r2": score(xtest @ coeff[1:] + coeff[0]),
              "shared_ridge_penalty": alpha[0], "least_squares": affine_ceiling(xtrain, xtest, ytrain, ytest)}

    validation = split(len(xtrain), .2, 1)
    val_grams = position_grams(xtrain[validation], ytrain[validation], weights[~test][validation])
    fit_grams = grams - val_grams
    shared = select_ridge(fit_grams.sum(0), val_grams.sum(0), width)
    by_length = torch.stack([select_ridge(f, v, width) for f, v in zip(fit_grams, val_grams)])
    length_predictions = torch.einsum("ntd,tdk->ntk", xtest, by_length[:, 1:]) + by_length[:, 0]
    report.update(shared_r2_matched_validation=score(xtest @ shared[1:] + shared[0]),
                  separate_length_readouts_r2=score(length_predictions))

    ctrain, ctest = controls[~test].flatten(0, 1), controls[test].flatten(0, 1)
    weighted_controls = ctrain.T * weights[~test, None].expand(-1, beliefs.shape[1]).flatten()
    covariance = weighted_controls @ ctrain
    feature_fit = torch.linalg.solve(covariance, weighted_controls @ xtrain.flatten(0, 1))
    target_fit = torch.linalg.solve(covariance, weighted_controls @ ytrain.flatten(0, 1))
    control_prediction = ctest @ target_fit
    remainder = ytest.flatten(0, 1) - control_prediction
    report["control_only_r2"] = score(control_prediction)
    xtrain.flatten(0, 1).addmm_(ctrain, feature_fit, alpha=-1)
    ytrain.flatten(0, 1).addmm_(ctrain, target_fit, alpha=-1)
    coeff, _ = fit_ridge_cv(position_grams(xtrain, ytrain, weights[~test]), width, [beliefs.shape[-1]])
    residual_features = xtest.flatten(0, 1).addmm_(ctest, feature_fit, alpha=-1)
    residual_prediction = residual_features @ coeff[1:] + coeff[0]
    control_error = row_weights @ remainder.square().sum(1)
    residual_error = row_weights @ (remainder - residual_prediction).square().sum(1)
    report["partial_r2"] = float(1 - residual_error / control_error)
    report["combined_r2"] = score(control_prediction + residual_prediction)

    test_tokens, bayes = mrrxor.test_set(transition, config.context)
    report["test_kl"] = mrrxor.kl_to_model(bayes, torch.cat([model(x) for x in test_tokens.split(512)]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = json.dumps(evaluate(args.checkpoint), indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
