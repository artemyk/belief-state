"""Reproduce the held-out length-16 affine and nonlinear readouts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import mrrxor
from model import Config, Transformer
from ridge import fit_ridge, metrics


@torch.inference_mode()
def collect(model, histories):
    raw_states, normalized = [], []

    def capture_raw(_module, inputs):
        raw_states.append(inputs[0][:, -1].double().numpy())

    hook = model.ln_final.register_forward_pre_hook(capture_raw)
    try:
        for start in range(0, len(histories), 1024):
            batch = histories[start:start + 1024]
            # This target token is discarded by forward. Its position predicts after all 16 bits.
            tokens = torch.from_numpy(np.column_stack((batch, np.zeros(len(batch), dtype=np.int64)))).long()
            _, features = model(tokens, features=True)
            normalized.append(features[:, -1].double().numpy())
    finally:
        hook.remove()
    return np.concatenate(raw_states), np.concatenate(normalized)


def nonlinear_probe(features, belief, weights, split, steps, seed=20261204):
    train, val, test = split
    x = torch.from_numpy(features).float()
    y = torch.from_numpy(belief).float()
    w = torch.from_numpy(weights).float()
    fit_weights = w[train] / w[train].sum()
    mean = fit_weights @ x[train]
    x = x - mean
    scale = (fit_weights @ x[train].square()).clamp_min(1e-12).sqrt()
    x = x / scale
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 128), torch.nn.GELU(),
                              torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, y.shape[-1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best = float("inf")
    best_state = None
    for step in range(1, steps + 1):
        ids = train[torch.multinomial(fit_weights, 256, replacement=True, generator=generator).numpy()]
        loss = (net(x[ids]) - y[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                error = (net(x[val]) - y[val]).square().sum(dim=-1)
                score = float(w[val] @ error / w[val].sum())
                if score < best:
                    best = score
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.inference_mode():
        prediction = net(x[test]).double().numpy()
    return metrics(belief[test], prediction, weights[test])


def audit(checkpoint, histories, belief, process, split, nonlinear_steps):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = Transformer(Config(**state["config"])).eval()
    model.load_state_dict(state["model"])
    raw, normalized = collect(model, histories)
    width = model.cfg.d_model
    final_norm = normalized[:, -width:]
    with torch.inference_mode():
        logits = model.unembed(torch.as_tensor(final_norm).float()).double().numpy()
    logit = logits[:, 1] - logits[:, 0]
    true_probability = mrrxor.next_token_probabilities(mrrxor.transition_tensor(.05),
                                                      torch.from_numpy(belief)).numpy()[:, 1]
    bit = histories[:, -1]
    sites = {"final_raw": raw, "final_normalized": final_norm, "all_normalized": normalized}
    sites["all_with_raw"] = np.column_stack((normalized, raw))
    sites.update({f"normalized_into_block_{i+1}": normalized[:, i*width:(i+1)*width]
                  for i in range(model.cfg.n_layers)})
    sites["bit_plus_model_logit"] = np.column_stack((bit, logit))
    sites["bit_plus_bayes_logit"] = np.column_stack((bit, np.log(true_probability / (1 - true_probability))))
    test = split[-1]
    result = {"step": state["step"], "test_kl": state["test_kl"], "checkpoint": str(checkpoint),
              "mode": state["args"].get("penalty_mode"), "weight": state["args"].get("penalty_weight")}
    for label, weights in [("process", process), ("uniform", np.ones(len(process)))]:
        result[label] = {}
        for name, x in sites.items():
            prediction, _, ridge = fit_ridge(x, belief, weights, split)
            report = metrics(belief[test], prediction[test], weights[test])
            report["ridge"] = ridge
            result[label][name] = report
    if nonlinear_steps:
        result["nonlinear_process"] = {
            name: nonlinear_probe(sites[name], belief, process, split, nonlinear_steps)
            for name in ("final_raw", "final_normalized", "all_normalized")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--nonlinear-steps", type=int, default=4000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(HERE / "data/probe_population.npz") as data:
        histories, beliefs, weights = (data[key] for key in ("histories", "beliefs", "probability"))
        split = tuple(data[key] for key in ("train", "validation", "test"))
    result = audit(args.checkpoint, histories, beliefs, weights, split, args.nonlinear_steps)
    report = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
