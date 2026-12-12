"""Build a standalone HTML browser for the repository's published runs."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from summarize import BELIEF_SPLITS, METHODS, NETWORKS, SOURCES, TARGETS, WEIGHTINGS, read_result, scores


ROOT = Path(__file__).resolve().parent


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def parameter_count(config: dict) -> int:
    """Count model parameters without requiring PyTorch in the static site build."""
    width, hidden = config["d_model"], config["d_mlp"]
    heads = config["n_heads"] * config["d_head"]
    bias = int(config["bias"])
    embeddings = width * (config["vocab"] + 1 + (0 if config["rope"] else config["context"]))
    readout = (width + bias) * config["vocab"]
    norm = width * (1 + bias) if config["layernorm"] else 0
    block = (width + bias) * 3 * heads + (heads + bias) * width + norm
    if config["mlp"]:
        block += (width + bias) * hidden + (hidden + bias) * width + norm
    return embeddings + config["n_layers"] * block + norm + readout


def probe_data(result, method, weighting):
    """Index the same splits and length profiles by source, network and target."""
    data = {}
    for source, field in SOURCES.items():
        if source == "after_ln" and not result["config"].get("layernorm", True):
            continue
        fit = scores(result[field] if field else result, method)
        data[source] = {}
        for network, net in NETWORKS.items():
            targets = {}
            for target, name in TARGETS.items():
                targets[target] = {
                    "scores": [fit[f"{net}{prefix}{name}r2_{weighting}"] for _, prefix in BELIEF_SPLITS],
                    "per_length": [fit[f"{net}{prefix}{name}r2_by_position_{weighting}"]
                                   for prefix in ("", "position_specific_")],
                }
            data[source][network] = targets
    return data


def build_data() -> dict:
    tracked = set(git("ls-files", "-z", "--", "runs", "ablations").split("\0"))
    groups = {}
    for path in sorted(tracked):
        relative = Path(path)
        if not re.fullmatch(r"s[0-9]+\.json", relative.name) or "mps" in relative.parts:
            continue
        checkpoint = relative.with_suffix(".pt").as_posix()
        if checkpoint not in tracked:
            raise ValueError(f"{path}: matching checkpoint is not tracked")
        result = read_result(ROOT / path)
        training = dict(result["training_settings"])
        seed = training.pop("seed")
        # Earlier checkpoints omit the enabled-by-default biases, MLPs and LayerNorm.
        config = {"bias": True, "mlp": True, "layernorm": True, "linear_attention": False,
                  "bos_visible": True, **result["config"]}
        settings = {"config": config, "training": training, "step": result["step"], "probe": result["probe_settings"]}
        # Only combine seeds when model, training, and probe settings agree.
        group = groups.setdefault(json.dumps(settings, sort_keys=True), {**settings, "runs": []})
        if any(run["seed"] == seed for run in group["runs"]):
            raise ValueError(f"{path}: duplicate seed in this model and training configuration")
        run = {"seed": seed, "path": path, "test_kl": result["test_kl"], "fits": {}}
        for _, method in METHODS:
            run["fits"][method] = {w: probe_data(result, method, w) for w in WEIGHTINGS}
        group["runs"].append(run)
    if not groups:
        raise ValueError("No published runs found.")
    for group in groups.values():
        group["parameters"] = parameter_count(group["config"])
    return {"revision": git("rev-parse", "HEAD").strip(), "groups": list(groups.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path to the generated HTML file")
    output = parser.parse_args().output
    data = json.dumps(build_data(), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "docs" / "results.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__RESULTS_DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
