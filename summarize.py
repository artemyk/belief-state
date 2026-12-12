"""Validate the probe results runs/<model>/eps<eps>/s<seed>.json and print Markdown tables to standard output.
Checkpoint hashes must match the accompanying .pt files. All runs must use the same probe settings; within each
table row, the model and training settings must also agree, apart from the training seed.
Tables include forecast KL, shared and position-specific belief probes, length transfer and controls.
Each method has a table with the same rows for process and uniform weighting."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

SIZES = {(4, 64): "large", (2, 32): "small"}  # labels used in the README
SPLITS = [("random", ""), ("odd/even", "parity_"), ("1st → 2nd half", "early_"), ("2nd → 1st half", "late_")]
# Keys match the browser filters. Values select the stored source and score prefixes.
SOURCES = {"all_layers": "", "before_ln": "last_layer", "after_ln": "after_ln"}
TARGETS = {"belief": "", "shuffled": "shuffled_", "next": "next_"}
NETWORKS = {"trained": "", "untrained": "init_"}
TARGET_LABELS = {"belief": "Belief", "shuffled": "Shuffled belief", "next": "Next-token"}
SOURCE_HEADER = "All layers | Before LN | After LN"


def read_result(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not {"step", "checkpoint_sha256", "config", "training_settings", "probe_settings"} <= result.keys():
        raise ValueError(f"{path}: missing provenance; rerun probe.py for this checkpoint.")
    settings = result["probe_settings"]
    if (settings.get("fit") != "weighted affine least squares" or settings.get("dtype") != "float64"
            or settings.get("activation_dtype") != "float64" or settings.get("ridge_penalty") != 0
            or "ridge" not in settings or "ridge" not in result):
        raise ValueError(f"{path}: rerun probe.py to obtain both float64 fits.")
    if "last_layer" not in result or ("after_ln" in result) != result["config"].get("layernorm", True):
        raise ValueError(f"{path}: inconsistent final-layer probes; rerun probe.py for this checkpoint.")
    for source in SOURCES.values():
        if source == "after_ln" and source not in result:
            continue
        block = result[source] if source else result
        for fit in (block, block.get("ridge", {})):
            if any(f"{net}{target}r2_{w}" not in fit for net in NETWORKS.values()
                   for target in TARGETS.values() for w in WEIGHTINGS):
                raise ValueError(f"{path}: missing probe targets; rerun probe.py for this checkpoint.")
    checkpoint = path.with_suffix(".pt")
    if not checkpoint.exists() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
        raise ValueError(f"{path}: checkpoint missing or hash mismatch; rerun probe.py for the current checkpoint.")
    return result


def load_runs(paths: list[Path]) -> dict:
    """Verify checkpoint identities and reject incompatible settings or duplicate seeds before averaging."""
    runs = defaultdict(list)
    common_probe = None
    row_settings = {}
    for path in paths:
        result = read_result(path)
        if common_probe is not None and result["probe_settings"] != common_probe:
            raise ValueError(f"{path}: incompatible probe settings.")
        common_probe = result["probe_settings"]
        config = dict(result["config"])
        if config.pop("bos_visible", True) is not True:
            raise ValueError(f"{path}: only standard BOS is supported.")
        training = result["training_settings"]
        key = config["n_layers"], config["d_model"], config["rope"], training["eps"]
        settings = (config, {k: v for k, v in training.items() if k != "seed"}, result["step"])
        if key in row_settings and settings != row_settings[key]:
            raise ValueError(f"{path}: incompatible model or training settings within the same table row.")
        if any(previous["training_settings"]["seed"] == training["seed"] for previous in runs[key]):
            raise ValueError(f"{path}: duplicate training seed {training['seed']} within the same table row.")
        row_settings[key] = settings
        runs[key].append(result)
    return runs


def name(layers: int, d_model: int, rope: bool) -> str:
    return SIZES.get((layers, d_model), f"{layers} layers, d_model {d_model}") + (", RoPE" if rope else "")


def number(value: float | None) -> str:
    if value is None:
        return "undefined"
    if abs(value) >= 1e4 or 0 < abs(value) < 1e-4:
        return f"{value:.2e}"
    return f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"


def fmt(values: list[float | None]) -> str:
    if any(value is None for value in values):
        return "undefined"
    return f"{number(mean(values))} ± {number(stdev(values))}" if len(values) > 1 else number(values[0])


def kl(value: float) -> str:
    return f"{value:.1e}".replace("e-0", "e-")


def rows(runs: dict, eps: float):
    """(model, results of its seeds) in table order."""
    models = sorted({key[:3] for key in runs}, key=lambda m: (m[2], -m[0], -m[1]))
    for model in models:
        if (*model, eps) in runs:
            yield model, runs[(*model, eps)]


METHODS = (("With ridge", "ridge"), ("Without ridge", "ols"))
WEIGHTINGS = ("process", "uniform")
BELIEF_SPLITS = [("shared", ""), ("position-specific", "position_specific_"), *SPLITS[1:]]
SCORE_HEADER = " | ".join(f"Belief<br>({name})" for name in ("all layers", "before LN", "after LN"))


def scores(result, method):
    return result["ridge"] if method == "ridge" else result


def score_cells(rs, method, weighting, prefix, network="trained", target="belief"):
    key = f"{NETWORKS[network]}{prefix}{TARGETS[target]}r2_{weighting}"
    cells = []
    for source in SOURCES.values():
        if source == "after_ln" and not rs[0]["config"].get("layernorm", True):
            cells.append("—")
            continue
        values = [scores(r[source] if source else r, method)[key] for r in rs]
        cells.append(fmt(values))
    return " | ".join(cells)


def belief_table(runs: dict, eps: float, method: str) -> str:
    lines = [f"| model | weighting | test KL | split | {SCORE_HEADER} |",
             "|---|---|---:|---|" + "---:|" * len(SOURCES)]
    for model, rs in rows(runs, eps):
        for weighting in WEIGHTINGS:
            for title, prefix in BELIEF_SPLITS:
                lines.append(f"| {name(*model)} | {weighting} | {kl(mean(r['test_kl'] for r in rs))} | "
                             f"{title} | {score_cells(rs, method, weighting, prefix)} |")
    return "\n".join(lines)


def controls_table(runs: dict, eps: float, method: str, weighting: str) -> str:
    lines = [f"| split | model | network | target | {SOURCE_HEADER} |",
             "|---|---|---|---|" + "---:|" * len(SOURCES)]
    for title, split in BELIEF_SPLITS:
        for model, rs in rows(runs, eps):
            for network in NETWORKS:
                for target, label in TARGET_LABELS.items():
                    if network == "trained" and target == "belief":
                        continue
                    cells = score_cells(rs, method, weighting, split, network, target)
                    lines.append(f"| {title} | {name(*model)} | {network} | {label} | {cells} |")
    return "\n".join(lines)


def section(runs: dict, eps: float) -> str:
    parts = [f"### ε = {eps:g}"]
    for title, method in METHODS:
        parts.append(f"**{title}**\n\n{belief_table(runs, eps, method)}")
    for title, method in METHODS:
        controls = [f"**{w.capitalize()} weighting**\n\n{controls_table(runs, eps, method, w)}" for w in WEIGHTINGS]
        parts.append(f"<details>\n<summary>Controls {title.lower()}</summary>\n\n"
                     + "\n\n".join(controls) + "\n\n</details>")
    return "\n\n".join(parts)


def seed_zero_comparison(root: Path) -> str:
    """Format the eight matched checkpoints with links relative to the repository root."""
    matched = []
    for model, positions in (("L4_d64_rope", "RoPE"), ("L4_d64", "Learned")):
        for norm in ("On", "Off"):
            for attention in ("Linear", "Softmax"):
                if attention == "Linear":
                    folder = Path("ablations/linear-attention") / ("with-layernorm" if norm == "On" else "no-layernorm")
                else:
                    folder = Path("runs" if norm == "On" else "ablations/no-layernorm")
                path = folder / model / "eps0.05/s0.json"
                result = read_result(root / path)
                if matched and matched[0][-1]["probe_settings"] != result["probe_settings"]:
                    raise ValueError(f"{path}: incompatible probe settings.")
                cfg = result["config"]
                if (cfg["rope"] != (positions == "RoPE") or cfg.get("layernorm", True) != (norm == "On")
                        or cfg.get("linear_attention", False) != (attention == "Linear")
                        or result["step"] != 100000 or result["training_settings"]["eps"] != 0.05
                        or result["training_settings"]["seed"] != 0):
                    raise ValueError(f"{path}: incompatible matched checkpoint.")
                matched.append((positions, norm, attention, path, result))
    parts = []
    for title, method in METHODS:
        lines = [f"**{title}**", "",
                 f"| positions | LayerNorm | attention | weighting | trained KL | split | network | target | {SOURCE_HEADER} |",
                 "|---|---|---|---|---:|---|---|---|" + "---:|" * len(SOURCES)]
        for positions, norm, attention, path, result in matched:
            for w in WEIGHTINGS:
                for split, prefix in BELIEF_SPLITS:
                    for network in NETWORKS:
                        for target, label in TARGET_LABELS.items():
                            cells = score_cells([result], method, w, prefix, network, target)
                            lines.append(f"| {positions} | {norm} | [{attention}](./{path.parent}/) | {w} | "
                                         f"{result['test_kl']:.2e} | {split} | {network} | {label} | {cells} |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def render_summary(runs: dict) -> str:
    """Render validated results as Markdown without reading, writing, or printing anything."""
    eps_values = sorted({key[3] for key in runs}, reverse=True)
    counts = {len(rs) for eps in eps_values for _, rs in rows(runs, eps)}
    if len(counts) == 1:
        notes = [f"Seeds per row: {counts.pop()}."] if counts != {5} else []
    else:
        notes = [f"{name(*model)}, ε = {eps:g}: {len(rs)} seeds."
                 for eps in eps_values for model, rs in rows(runs, eps) if len(rs) != 5]
    return "\n\n".join([section(runs, eps) for eps in eps_values] + notes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path, default=Path("runs"), help="root directory of scored runs")
    parser.add_argument("--seed-zero", action="store_true", help="print the matched ablations from the repository root")
    args = parser.parse_args()
    if args.seed_zero:
        print(seed_zero_comparison(Path.cwd()))
        return
    runs = load_runs(sorted(args.runs.glob("*/*/*.json")))
    print(render_summary(runs))


if __name__ == "__main__":
    main()
