"""Build a standalone HTML browser for the repository's published runs."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from summarize import BELIEF_SOURCES, BELIEF_SPLITS, CONTROLS, METHODS, WEIGHTINGS, read_result, scores


ROOT = Path(__file__).resolve().parent


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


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
        config = {"layernorm": True, "linear_attention": False, "bos_visible": True, **result["config"]}
        settings = {"config": config, "training": training, "step": result["step"], "probe": result["probe_settings"]}
        # Only combine seeds when model, training, and probe settings agree.
        group = groups.setdefault(json.dumps(settings, sort_keys=True), {**settings, "runs": []})
        if any(run["seed"] == seed for run in group["runs"]):
            raise ValueError(f"{path}: duplicate seed in this model and training configuration")
        run = {"seed": seed, "path": path, "test_kl": result["test_kl"], "fits": {}}
        conditions = [(source or "Belief state", source, "", "") for _, source in BELIEF_SOURCES
                      if not source or source in result]
        conditions.extend((label, "", network, target) for label, network, target in CONTROLS)
        for _, method in METHODS:
            run["fits"][method] = {}
            for weighting in WEIGHTINGS:
                targets = {}
                for label, source, network, target in conditions:
                    fit = scores(result[source] if source else result, method)
                    aggregate = [
                        fit[f"{network}{prefix}{target}r2_{weighting}"]
                        for _, prefix in BELIEF_SPLITS
                    ]
                    per_length = [
                        fit[f"{network}{prefix}{target}r2_by_position_{weighting}"]
                        for prefix in ("", "position_specific_")
                    ]
                    targets[label] = {"scores": aggregate, "per_length": per_length}
                run["fits"][method][weighting] = targets
        group["runs"].append(run)
    if not groups:
        raise ValueError("No published runs found.")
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
