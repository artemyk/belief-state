"""Load checkpoints, run the belief-state probes, and save their results and provenance.

Usage: python probe.py runs/<model>/eps<eps>/s<seed>.pt [more runs] [--checkpoint final|latest|all|step_<step>]
  A run can also be given without the .pt extension.
  final: probes <run>.pt and, as a baseline, the untrained network (regenerated from the run's seed), and writes
         <run>.json
  step_<step>: probes <run>/step_<step>.pt and writes <run>/probe_step_<step>.json
  latest: the newest step checkpoint; all: every step checkpoint with missing or stale probe results
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import probing
import ridge
from model import Config, Transformer


def load(path: Path) -> tuple[Transformer, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    if config.pop("bos_visible", True) is not True:
        raise ValueError("Only standard BOS is supported")
    model = Transformer(Config(**config))
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def files(run: Path, name: str) -> tuple[Path, Path]:
    """The checkpoint and the results file of a run (named without extension) for a checkpoint name."""
    if name == "final":
        return Path(f"{run}.pt"), Path(f"{run}.json")
    return run / f"{name}.pt", run / f"probe_{name}.json"


def checkpoint_names(run: Path, checkpoint: str) -> list[str]:
    steps = sorted((path.stem for path in run.glob("step_*.pt")),
                   key=lambda name: int(name.removeprefix("step_")))
    if checkpoint == "latest":
        return steps[-1:]
    if checkpoint == "all":
        return steps
    return [checkpoint]


def result_metadata(path: Path, checkpoint: dict, settings: dict, *, device: str = "cpu") -> dict:
    """Identify the exact checkpoint, recorded training recipe, and implementation used by the probe.

    The code hash covers the model, process and probe sources. It identifies the code used for probing;
    the checkpoint's training settings describe the original training run.
    """
    code = hashlib.sha256()
    for name in ("model.py", "mrrxor.py", "probing.py", "ridge.py"):
        code.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes())
    # Stored checkpoints may serialize numeric arguments as strings. Keep numeric types in result metadata.
    training = {key: json.loads(value) if isinstance(value, str) else value
                for key, value in checkpoint["args"].items() if key != "context"}
    return {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "config": checkpoint["config"], "training_settings": training,
            "probe_settings": {**settings, "fit": "weighted affine least squares", "dtype": "float64",
                               "train_kl": "final training minibatch, post-update weights",
                               "activation_dtype": "float32" if device == "mps" else "float64",
                               "activation_device": device, "ridge_penalty": 0.0,
                               "rcond": "float64 eps * max(original fitting rows, feature width)",
                               "ridge": {"relative_alphas": ridge.ALPHAS.tolist(),
                                         "scale": "mean eigenvalue of weighted feature covariance",
                                         "shared_cv": "leave one fitting length out",
                                         "position_specific_cv": "up to five fitting trajectory folds",
                                         "fold_seed": 0},
                               "code_sha256": code.hexdigest()}}


def result_is_current(path: Path, metadata: dict) -> bool:
    """Reuse a cached probe only when its checkpoint, implementation, and settings match."""
    if not path.exists():
        return False
    try:
        result = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return isinstance(result, dict) and all(result.get(key) == value for key, value in metadata.items())


def format_r2(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--trajectories", type=int, default=8192)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                        help="Use float64 CPU features (default) or float32 Metal features.")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable to this Python process")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = dict(count=args.trajectories, test_fraction=args.test_fraction, seed=args.seed)

    runs = [Path(str(run).removesuffix(".pt")) for run in args.runs]
    for run, name in ((run, name) for run in runs for name in checkpoint_names(run, args.checkpoint)):
        checkpoint_path, results_path = files(run, name)
        model, checkpoint = load(checkpoint_path)
        if args.device == "mps":
            results_path = results_path.parent / "mps" / results_path.name
        metadata = result_metadata(checkpoint_path, checkpoint, settings, device=args.device)
        if args.checkpoint == "all" and result_is_current(results_path, metadata):
            continue
        result = {"step": checkpoint["step"], **metadata,
                  "train_kl": probing.train_kl(model, metadata["training_settings"], checkpoint["step"]),
                  **probing.evaluate(model, metadata["training_settings"], settings, include_initial=name == "final",
                                     device=args.device)}
        if args.device == "mps":
            results_path.parent.mkdir(exist_ok=True)
        results_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        ridge_scores = result["ridge"]
        print(f"{run} ({name}, step {result['step']}): test KL {result['test_kl']:.2e}; "
              f"shared belief R^2 (uniform, process) with ridge "
              f"{format_r2(ridge_scores['r2_uniform'])}, {format_r2(ridge_scores['r2_process'])}; "
              f"without ridge {format_r2(result['r2_uniform'])}, {format_r2(result['r2_process'])}; "
              f"next-token {format_r2(result['next_r2_uniform'])}, {format_r2(result['next_r2_process'])} "
              f"(without ridge)", flush=True)


if __name__ == "__main__":
    main()
