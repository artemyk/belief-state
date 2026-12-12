"""Train the transformer on MRRXOR for a fixed number of steps.

The loss is the cross entropy of the model's prediction of each token of a sampled length-32 sequence, the first
included (the model reads a BOS token first), averaged over the 32 tokens. Progress is measured by the test KL: the KL
divergence from the Bayes-optimal next-token distribution (computed from the exact belief states) to the model's
prediction, averaged over all tokens of a fixed held-out set of 4,096 sequences. It is logged every `--log-every`
steps, and the current weights are saved to <out>/step_<step>.pt every `--ckpt-every` steps, to follow training.
<out>.pt holds the final weights and the training summary (steps, test KL).
Use --save-training-state to retain Adam and the data generator at the endpoint in <out>/step_<step>.pt.
With --continue-from, --steps is the total update count, and --lr and --warmup specify a second cosine cycle.
The output directory, final checkpoint, and probe results must not already exist.

Usage: python train.py --eps 0.05 --seed 0 --out outputs/reproduction/L4_d64_rope/eps0.05/s0
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import mrrxor
from model import Config, untrained

# Saved with every checkpoint: the training settings (the architecture is in "config").
RUN_SETTINGS = ("eps", "seed", "init_std", "batch", "lr", "warmup", "steps", "bf16")


def continuation_lr(update: int, length: int, start: float, peak: float, warmup: int) -> float:
    """Learning rate for a one-based update within the second cycle."""
    if update <= warmup:
        return start + (peak - start) * update / warmup
    phase = (update - warmup) / (length - warmup)
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * phase)) / 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init-std", type=float, default=0.1,
                        help="std of the normal initialization of all weights")
    parser.add_argument("--attention-init-std", type=float,
                        help="override the initialization std for query, key, value, and output weight matrices")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=64, help="residual-stream width; the MLPs have width 4 d_model")
    parser.add_argument("--rope", action=argparse.BooleanOptionalAction, default=True,
                        help="use rotary position embeddings (default); --no-rope uses learned absolute embeddings")
    parser.add_argument("--no-layernorm", action="store_true", help="remove all block and final LayerNorms")
    parser.add_argument("--linear-attention", action="store_true", help="use causal signed dot-product attention")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eps", type=float, default=0.05, help="MRRXOR mixing probability")
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--bf16", action="store_true",
                        help="use BF16 autocast for training and keep parameters and evaluation in FP32")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100_000, help="total number of updates including any previous cycle")
    parser.add_argument("--save-training-state", action="store_true", help="retain the final Adam and data RNG state")
    parser.add_argument("--continue-from", type=Path, help="start a second cycle from a completed step checkpoint")
    parser.add_argument("--eager", action="store_true", help="run without torch.compile")
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--out", type=Path, required=True, help="new run directory, e.g. outputs/reproduction/L4_d64_rope/eps0.05/s0 (no extension)")
    args = parser.parse_args()
    for name in ("layers", "d_model", "context", "batch", "log_every", "ckpt_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("steps", "warmup"):
        if getattr(args, name) < 0:
            parser.error(f"--{name} must be nonnegative")
    for name in ("lr", "init_std"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    settings = {key: getattr(args, key) for key in RUN_SETTINGS}
    if args.attention_init_std is not None:
        if not math.isfinite(args.attention_init_std) or args.attention_init_std < 0:
            parser.error("--attention-init-std must be finite and nonnegative")
        if args.init_std == 0 and args.attention_init_std != 0:
            parser.error("--attention-init-std requires positive --init-std for rescaling")
        settings["attention_init_std"] = args.attention_init_std
    for path in (args.out, Path(f"{args.out}.pt"), Path(f"{args.out}.json")):
        if path.exists() or path.is_symlink():
            parser.error(f"Output already exists: {path}; choose a fresh run directory")
    try:
        T = mrrxor.transition_tensor(args.eps)
    except ValueError as error:
        parser.error(str(error))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)
    if args.bf16:
        with autocast:
            if not torch.is_autocast_enabled(device.type):
                parser.error(f"BF16 autocast is unavailable on {device.type}")
    data_rng = torch.Generator().manual_seed(args.seed)

    cfg = Config(context=args.context, n_layers=args.layers, d_model=args.d_model, d_mlp=4 * args.d_model,
                 rope=args.rope, layernorm=not args.no_layernorm, linear_attention=args.linear_attention)
    model = untrained(cfg, args.init_std, args.seed, attention_init_std=args.attention_init_std).to(device)
    # Compiling merges the many small GPU kernels of this small model (its GPU time per step is about 1.5x shorter on
    # MPS), and on CUDA (mode reduce-overhead) also replays each step as a CUDA graph, about 1.25x faster on an L4; on the
    # CPU it is slower. The test KL and the saved weights use the uncompiled model, which shares its parameters.
    mode = "reduce-overhead" if device.type == "cuda" else "default"
    forward = model if args.eager or device.type == "cpu" else torch.compile(model, mode=mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
    start_step = 0
    prior_seconds = 0.0
    if args.continue_from:
        previous = torch.load(args.continue_from, map_location="cpu", weights_only=True)
        first = previous["args"]
        start_step = previous["step"]
        if ("training_state" not in previous or start_step != first["steps"] or start_step == 0
                or "restart_step" in first):
            parser.error("--continue-from requires a completed first cycle with --save-training-state")
        if args.steps - start_step <= args.warmup:
            parser.error("The second cycle must be longer than its warmup")
        if (Config(**previous["config"]) != cfg or first.get("freeze_mlp", False)
                or first.get("bf16", False) != args.bf16
                or any(first.get(key) != settings.get(key)
                       for key in ("seed", "eps", "batch", "init_std", "attention_init_std"))):
            parser.error("Architecture, initialization, seed, data and precision must match the first cycle")
        model.load_state_dict(previous["model"])
        state = previous["training_state"]
        optimizer.load_state_dict(state["optimizer"])
        data_rng.set_state(state["data_rng"])
        start_lr = optimizer.param_groups[0]["lr"]
        prior_seconds = previous["seconds"]
        settings = first | dict(steps=args.steps, restart_step=start_step, restart_lr=args.lr,
                                restart_warmup=args.warmup, restart_start_lr=start_lr)
    else:
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, total_iters=args.warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps - args.warmup),
                                                       eta_min=args.lr / 100),
        ], milestones=[args.warmup])

    args.out.mkdir(parents=True, exist_ok=False)
    test_tokens, test_optimal = mrrxor.test_set(T, args.context)
    test_tokens = test_tokens.to(device, non_blocking=True)

    def test_kl() -> float:
        with torch.no_grad():
            kl = mrrxor.kl_to_model(test_optimal, model(test_tokens))
        if not math.isfinite(kl):
            raise FloatingPointError("Nonfinite test KL; training stopped")
        return kl

    def save(path: Path, step: int, **summary) -> None:
        state = {key: value.cpu() for key, value in model.state_dict().items()}
        if any(not bool(torch.isfinite(value).all()) for value in state.values()):
            raise FloatingPointError(f"Nonfinite model state at step {step}; checkpoint not saved")
        torch.save({"config": vars(cfg), "args": settings, "step": step,
                    "model": state, **summary}, path)

    started = time.time()
    for step in range(start_step + 1, args.steps + 1):
        # Restrict host synchronization for finite checks to evaluation steps.
        log = step % args.log_every == 0
        checkpoint = step % args.ckpt_every == 0
        evaluate = log or checkpoint or step == args.steps
        tokens = mrrxor.sample(T, args.batch, args.context, data_rng).to(device, non_blocking=True)
        with autocast:
            logits = forward(tokens)
            loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
        if evaluate and not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite training loss at step {step}; training stopped")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if evaluate:
            # An infinite threshold checks the gradients without clipping them.
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                           norm_type=float("inf"), error_if_nonfinite=True)
        if args.continue_from:
            optimizer.param_groups[0]["lr"] = continuation_lr(
                step - start_step, args.steps - start_step, start_lr, args.lr, args.warmup)
        optimizer.step()
        if not args.continue_from:
            scheduler.step()
        if evaluate:
            kl = test_kl()
        if log:
            print(f"step {step:7d}  lr {optimizer.param_groups[0]['lr']:.2e}  test KL {kl:.6e}"
                  f"  ({(step - start_step) / (time.time() - started):.0f} steps/s)", flush=True)
        if checkpoint and not (args.save_training_state and step == args.steps):
            save(args.out / f"step_{step:06d}.pt", step)

    if args.steps == 0:
        kl = test_kl()
    seconds = prior_seconds + time.time() - started
    if args.save_training_state:
        state = {"optimizer": optimizer.state_dict(), "data_rng": data_rng.get_state()}
        save(args.out / f"step_{args.steps:06d}.pt", args.steps, test_kl=kl, seconds=seconds, training_state=state)
    save(Path(f"{args.out}.pt"), args.steps, test_kl=kl, seconds=seconds)
    print(f"trained for {args.steps} steps, test KL {kl:.2e}", flush=True)


if __name__ == "__main__":
    main()
