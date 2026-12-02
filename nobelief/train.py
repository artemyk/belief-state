"""Continue a fixed-penalty MRRXOR run with resumable Adam and data streams."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrrxor
from model import Config, Transformer
from fast_probe import fast_ridge_r2


class ProbeTransformer(Transformer):
    def forward_probe(self, tokens, positions):
        inputs = torch.cat((torch.full_like(tokens[:, :1], self.cfg.vocab), tokens[:, :-1]), dim=1)
        raw = self.embed(inputs)
        if self.pos_embed is not None:
            raw = raw + self.pos_embed(torch.arange(tokens.shape[1], device=tokens.device))
        activations = []
        for block in self.blocks:
            raw, normalized, _ = block(raw)
            activations.append(normalized.index_select(1, positions))
        final = self.ln_final(raw)
        activations.append(final.index_select(1, positions))
        return self.unembed(final), raw.index_select(1, positions), torch.cat(activations, dim=-1)


def normalized_columns(x):
    centered = x - x.mean(dim=0)
    return centered * centered.square().mean(dim=0).clamp_min(1e-8).rsqrt()


@torch.inference_mode()
def evaluate(model, tokens, expected, device):
    logits = torch.cat([model(x.to(device)).cpu() for x in tokens.split(512)])
    return mrrxor.kl_to_model(expected, logits)


def save_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def append(path, record):
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def last_logged_step(path):
    if not path.exists():
        return None
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
        path.write_text("".join(lines))
    return json.loads(lines[-1])["step"] if lines else None


def cpu_optimizer(optimizer):
    state = optimizer.state_dict()
    state["state"] = {
        parameter: {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in slots.items()}
        for parameter, slots in state["state"].items()
    }
    return state


def data_generators(settings, config, start_step, saved):
    generator = torch.Generator().manual_seed(settings["seed"])
    positions = torch.Generator().manual_seed(settings["seed"] + 11)
    if saved is not None:
        generator.set_state(saved["data_rng"])
        positions.set_state(saved["position_rng"])
    else:
        # Sampling uses exactly one float64 draw of this shape per update.
        for _ in range(start_step):
            torch.rand(settings["batch"], config.context + 1, dtype=torch.float64, generator=generator)
            torch.randperm(config.context - 1, generator=positions)
    return generator, positions


def public_checkpoint(payload, out):
    step = payload["step"]
    save_atomic(out / f"step_{step:06d}.pt", {
        key: value for key, value in payload.items() if key not in {"optimizer", "data_rng", "position_rng"}
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100_000, help="Total updates, including those in the source checkpoint")
    parser.add_argument("--probe-every", type=int, default=5_000)
    parser.add_argument("--penalty", type=float, help="Override the probe penalty at the warm-start checkpoint")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), help="Require a specific device")
    opts = parser.parse_args()
    if opts.probe_every <= 0:
        parser.error("--probe-every must be positive.")
    torch.set_num_threads(2)
    source = torch.load(opts.source, map_location="cpu", weights_only=True)
    origin = source["step"]
    settings = source["args"]
    if origin >= opts.steps or settings.get("penalty_mode") != "all" or not settings.get("stable_probe"):
        parser.error("Expected a CPU-float64 all-layer penalty checkpoint and a later stopping step.")
    if opts.penalty is not None:
        if origin != 0 or not math.isfinite(opts.penalty) or opts.penalty < 0:
            parser.error("--penalty requires the warm-start checkpoint and a finite nonnegative coefficient.")
        settings = {**settings, "penalty_weight": opts.penalty}
    weight, rate = settings["penalty_weight"], source["lr"]
    config = Config(**source["config"])
    resume_keys = {"optimizer", "data_rng", "position_rng"}
    if source.keys() & resume_keys and not resume_keys <= source.keys():
        parser.error("Incomplete optimizer and RNG state in the source checkpoint.")
    source_has_state = resume_keys <= source.keys()
    opts.out.mkdir(parents=True, exist_ok=True)
    plan = {"source":str(opts.source.resolve()), "source_sha256":hashlib.sha256(opts.source.read_bytes()).hexdigest(),
            "steps":opts.steps, "constant_lr":rate, "penalty_weight":weight, "start_step":origin,
            "source_adam_state":"restored" if source_has_state else "not saved", "data_seed":settings["seed"],
            "rng_continuation":"restore saved streams" if source_has_state else "advance original streams",
            "config":vars(config), "torch":str(torch.__version__), "compile":opts.compile}
    if opts.probe_every != 5_000:
        plan["probe_every"] = opts.probe_every
    manifest = opts.out / "run.json"
    if manifest.exists():
        saved_plan = json.loads(manifest.read_text())
        if (saved_plan | {"steps": opts.steps}) != plan or saved_plan["steps"] > opts.steps:
            raise ValueError(f"Existing continuation does not match the requested run: {manifest}")
    else:
        saved_plan = None
    if saved_plan != plan:
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(plan,indent=2)+"\n")
        temporary.replace(manifest)

    trace = opts.out / "trace.jsonl"
    latest = opts.out / "resume_latest.pt"
    resumed = torch.load(latest,map_location="cpu",weights_only=True) if latest.exists() else None
    if not (opts.out / f"step_{origin:06d}.pt").exists():
        public_checkpoint(source,opts.out)
    logged = last_logged_step(trace)
    if logged is None:
        append(trace,{key:source[key] for key in ("step", "training_ce", "training_probe_r2", "test_kl", "lr", "solver", "seconds")})
        logged = origin
    state = resumed if resumed is not None else source
    if logged > state["step"]:
        raise RuntimeError("Training log is ahead of the saved optimizer state.")
    if resumed is not None:
        if logged < resumed["step"]:
            append(trace,resumed["record"])
        if resumed["test_kl"] is not None and not (opts.out / f"step_{resumed['step']:06d}.pt").exists():
            public_checkpoint(resumed,opts.out)
    if state["step"] == opts.steps:
        return

    available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
    if opts.device and not available[opts.device]:
        parser.error(f"Required device {opts.device} is unavailable.")
    device = torch.device(opts.device or next(name for name, usable in available.items() if usable))
    model = ProbeTransformer(config).to(device)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.Adam(model.parameters(),lr=rate,fused=True)
    restored_state = state if resumed is not None or source_has_state else None
    if restored_state is not None:
        optimizer.load_state_dict(restored_state["optimizer"])
    data_rng, position_rng = data_generators(settings,config,origin,restored_state)
    transition = mrrxor.transition_tensor(settings["eps"])
    test_tokens, test_probs = mrrxor.test_set(transition,config.context)
    forward = (torch.compile(model.forward_probe,mode="reduce-overhead" if device.type=="cuda" else "default")
               if device.type!="cpu" and opts.compile else model.forward_probe)
    stats = dict(state["solver"])
    backend = "cpu-float64-implicit"
    print(f"{opts.out.name}: {state['step']:,} to {opts.steps:,} on {device.type}, lr {rate:g}, "
          f"probe {backend}", flush=True)
    start = time.monotonic()
    ce_sum = torch.zeros((),device=device)
    score_sum = torch.zeros((),device=device)
    count = 0

    for step in range(state["step"]+1,opts.steps+1):
        inputs = mrrxor.sample(transition,settings["batch"],config.context,data_rng)
        positions = torch.randperm(config.context-1,generator=position_rng)[:8]+1
        device_inputs = inputs.to(device)
        logits, _, normalized = forward(device_inputs,positions.to(device))
        ce = F.cross_entropy(logits.flatten(0,1),device_inputs.flatten())
        beliefs = mrrxor.beliefs(transition,inputs)[:,positions].float().to(device)
        score = fast_ridge_r2(normalized_columns(normalized.flatten(0, 1)), beliefs.flatten(0, 1),
                              ridge_strength=settings["ridge"], stats=stats)
        objective = ce + weight * score
        if not bool(torch.isfinite(objective)):
            raise FloatingPointError(f"Nonfinite objective at step {step}")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),norm_type=float("inf"),error_if_nonfinite=True)
        optimizer.step()
        ce_sum.add_(ce.detach())
        score_sum.add_(score.detach())
        count += 1
        probe = step % opts.probe_every == 0 or step == origin + 1000 or step == opts.steps
        if not probe and step % 1000:
            continue
        kl = evaluate(model,test_tokens,test_probs,device) if probe else None
        if kl is not None and not math.isfinite(kl):
            raise FloatingPointError(f"Nonfinite held-out KL at step {step}")
        elapsed = time.monotonic()-start
        row = {"step":step,"training_ce":float(ce_sum)/count,"training_probe_r2":float(score_sum)/count,
               "test_kl":kl,"lr":rate,"solver":dict(stats),"probe_backend":backend,
               "seconds":state["seconds"]+elapsed}
        weights = {key:value.detach().cpu() for key,value in model.state_dict().items()}
        if not all(bool(value.isfinite().all()) for value in weights.values()):
            raise FloatingPointError(f"Nonfinite weights at step {step}")
        payload = {"config":vars(config),"args":settings,"model":weights,**row,
                   "optimizer":cpu_optimizer(optimizer),"data_rng":data_rng.get_state(),
                   "position_rng":position_rng.get_state(),"record":row}
        save_atomic(latest,payload)
        append(trace,row)
        if probe:
            public_checkpoint(payload,opts.out)
        ce_sum.zero_()
        score_sum.zero_()
        count = 0
        score_text = f" KL {kl:.5e}" if kl is not None else ""
        print(f"{opts.out.name} {step:7d} train CE {row['training_ce']:.6f} probe {row['training_probe_r2']:.6f}"
              f"{score_text} ({(step-state['step'])/elapsed:.1f} updates/s)",flush=True)


if __name__ == "__main__":
    main()
