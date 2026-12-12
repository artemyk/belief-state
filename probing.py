"""Pooled held-out linear probe from the transformer's residual stream to the Bayesian belief state.

At history length n, the all-layer features concatenate the input to each QKV projection and the input to the
unembedding. Separate probes use just the final block output, before or after the final LayerNorm.
The target is the posterior over hidden states after the first n tokens. Length zero (BOS)
is excluded. The random split fits a shared affine map at all positive lengths and scores unseen
trajectories at the same lengths. The parity_, early_, and late_ splits also hold out lengths:
odd to even, first half to second half, and second half to first half. Position-specific fits use a
separate affine map for each length and the same trajectory split. Both weighted least squares and cross-validated ridge
use float64 on CPU. By default feature extraction also uses float64 on CPU. Predictions pool all target coordinates.

Histories are weighted in two ways, through the trajectory sample (used for both fitting and scoring):
  process  trajectories sampled from the process
  uniform  trajectories uniform over all sequences with positive probability. If every binary string has positive
           probability (eps > 0), these are uniformly random strings. Otherwise (RRXOR, eps = 0) they are sampled from
           the process and weighted by 1 / probability.
Every trajectory contributes one row per position, so all positions carry equal total weight. Short prefixes recur
across trajectories, so at the first few positions most test rows coincide with training rows.

Two controls use the same features and splits:
  next_      the Bayes-optimal next-token distribution, which the network is trained to output
  shuffled_  the belief states with the distinct beliefs randomly permuted among themselves: histories that share a
             belief still share a target, but the targets no longer reflect the geometry of the beliefs. This measures
             how much R^2 the probe gets for an arbitrary function of the belief: for eps > 0 mostly at short prefixes
             that occur in both the training and test trajectories, for eps = 0 because the network separates the 35
             distinct beliefs.

"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import torch

import mrrxor
import ridge
from model import Transformer, untrained


def trajectories(T: torch.Tensor, length: int, weighting: str, count: int,
                 seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Token sequences (count, length) and their weights under the given weighting."""
    generator = torch.Generator().manual_seed(seed)
    if weighting == "uniform" and (T.sum(2) > 0).all():  # every binary string has positive probability
        return torch.randint(0, 2, (count, length), generator=generator), torch.ones(count)
    tokens = mrrxor.sample(T, count, length, generator)
    if weighting == "process":
        return tokens, torch.ones(count)
    return tokens, 1 / mrrxor.sequence_probabilities(T, tokens)


def split(count: int, test_fraction: float, seed: int) -> torch.Tensor:
    """Boolean mask (count,) of the test trajectories: a random subset of round(test_fraction * count) of them."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    test = torch.zeros(count, dtype=torch.bool)
    test[torch.randperm(count, generator=torch.Generator().manual_seed(seed))[: round(test_fraction * count)]] = True
    return test


def shuffled(beliefs: torch.Tensor, seed: int) -> torch.Tensor:
    """The beliefs with the distinct belief states (rounded to 1e-10) randomly permuted among themselves."""
    values, index = torch.unique(beliefs.flatten(0, 1).round(decimals=10), dim=0, return_inverse=True)
    permutation = torch.randperm(len(values), generator=torch.Generator().manual_seed(seed))
    return values[permutation][index].view_as(beliefs)


def position_factors(x, y, weights):
    """Weighted mean and joint QR factor per length, computed on fitting trajectories only."""
    means, factors = [], []
    mass = weights.sum()
    for pos in range(x.shape[1]):
        rows = torch.cat((x[:, pos], y[:, pos]), dim=1)
        # Subtract a reference row first so exactly constant columns center to zero.
        offsets = rows - rows[0]
        shift = (weights / mass) @ offsets
        means.append(rows[0] + shift)
        centered = weights.sqrt()[:, None] * (offsets - shift)
        factors.append(torch.linalg.qr(centered, mode="r").R)
    return torch.stack(means), torch.stack(factors)


def fit_ols(means, factors, mass, n_train, n_features):
    """Combine the selected lengths and find the minimum-norm slopes on centered features."""
    offsets = means - means[0]
    shift = offsets.mean(0)
    mean = means[0] + shift
    if len(means) == 1:
        factor = factors[0]
    else:
        # Each length has the same total trajectory weight. Restore between-length variation.
        rows = torch.cat((factors.flatten(0, 1), mass.sqrt() * (offsets - shift)))
        factor = torch.linalg.qr(rows, mode="r").R
    rcond = torch.finfo(torch.float64).eps * max(n_train * len(means), n_features)
    fit = torch.linalg.lstsq(factor[:, :n_features], factor[:, n_features:], rcond=rcond, driver="gelss")
    return mean[:n_features], mean[n_features:], fit.solution, int(fit.rank)


def weighted_r2(y: torch.Tensor, prediction: torch.Tensor, w: torch.Tensor) -> float | None:
    """R² is undefined for a constant target (e.g. the next-bit probability after one observation)."""
    if (y - y[0]).abs().max() <= 32 * torch.finfo(y.dtype).eps * y.abs().max():
        return None
    w = w / w.sum()
    return float(1 - (w @ ((y - prediction) ** 2).sum(1)) / (w @ ((y - w @ y) ** 2).sum(1)))


@dataclass
class ProbeData:
    """Shared trajectories, weights, targets and outer test mask for one weighting."""
    tokens: torch.Tensor
    weights: torch.Tensor
    targets: dict[str, torch.Tensor]
    test: torch.Tensor


def prepare_data(T: torch.Tensor, context: int, count: int = 8192,
                 test_fraction: float = 0.2, seed: int = 0) -> dict[str, ProbeData]:
    """Prepare both weightings once for reuse across the trained and untrained networks."""
    test = split(count, test_fraction, seed)
    if not (~test).any() or not test.any():
        raise ValueError("Need at least one training trajectory and one test trajectory.")
    data = {}
    for weighting in ("uniform", "process"):
        tokens, weights = trajectories(T, context, weighting, count, seed)
        beliefs = mrrxor.beliefs(T, tokens)[:, 1:-1]  # belief after n tokens, n = 1, ..., context - 1
        targets = {"": beliefs, "next_": mrrxor.next_token_probabilities(T, beliefs),
                   "shuffled_": shuffled(beliefs, seed)}
        data[weighting] = ProbeData(tokens, weights.double(), targets, test)
    return data


def fit_weighting(features, targets, weights, test, weighting):
    """Fit one feature source for all splits, selecting ridge penalties within the fitting rows."""
    regularized = {}
    out = {"ridge": regularized}
    context = features.shape[1] + 1
    lengths = torch.arange(1, context)
    all_positions = lengths > 0
    first_half = lengths < context // 2
    splits = {"": (all_positions, all_positions), "parity_": (lengths % 2 == 1, lengths % 2 == 0),
              "early_": (first_half, ~first_half), "late_": (~first_half, first_half)}
    stacked = torch.cat(list(targets.values()), -1)
    sizes = [target.shape[-1] for target in targets.values()]
    train_weights = weights[~test]
    mass, n_train, width = train_weights.sum(), len(train_weights), features.shape[-1]
    means, factors = position_factors(features[~test], stacked[~test], train_weights)
    # Trajectory indices below are restricted to the outer fitting set.
    train_ids = (~test).nonzero().flatten()
    permutation = torch.randperm(n_train, generator=torch.Generator().manual_seed(0))
    folds = train_ids[permutation].tensor_split(min(5, n_train))
    fold_grams = torch.stack([ridge.position_grams(features[ids], stacked[ids], weights[ids]) for ids in folds])
    length_grams = fold_grams.sum(0)
    xt, yt = features[test], stacked[test]
    row_weights = weights[test, None].expand(-1, len(lengths))

    def record(scores, split_name, evaluate, predictions, by_position):
        w = row_weights[:, evaluate]
        for prefix, actual, pred in zip(targets, yt[:, evaluate].split(sizes, -1), predictions.split(sizes, -1)):
            key = split_name + prefix
            scores[f"{key}r2_{weighting}"] = weighted_r2(actual.flatten(0, 1), pred.flatten(0, 1), w.flatten())
            if by_position:
                scores[f"{key}r2_by_position_{weighting}"] = [None] + [
                    weighted_r2(actual[:, i], pred[:, i], w[:, i]) for i in range(len(lengths))]

    for name, (fit, evaluate) in splits.items():
        if not fit.any() or not evaluate.any():
            raise ValueError("Held-out length splits require nonempty fitting and scoring lengths.")
        xm, ym, slopes, rank = fit_ols(means[fit], factors[fit], mass, n_train, width)
        out[f"{name}rank_{weighting}"] = rank
        record(out, name, evaluate, (xt[:, evaluate] - xm) @ slopes + ym, not name)

        grams = length_grams[fit] if fit.sum() > 1 else fold_grams[:, fit].sum(1)
        coef, alphas = ridge.fit_ridge_cv(grams, width, sizes)
        record(regularized, name, evaluate, xt[:, evaluate] @ coef[1:] + coef[0], not name)
        for target, alpha in zip(targets, alphas):
            regularized[f"{name}{target}alpha_{weighting}"] = alpha

    def score_position(i):
        xm, ym, slopes, rank = fit_ols(means[i:i+1], factors[i:i+1], mass, n_train, width)
        prediction = (xt[:, i] - xm) @ slopes + ym
        coef, alphas = ridge.fit_ridge_cv(fold_grams[:, i], width, sizes)
        return prediction, rank, xt[:, i] @ coef[1:] + coef[0], alphas

    positions = range(len(lengths))
    workers = min(4, torch.get_num_threads(), len(positions))
    if width > 128 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(score_position, positions))
    else:
        results = [score_position(i) for i in positions]
    local, ranks, local_ridge, penalties = zip(*results)
    out[f"position_specific_rank_by_position_{weighting}"] = [None, *ranks]
    record(out, "position_specific_", all_positions, torch.stack(local, dim=1), True)
    record(regularized, "position_specific_", all_positions, torch.stack(local_ridge, dim=1), True)
    for target, values in zip(targets, zip(*penalties)):
        regularized[f"position_specific_{target}alpha_by_position_{weighting}"] = [None, *values]
    return out


@torch.no_grad()
def extract_features(model, tokens, sources, device):
    """Collect requested residuals from the same forward pass, excluding BOS."""
    features = {}
    for start in range(0, len(tokens), 512):
        chunk = tokens[start:start + 512].to(device)
        if sources == ("all_layers",):
            states = {"all_layers": model(chunk, features=True)[1]}
        else:
            states = model(chunk, features="sources")[1]
        for name in sources:
            values = states[name][:, 1:]
            if start == 0:
                features[name] = torch.empty((len(tokens), *values.shape[1:]), dtype=torch.float64, device="cpu")
            features[name][start:start + len(chunk)] = values.cpu()
    return features


def probe(model: Transformer, data: dict[str, ProbeData], *, device: str = "cpu",
          sources: tuple[str, ...] = ("all_layers",)) -> dict:
    """Fit belief, shuffled-belief and next-token probes on the same rows for each source."""
    activation_dtype = torch.float32 if device == "mps" else torch.float64
    model = model.to(device=device, dtype=activation_dtype)
    results = {name: {"ridge": {}} for name in sources}
    for weighting, prepared in data.items():
        features = extract_features(model, prepared.tokens, sources, device)
        for name in sources:
            fit = fit_weighting(features.pop(name), prepared.targets, prepared.weights, prepared.test, weighting)
            results[name]["ridge"].update(fit.pop("ridge"))
            results[name].update(fit)
    return {**results.pop("all_layers", {}), **results}


def add_initial_scores(result, baseline, sources):
    """Store initialization scores alongside the trained fits for each source and method."""
    for name in sources:
        trained = result if name == "all_layers" else result[name]
        initial = baseline if name == "all_layers" else baseline[name]
        for key, value in initial.items():
            if key == "ridge":
                trained["ridge"].update({f"init_{k}": v for k, v in value.items()})
            elif key not in sources:
                trained[f"init_{key}"] = value


@lru_cache(maxsize=32)
def _training_batch(eps: float, seed: int, batch: int, context: int, step: int) -> torch.Tensor:
    """Replay the minibatch at a one-based update, including across continued runs."""
    rng = torch.Generator().manual_seed(seed)
    # mrrxor.sample draws one float64 uniform for the initial state and one per token.
    # Advance the dedicated CPU generator without simulating earlier trajectories.
    remaining = (step - 1) * batch * (context + 1)
    if remaining:
        buffer = torch.empty(min(remaining, 1_048_576), dtype=torch.float64)
        while remaining:
            chunk = buffer[:remaining]
            chunk.uniform_(generator=rng)
            remaining -= chunk.numel()
    return mrrxor.sample(mrrxor.transition_tensor(eps), batch, context, rng)


@torch.no_grad()
def train_kl(model: Transformer, training: dict, step: int) -> float | None:
    """KL on the batch used for the last update, evaluated with the resulting weights."""
    if step == 0:
        return None
    T = mrrxor.transition_tensor(training["eps"])
    tokens = _training_batch(training["eps"], training["seed"], training["batch"], model.cfg.context, step)
    return mrrxor.kl_to_model(mrrxor.optimal_predictions(T, tokens), model(tokens))


def evaluate(model: Transformer, training: dict, settings: dict, include_initial: bool, *, device: str = "cpu") -> dict:
    """Compute test KL and probe scores, sharing prepared data with the optional initialization baseline."""
    T = mrrxor.transition_tensor(training["eps"])
    test_tokens, test_optimal = mrrxor.test_set(T, model.cfg.context)
    with torch.no_grad():
        test_kl = mrrxor.kl_to_model(test_optimal, model(test_tokens))
    data = prepare_data(T, model.cfg.context, **settings)
    sources = ("all_layers", "last_layer", "after_ln") if model.cfg.layernorm else ("all_layers", "last_layer")
    result = {"test_kl": test_kl, **probe(model, data, device=device, sources=sources)}
    if include_initial:
        initial = untrained(model.cfg, training["init_std"], training["seed"],
                            attention_init_std=training.get("attention_init_std")).eval()
        baseline = probe(initial, data, device=device, sources=sources)
        add_initial_scores(result, baseline, sources)
    return result


