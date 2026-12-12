# belief-state

A small, self-contained PyTorch implementation of a transformer trained on the MRRXOR process, with a held-out linear probe from its residual stream to the Bayesian belief state. The setup follows

> A. S. Shai, S. E. Marzen, L. Teixeira, A. G. Oldenziel, and P. M. Riechers, *Transformers represent belief state geometry in their residual stream*, NeurIPS 2024, [arXiv:2405.15943](https://arxiv.org/abs/2405.15943).

## Results

The 4-layer, width-64 model uses softmax attention, RoPE, and LayerNorm. The table gives means over five seeds after 100,000 updates. Belief R² is reported with its sample standard deviation for ridge probes fitted and scored on process-sampled trajectories.

| ε | Test KL | Probe | Belief<br>(all layers) | Belief<br>(before LN) | Belief<br>(after LN) |
|---:|---:|---|---:|---:|---:|
| 0.05 | 9.55e-5 | Shared | 0.966 ± 0.010 | 0.914 ± 0.026 | 0.798 ± 0.037 |
| 0.05 | 9.55e-5 | Position-specific | 0.973 ± 0.008 | 0.929 ± 0.020 | 0.819 ± 0.034 |
| 0 | 4.51e-6 | Shared | 0.920 ± 0.033 | 0.861 ± 0.045 | 0.585 ± 0.034 |
| 0 | 4.51e-6 | Position-specific | 0.946 ± 0.021 | 0.903 ± 0.038 | 0.634 ± 0.038 |

The shared probe uses one affine map across prefix lengths 1–31. The position-specific probe fits a separate map at each length and pools the held-out predictions. In all five seeds at both mixing rates, the shared probe recovered more belief variance from the final residual before LayerNorm than after it.

The [interactive results browser](https://belief-state.pages.dev/) shows one column for each selected combination of **Probe target** and **Probe source**. Use **Network** to compare the trained model with its initialization. [Compare all three targets and sources for the reference model](https://belief-state.pages.dev/?batch=512&width=64&target=&source=) · [Compare trained and untrained networks](https://belief-state.pages.dev/?network=).

The [residual-width sweep](ablations/width-sweep/) compares four-layer models of widths 4, 8, 16, and 64 with RoPE and learned positions at 100,000 and 200,000 updates (batch size 128). [Compare means](https://belief-state.pages.dev/?view=means&batch=128&width=&positions=) · [View individual runs](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=).

## Setup

**Process.** MRRXOR (Mixing Random-Random-XOR) is a five-state hidden Markov model. It emits two independent random bits, then their XOR, and starts over. Before each emission, the hidden state jumps to one of the other four states with probability ε. With ε = 0 it is the RRXOR process of Crutchfield and Feldman (2003), studied by Shai et al. (2024). Belief states are computed exactly by Bayesian filtering from the stationary distribution.

**Mixing probabilities.** We run ε = 0.05 and ε = 0. With ε = 0.05, every binary sequence has positive probability, and the beliefs form a fractal set. With ε = 0, supported histories obey the XOR constraint, and the belief takes 36 distinct values, including the initial one.

**Models.** The large model is that of Shai et al. (2024), Appendix A.6: 4 layers, d_model 64, one attention head of dimension 8, ReLU MLPs of width 256, pre-LayerNorm, learned positional embeddings, causal attention, and no dropout (144k parameters). The small model has 2 layers, d_model 32, MLP width 128, and the same attention head (20k parameters).

The RoPE models are the large and small ones with rotary position embeddings (Su et al., 2021) on the queries and keys in place of the learned positional embeddings (142k and 19k parameters). Every weight matrix and embedding is drawn from N(0, σ²) with σ = 0.1; biases start at 0, and LayerNorm at gain 1 and bias 0.

**Training.** The network reads a beginning-of-sequence (BOS) token followed by the first 31 tokens of a sequence, so that its 32 outputs predict all 32 tokens. The loss is the mean next-token cross entropy on batches of 512 sequences sampled from the stationary process.

We use Adam with learning rate 1e-3 (otherwise PyTorch defaults), linear warmup over 1,000 steps, then cosine decay to 1e-5 at step 100,000. Every 1,000 steps we log the *test KL*, the mean KL divergence from the exact Bayes-optimal predictions to the model's predictions on a fixed, separately sampled set of 4,096 sequences.

The results browser shows **Test KL** by default. Light red marks rows with Test KL above 10⁻³ nats per token. For model means, the threshold applies to the mean across seeds. Interpret these rows with caution when drawing conclusions about near-optimal predictors.

Enable **Train KL** under **Table display** to see the same divergence evaluated with the saved weights on the final training minibatch. We reconstruct the batch from the training seed and evaluate it after the update. Train KL is undefined at step zero.

**Probe targets.** We fit separate affine probes for three targets at each observed prefix.

- **Belief** is the posterior over the five hidden states.
- **Shuffled belief** randomly permutes the distinct posteriors. Prefixes with the same posterior still share a target. We use the same permutation for all sources and both networks within each weighting.
- **Next-token** is the Bayes-optimal probability distribution over the next bit.

**Probe sources.** We fit each target from three sets of features at the current position, both after training and at initialization.

- **All layers** concatenates the inputs to each block's query, key, and value projections and the input to the output projection (320 features for the large model and 96 for the small one). These residuals are normalized when LayerNorm is on and raw when it is off.
- **Before LN** uses the output of the final block (64 or 32 features in the reference models). This is also the final residual in models without LayerNorm.
- **After LN** uses the same vector after the final LayerNorm, just before the output projection. We omit this probe for models without LayerNorm.

**Fitting.** For each weighting, all probes use the same 8,192 length-32 trajectories and 80/20 split by trajectory (probe seed 0, or 54321 for the width sweep). At ε = 0, the uniform probe reweights supported trajectories by inverse sequence probability. Both methods center features and targets using the fitting weights and leave the intercept unpenalized. For the unregularized fit, QR factors are combined across fitting positions, and an SVD gives the minimum-norm slopes at numerical rank. The relative singular-value cutoff is float64 machine epsilon times the larger of the original fitting-row count and the feature width.

For ridge, each candidate penalty is a multiple of the mean eigenvalue of the weighted feature covariance for that fit. We try 19 multipliers from $10^{-8}$ to $10$ in half-decades. For each source, target, split and weighting, we choose the multiplier that minimizes the mean weighted validation error and refit on all fitting rows. The shared and held-out-length probes leave out one fitting length at a time. A position-specific probe tunes on five folds of fitting trajectories at its own length (fold seed 0). The outer test trajectories and held-out scoring lengths play no part in selection.

R² pools squared errors over target coordinates and scoring lengths relative to the weighted test-set mean. A negative value means the probe does worse than predicting that mean. Extrapolation to unseen lengths can give large negative scores when features vary there along directions that were weakly constrained during fitting. A constant target has undefined R², stored as `null`.

## Files

| File | What it does |
|---|---|
| `mrrxor.py` | The process: exact transition tensor, sampling, Bayesian belief states, optimal next-token probabilities |
| `model.py` | The transformer, with the number of layers, d_model, and learned or rotary position embeddings as parameters |
| `train.py` | Training for a fixed number of steps, logging the KL from Bayes-optimal predictions to the model's |
| `probing.py` | Float64 residual extraction, weighted affine least squares, scoring, and KL on training and test data |
| `ridge.py` | Weighted affine ridge paths and cross-validation |
| `probe.py` | Loads checkpoints and saves probe results with their provenance |
| `summarize.py` | Checks the saved probe results and prints Markdown tables |
| `build_results.py` | Builds the results browser from the published checkpoints and probe JSON |
| `run_sweep.sh` | Trains and probes ε = 0.05 and 0 with 5 seeds each (or the seeds in `SEEDS`), for one model size and kind of position embedding |
| `tests.py` | Self-contained checks of the process, the model, the probe and the scripts |

Each published run includes its final checkpoint (`s<seed>.pt`) and probe results (`s<seed>.json`). The top-level scores use all layers. The `last_layer` and `after_ln` objects contain all three targets before and after the final LayerNorm. The `next_` and `shuffled_` keys identify the next-token and shuffled-belief targets. At each level, unregularized scores appear directly and `ridge` contains regularized scores and selected penalty multipliers. For runs scored in stages, `final_layer_code_sha256` identifies the trained final-layer belief fits and `final_layer_controls_code_sha256` identifies the remaining final-layer fits. Each file also records checkpoint and code hashes, training and probe settings, and unregularized numerical ranks. Per-length scores distinguish the shared decoder evaluated at each length (`r2_by_position_*`) from a decoder fitted at each length (`position_specific_r2_by_position_*`). The `init_` results use the network regenerated from its initialization seed. Logs and intermediate checkpoints stay local.

Requirements: Python 3.10+, PyTorch (tested with 2.14), and Numba (tested with 0.68) with NumPy. Training uses Apple's MPS or CUDA when available, with the model compiled by `torch.compile` (on CUDA, replayed as CUDA graphs).

## Reproduce

From the repository root, install the dependencies with `python -m pip install -r requirements.txt`. To train models and run their probes:

```sh
export RUNS_DIR=outputs/reproduction
./run_sweep.sh              # large RoPE model, both mixing probabilities, five seeds
./run_sweep.sh 2 32         # small RoPE model
./run_sweep.sh 4 64 learned # large model with learned absolute position embeddings
./run_sweep.sh 2 32 learned # small model with learned absolute position embeddings
```

Training defaults to FP32 and batches of 512 sequences. To enable BF16 mixed precision on a supported device, use `python train.py --bf16 --out outputs/bf16/s0` or `BF16=1 RUNS_DIR=outputs/bf16-sweep ./run_sweep.sh`. Autocast covers the training forward pass and loss. Parameters, Adam state, and the model used to evaluate test KL stay in FP32. Checkpoints record the `bf16` setting.

At logging steps, checkpoint steps, and the final step, training checks the loss and gradients before the update and the test KL afterward. Training stops if any checked value is nonfinite. Divergence between checks may go undetected until the next evaluation. Every saved model tensor is checked before writing a checkpoint.

Training requires a fresh run directory and refuses to replace an existing final checkpoint or probe result. The sweep requires a new model directory under `RUNS_DIR` (default `runs`), so choose a fresh root to preserve the stored runs. The commands above save the reproduced models under `outputs/reproduction/`.

To print the tables from the saved probe results:

```sh
python summarize.py               # five-seed sweeps
python summarize.py --seed-zero   # matched softmax and linear-attention checkpoints
```

For a different output root, use `python summarize.py outputs/reproduction`.

For the ablations, `train.py` accepts `--linear-attention`, `--rope` or `--no-rope`, and `--no-layernorm`.

To build the results browser, run `python build_results.py outputs/results/index.html` and open the generated HTML in a browser. Cloudflare Pages rebuilds it on pushes to `main`.

To rerun the probes on the stored checkpoints:

```sh
python probe.py runs/*/*/*.pt ablations/no-layernorm/*/*/*.pt ablations/linear-attention/*/*/*/*.pt
python probe.py --seed 54321 ablations/width-sweep/*/eps*/*.pt ablations/width-sweep/200k/*/eps*/*.pt
```

The default probe extracts features and fits readouts in float64 on CPU. It evaluates independent ridge folds and wide position-specific fits concurrently. On a Mac with Metal available, `python probe.py --device mps <checkpoint>` extracts float32 features on the GPU and still fits both readouts in float64 on CPU. Float32 activations can change the numerical rank and the least-squares scores. Metal results record their activation precision and are stored in an `mps/` subdirectory alongside the usual result.

To follow a run while it trains, `python probe.py runs/<model>/eps<ε>/s<seed> --checkpoint latest` probes the checkpoint with the highest numeric step. With `--checkpoint all`, existing results are reused when their checkpoint, probe code, and settings match; missing or stale results are recomputed.

## Tests

```sh
python tests.py    # about half a minute
```

The tests compare the process, its belief states and its optimal predictions with a brute-force sum over hidden-state paths. They check that the model is causal and returns the stated features, that the probe pairs each position with the right belief, splits the rows and weights histories as described, and they run the scripts end to end on a tiny model.
