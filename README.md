# belief-state

A small, self-contained PyTorch implementation of a transformer trained on the MRRXOR process, with a held-out linear probe from its residual stream to the Bayesian belief state. The setup follows

> A. S. Shai, S. E. Marzen, L. Teixeira, A. G. Oldenziel, and P. M. Riechers, *Transformers represent belief state geometry in their residual stream*, NeurIPS 2024, [arXiv:2405.15943](https://arxiv.org/abs/2405.15943).

## Results

All scores below use **affine least squares with zero ridge penalty**. The residual activations, fitting, and scoring are computed on CPU in float64. The belief is the posterior over the five hidden states after the observed prefix. A shared probe uses the same slope matrix and intercept at every position. A position-specific probe fits a separate affine map at each length and pools the held-out predictions across lengths.

The main sweep compares large (4 layers, width 64) and small (2 layers, width 32) softmax transformers with RoPE or learned absolute positions. We trained five seeds for 100,000 updates at each mixing probability. The [seed-0 comparison](#linear-attention-and-softmax-attention-at-seed-0) adds linear attention and LayerNorm ablations.

- **Random** fits the shared probe on lengths 1–31 and scores it at the same lengths on held-out trajectories. **Position-specific** uses the same fitting and scoring trajectories.
- **Odd/even** fits one probe on odd lengths and tests it on even lengths. **1st → 2nd half** fits on lengths 1–15 and tests on 16–31. **2nd → 1st half** reverses these ranges.
- The controls use the exact next-token distribution as target, a random permutation of the distinct beliefs as target, or the residual stream of the untrained model as input.

Sweep entries are seed means, with sample standard deviations for belief R². The main tables weight supported length-32 trajectories uniformly. The process-weighted tables sample trajectories from MRRXOR. Test KL always measures the mean divergence from the exact Bayesian forecast on process-sampled sequences.

### ε = 0.05

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half | position-specific |
|---|---:|---:|---:|---:|---:|---:|
| large | 6.1e-5 | 0.93 ± 0.03 | 0.44 ± 0.40 | -2.06 ± 2.69 | -1.42 ± 1.41 | 0.99 ± 0.00 |
| small | 8.9e-4 | 0.69 ± 0.10 | 0.30 ± 0.10 | -1.75 ± 2.86 | -6.90 ± 13.99 | 0.91 ± 0.03 |
| large, RoPE | 9.5e-5 | 0.98 ± 0.00 | -6.20 ± 13.27 | 0.97 ± 0.01 | -1.58e+09 ± 3.41e+09 | -219.88 ± 493.81 |
| small, RoPE | 1.9e-3 | 0.75 ± 0.04 | 0.72 ± 0.04 | 0.72 ± 0.05 | -136.26 ± 107.78 | 0.79 ± 0.04 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.11 | 0.24 |
| small | 0.97 | 0.06 | 0.20 |
| large, RoPE | 1.00 | 0.13 | 0.32 |
| small, RoPE | 0.98 | 0.06 | 0.26 |

<details>
<summary>Process weighting</summary>

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half | position-specific |
|---|---:|---:|---:|---:|---:|---:|
| large | 6.1e-5 | 0.92 ± 0.04 | 0.36 ± 0.52 | -1.79 ± 1.34 | -2.15 ± 2.24 | 0.99 ± 0.00 |
| small | 8.9e-4 | 0.66 ± 0.11 | 0.30 ± 0.17 | -1.30 ± 1.15 | -13.76 ± 29.57 | 0.91 ± 0.04 |
| large, RoPE | 9.5e-5 | 0.97 ± 0.01 | -19.12 ± 42.57 | 0.96 ± 0.01 | -1.98e+09 ± 4.36e+09 | 0.96 ± 0.04 |
| small, RoPE | 1.9e-3 | 0.70 ± 0.03 | 0.68 ± 0.02 | 0.66 ± 0.03 | -202.60 ± 232.35 | 0.75 ± 0.02 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.13 | 0.19 |
| small | 0.98 | 0.06 | 0.16 |
| large, RoPE | 1.00 | 0.15 | 0.27 |
| small, RoPE | 0.97 | 0.07 | 0.21 |

</details>

<details>
<summary>R² of the controls, held-out splits</summary>

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| odd/even | large | 0.99 | -1.32 | -24.48 |
| odd/even | small | 0.94 | -1.87 | -6.86 |
| odd/even | large, RoPE | 0.76 | -73.17 | -0.38 |
| odd/even | small, RoPE | 0.98 | -0.11 | 0.18 |
| 1st → 2nd half | large | 0.97 | -30.21 | -55.63 |
| 1st → 2nd half | small | 0.88 | -17.45 | -9.00 |
| 1st → 2nd half | large, RoPE | 1.00 | -0.08 | -0.55 |
| 1st → 2nd half | small, RoPE | 0.97 | -0.05 | 0.13 |
| 2nd → 1st half | large | 0.97 | -0.22 | -14.07 |
| 2nd → 1st half | small | 0.93 | -0.05 | -4.65 |
| 2nd → 1st half | large, RoPE | -8.56e+07 | -3.28e+09 | -74.03 |
| 2nd → 1st half | small, RoPE | -3.66 | -0.69 | -13.48 |

</details>

### ε = 0

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half | position-specific |
|---|---:|---:|---:|---:|---:|---:|
| large | 1.1e-6 | 0.88 ± 0.05 | -6.96 ± 7.80 | -28.60 ± 52.02 | -49.48 ± 99.65 | 0.97 ± 0.02 |
| small | 2.0e-4 | 0.54 ± 0.09 | -0.49 ± 0.73 | -1.77 ± 3.40 | -5.98 ± 5.64 | 0.79 ± 0.04 |
| large, RoPE | 4.5e-6 | 0.94 ± 0.03 | -0.28 ± 2.33 | 0.87 ± 0.11 | -4.42e+08 ± 9.87e+08 | 0.80 ± 0.34 |
| small, RoPE | 1.6e-3 | 0.65 ± 0.03 | 0.64 ± 0.03 | 0.60 ± 0.04 | -75.63 ± 105.67 | 0.71 ± 0.03 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.88 | 0.12 |
| small | 0.94 | 0.60 | 0.10 |
| large, RoPE | 1.00 | 0.90 | 0.19 |
| small, RoPE | 0.92 | 0.60 | 0.14 |

<details>
<summary>Process weighting</summary>

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half | position-specific |
|---|---:|---:|---:|---:|---:|---:|
| large | 1.1e-6 | 0.88 ± 0.05 | -6.99 ± 7.85 | -28.50 ± 51.74 | -50.04 ± 100.87 | 0.97 ± 0.02 |
| small | 2.0e-4 | 0.54 ± 0.09 | -0.49 ± 0.73 | -1.77 ± 3.39 | -5.99 ± 5.66 | 0.79 ± 0.04 |
| large, RoPE | 4.5e-6 | 0.94 ± 0.03 | -0.26 ± 2.27 | 0.87 ± 0.11 | -4.41e+08 ± 9.87e+08 | 0.80 ± 0.34 |
| small, RoPE | 1.6e-3 | 0.65 ± 0.03 | 0.64 ± 0.03 | 0.60 ± 0.04 | -75.51 ± 105.39 | 0.71 ± 0.03 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.88 | 0.12 |
| small | 0.94 | 0.60 | 0.10 |
| large, RoPE | 1.00 | 0.90 | 0.19 |
| small, RoPE | 0.92 | 0.60 | 0.14 |

</details>

<details>
<summary>R² of the controls, held-out splits</summary>

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| odd/even | large | 0.79 | -59.75 | -15.34 |
| odd/even | small | 0.40 | -1.39 | -4.64 |
| odd/even | large, RoPE | 0.98 | -6.73 | -1.11 |
| odd/even | small, RoPE | 0.92 | 0.45 | 0.02 |
| 1st → 2nd half | large | 0.70 | -139.50 | -40.53 |
| 1st → 2nd half | small | 0.12 | -70.10 | -4.63 |
| 1st → 2nd half | large, RoPE | 0.99 | 0.57 | -0.95 |
| 1st → 2nd half | small, RoPE | 0.91 | 0.49 | 0.02 |
| 2nd → 1st half | large | 0.59 | -7.43 | -7.43 |
| 2nd → 1st half | small | 0.76 | -0.99 | -2.73 |
| 2nd → 1st half | large, RoPE | -1.31e+06 | -3.92e+07 | -379.29 |
| 2nd → 1st half | small, RoPE | -2.43 | -36.71 | -32.89 |

</details>

The late-to-early split tests extrapolation across history lengths. At ε = 0, RRXOR synchronizes: after a few tokens the history usually determines the hidden state, and the mean belief entropy falls from 1.33 nats after one token to 0.05 after 16. At ε = 0.05, the corresponding entropies are 1.33 and 0.68 nats (8,192 process trajectories, seed 0). The distribution of residual activations also changes with length. A low late-to-early R² measures how the fitted readout transfers across these changes. A negative value means it does worse than predicting the test-set mean belief.

<a id="large-models-without-layernorm"></a>

### Linear attention and softmax attention at seed 0

Each model has four width-64 residual blocks, one width-8 attention head per block, and width-256 ReLU MLPs. All eight runs use the same training batches, ε = 0.05, and 100,000 updates. Within each pair, the linear-attention and softmax models start with identical weights. In the linear head, visible position $j$ contributes its value with weight $q_i^\top k_j/\sqrt{8n_i}$, where $n_i$ counts the visible positions including BOS. Switching LayerNorm off removes both normalizations in every block and the final one.

**Belief decoding on held-out trajectories.** Shared and position-specific scores pool the same test rows at lengths 1–31. The second probe fits a separate slope matrix and intercept at each length.

| Positions | LayerNorm | Attention | Test KL (nats/token) | Shared, process | Position-specific, process | Shared, uniform | Position-specific, uniform | Seed-0 files |
|---|---|---|---:|---:|---:|---:|---:|---|
| RoPE | On | Linear | 3.32e-04 | 0.8679 | 0.7777 | 0.8815 | 0.9205 | [Checkpoint](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/s0.json) |
| RoPE | On | Softmax | 8.39e-05 | 0.9821 | 0.9840 | 0.9841 | 0.9853 | [Checkpoint](./runs/L4_d64_rope/eps0.05/s0.pt) · [Probes](./runs/L4_d64_rope/eps0.05/s0.json) |
| RoPE | Off | Linear | 3.70e-04 | 0.8451 | 0.8880 | 0.8415 | 0.8943 | [Checkpoint](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/s0.json) |
| RoPE | Off | Softmax | 9.78e-05 | 0.9735 | 0.9773 | 0.9718 | 0.9758 | [Checkpoint](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.json) |
| Learned | On | Linear | 9.79e-05 | 0.8249 | 0.9886 | 0.8341 | 0.9819 | [Checkpoint](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/s0.json) |
| Learned | On | Softmax | 4.98e-05 | 0.9504 | 0.9912 | 0.9506 | 0.9890 | [Checkpoint](./runs/L4_d64/eps0.05/s0.pt) · [Probes](./runs/L4_d64/eps0.05/s0.json) |
| Learned | Off | Linear | 7.73e-05 | 0.8659 | -5.7073 | 0.8579 | 0.9128 | [Checkpoint](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/s0.json) |
| Learned | Off | Softmax | 2.61e-04 | 0.8993 | 0.9242 | 0.9012 | 0.9272 | [Checkpoint](./ablations/no-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64/eps0.05/s0.json) |

With learned positions and LayerNorm, the linear-attention model gives process-weighted R² of 0.825 for the shared decoder and 0.989 for the position-specific decoders. At history length 31 alone, the scores are 0.730 and 0.969. For the learned-position model without LayerNorm, the position-specific process score is -5.707. Its length-24 fit scores -178.3 on held-out trajectories, despite scores of 0.979 at length 16 and 0.951 at length 31.

#### Held-out-length belief probes

Each arrow gives the fitting lengths → scoring lengths for one shared decoder. Short histories have lengths 1–15 and long histories have lengths 16–31.

| Positions | LayerNorm | Attention | Process odd → even | Process short → long | Process long → short | Uniform odd → even | Uniform short → long | Uniform long → short |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RoPE | On | Linear | 0.867 | -13.90 | -1.178 | 0.880 | -23.05 | -0.797 |
| RoPE | On | Softmax | 0.601 | 0.975 | -2505.01 | 0.777 | 0.979 | -4016.61 |
| RoPE | Off | Linear | 0.844 | -8.310 | -0.776 | 0.839 | -5.104 | -0.926 |
| RoPE | Off | Softmax | 0.964 | 0.964 | -3017.88 | 0.961 | 0.964 | -2144.11 |
| Learned | On | Linear | -0.401 | -15.56 | -2.051 | -0.409 | -15.79 | -1.354 |
| Learned | On | Softmax | 0.744 | -3.754 | -1.200 | 0.846 | -6.603 | -1.736 |
| Learned | Off | Linear | -2.044 | -1841.42 | -22.20 | -2.381 | -2165.93 | -22.38 |
| Learned | Off | Softmax | -16.83 | -299.60 | -5260.25 | -11.16 | -245.42 | -2022.99 |

Use `--linear-attention` with `train.py` for the linear head, `--rope` or `--no-rope` for the position embeddings, and `--no-layernorm` to remove LayerNorm. The default head uses softmax.

## Setup

**Process.** MRRXOR (Mixing Random-Random-XOR) is a five-state hidden Markov model. It emits two independent random bits, then their XOR, and starts over. Before each emission, the hidden state jumps to one of the other four states with probability ε. With ε = 0 it is the RRXOR process of Crutchfield and Feldman (2003), studied by Shai et al. (2024). Belief states are computed exactly by Bayesian filtering from the stationary distribution.

**Mixing probabilities.** We run ε = 0.05 and ε = 0. With ε = 0.05, every binary sequence has positive probability, and the beliefs form a fractal set. With ε = 0, supported histories obey the XOR constraint, and the belief takes 36 distinct values, including the initial one.

**Models.** The large model is that of Shai et al. (2024), Appendix A.6: 4 layers, d_model 64, one attention head of dimension 8, ReLU MLPs of width 256, pre-LayerNorm, learned positional embeddings, causal attention, and no dropout (144k parameters). The small model has 2 layers, d_model 32, MLP width 128, and the same attention head (20k parameters).

The RoPE models are the large and small ones with rotary position embeddings (Su et al., 2021) on the queries and keys in place of the learned positional embeddings (142k and 19k parameters). Every weight matrix and embedding is drawn from N(0, σ²) with σ = 0.1; biases start at 0, and LayerNorm at gain 1 and bias 0.

**Training.** The network reads a beginning-of-sequence (BOS) token followed by the first 31 tokens of a sequence, so that its 32 outputs predict all 32 tokens. The loss is the mean next-token cross entropy on batches of 512 sequences sampled from the stationary process.

We use Adam with learning rate 1e-3 (otherwise PyTorch defaults), linear warmup over 1,000 steps, then cosine decay to 1e-5 at step 100,000. Every 1,000 steps we log the *test KL*, the mean KL divergence from the exact Bayes-optimal predictions to the model's predictions on a fixed, separately sampled set of 4,096 sequences.

**Probe.** The inputs are the four block inputs to the query, key, and value projections and the input to the output projection in the large model (320 features). The small model uses two block inputs and the final input (96 features). These are normalized residuals when LayerNorm is on and raw residuals when it is off. At history length $t$, each feature comes from position $t$, and the target is the posterior after the first $t$ tokens.

Each weighting uses 8,192 length-32 trajectories and the same 80/20 split by trajectory (probe seed 0). At ε = 0, the uniform probe reweights supported trajectories by inverse sequence probability. For every fit we center features and targets on the weighted fitting rows, solve weighted least squares, and recover the intercept from the fitting means. QR factors are combined across fitting positions, and an SVD gives the minimum-norm slopes at numerical rank. The relative singular-value cutoff is float64 machine epsilon times the larger of the original fitting-row count and the feature width.

R² pools squared errors over belief coordinates and scoring lengths relative to the weighted test-set mean. A negative value means the probe does worse than predicting that mean. Extrapolation to unseen lengths can give large negative scores when features vary there along directions that were weakly constrained during fitting. A constant target has undefined R², stored as `null`.

## Files

| File | What it does |
|---|---|
| `mrrxor.py` | The process: exact transition tensor, sampling, Bayesian belief states, optimal next-token probabilities |
| `model.py` | The transformer, with the number of layers, d_model, and learned or rotary position embeddings as parameters |
| `train.py` | Training for a fixed number of steps, logging the KL from Bayes-optimal predictions to the model's |
| `probing.py` | Float64 residual extraction, weighted affine least squares, scoring, and test KL |
| `probe.py` | Loads checkpoints and saves probe results with their provenance |
| `summarize.py` | Checks the saved probe results and prints Markdown tables |
| `run_sweep.sh` | Trains and probes ε = 0.05 and 0 with 5 seeds each (or the seeds in `SEEDS`), for one model size and kind of position embedding |
| `tests.py` | Self-contained checks of the process, the model, the probe and the scripts |

Each published run includes its final checkpoint (`s<seed>.pt`) and probe results (`s<seed>.json`). The results record the checkpoint and code hashes, training and probe settings, and numerical ranks. Per-length scores distinguish the shared decoder evaluated at each length (`r2_by_position_*`) from a decoder fitted at each length (`position_specific_r2_by_position_*`). The `init_` results use the network regenerated from its initialization seed. Logs and intermediate checkpoints stay local.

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

Training requires a fresh run directory and refuses to replace an existing final checkpoint or probe result. The sweep requires a new model directory under `RUNS_DIR` (default `runs`), so choose a fresh root to preserve the stored runs. The commands above save the reproduced models under `outputs/reproduction/`.

To print the tables from the saved probe results:

```sh
python summarize.py
```

For a different output root, use `python summarize.py outputs/reproduction`.

To rerun the probes on the stored checkpoints:

```sh
python probe.py runs/*/*/*.pt ablations/no-layernorm/*/*/*.pt ablations/linear-attention/*/*/*/*.pt
```

To follow a run while it trains, `python probe.py runs/<model>/eps<ε>/s<seed> --checkpoint latest` probes the checkpoint with the highest numeric step. With `--checkpoint all`, existing results are reused when their checkpoint, probe code, and settings match; missing or stale results are recomputed.

## Tests

```sh
python tests.py    # about half a minute
```

The tests compare the process, its belief states and its optimal predictions with a brute-force sum over hidden-state paths. They check that the model is causal and returns the stated features, that the probe pairs each position with the right belief, splits the rows and weights histories as described, and they run the scripts end to end on a tiny model.
