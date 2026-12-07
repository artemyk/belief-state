# belief-state

A small, self-contained PyTorch implementation of a transformer trained on the MRRXOR process, with a held-out linear probe from its residual stream to the Bayesian belief state. The setup follows

> A. S. Shai, S. E. Marzen, L. Teixeira, A. G. Oldenziel, and P. M. Riechers, *Transformers represent belief state geometry in their residual stream*, NeurIPS 2024, [arXiv:2405.15943](https://arxiv.org/abs/2405.15943).

## Results

We compare large (4 layers, d_model 64) and small (2 layers, d_model 32) transformers with rotary or learned absolute position embeddings. The default is RoPE with a standard beginning-of-sequence (BOS) token. Each model is trained with 5 seeds for 100,000 steps, for ε = 0.05 and 0.

For each ε, the first table gives the *test KL*, the KL divergence from the Bayes-optimal next-token distribution to the model's at the end of training, and the held-out R² of a linear probe from the residual stream to the belief state, the posterior over the five hidden states given the history. The probe is scored on four splits of its rows:

- **Random:** fitted on history lengths 1–31 of 80% of the trajectories and scored at the same lengths on the other 20%.
- **Odd/even:** fitted on the odd positions (history lengths 1, 3, …, 31) of the training trajectories and scored on the even positions (2, 4, …, 30) of the test trajectories. No history is then shared between fitting and scoring, and the probe has to carry over to positions it has not seen.
- **1st → 2nd half:** fitted on history lengths 1–15 and scored on lengths 16–31, so that the probe has to carry over to positions farther from those it was fitted on. **2nd → 1st half** is the reverse.

The second table gives three controls for the random split, each fitted and scored using the same procedure. Controls for the other splits are shown in a collapsed table below:

- **Next-token distribution:** the target is the Bayes-optimal next-token distribution, which the network is trained to output.
- **Shuffled belief state:** the distinct belief states are randomly permuted among themselves. Histories with the same belief still share a target, but the targets no longer reflect the geometry of the beliefs. This measures the R² the probe gets for an arbitrary relabeling of the beliefs. At ε = 0, there are 35 distinct beliefs after nonempty histories.
- **Untrained network:** the belief-state probe on the network at initialization.

Entries are means over the seeds, with the standard deviation for the belief state. Probe scores use *uniform* weighting over complete length-32 trajectories with positive probability. At ε = 0, shorter prefixes are weighted by their numbers of supported continuations. The tables labeled “Process weighting” instead sample trajectories from the process, so typical histories dominate. Test KL always uses sequences sampled from the process.

### ε = 0.05

<!-- results eps0.05 -->

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---:|---:|---:|---:|---:|
| large | 6.1e-5 | 0.90 ± 0.04 | 0.85 ± 0.05 | 0.71 ± 0.09 | 0.30 ± 0.38 |
| small | 8.9e-4 | 0.64 ± 0.10 | 0.60 ± 0.10 | 0.45 ± 0.10 | 0.47 ± 0.03 |
| large, RoPE | 9.5e-5 | 0.97 ± 0.01 | 0.97 ± 0.01 | 0.96 ± 0.01 | -340.44 ± 208.01 |
| small, RoPE | 1.9e-3 | 0.72 ± 0.04 | 0.70 ± 0.04 | 0.69 ± 0.04 | -148.48 ± 91.02 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.02 | 0.18 |
| small | 0.97 | 0.01 | 0.17 |
| large, RoPE | 1.00 | 0.01 | 0.26 |
| small, RoPE | 0.97 | 0.01 | 0.24 |

<details>
<summary>Process weighting</summary>

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---:|---:|---:|---:|---:|
| large | 6.1e-5 | 0.89 ± 0.05 | 0.84 ± 0.07 | 0.69 ± 0.14 | 0.20 ± 0.50 |
| small | 8.9e-4 | 0.60 ± 0.11 | 0.56 ± 0.11 | 0.41 ± 0.09 | 0.45 ± 0.04 |
| large, RoPE | 9.5e-5 | 0.97 ± 0.01 | 0.95 ± 0.02 | 0.95 ± 0.02 | -382.30 ± 213.87 |
| small, RoPE | 1.9e-3 | 0.67 ± 0.03 | 0.66 ± 0.02 | 0.63 ± 0.03 | -203.26 ± 186.16 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 1.00 | 0.02 | 0.15 |
| small | 0.98 | 0.01 | 0.15 |
| large, RoPE | 1.00 | 0.02 | 0.21 |
| small, RoPE | 0.97 | 0.01 | 0.20 |

</details>

<details>
<summary>R² of the controls, held-out splits</summary>

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| odd/even | large | 1.00 | -0.01 | 0.16 |
| odd/even | small | 0.97 | -0.01 | 0.16 |
| odd/even | large, RoPE | 1.00 | -0.02 | 0.23 |
| odd/even | small, RoPE | 0.97 | -0.01 | 0.23 |
| 1st → 2nd half | large | 0.99 | -0.01 | 0.15 |
| 1st → 2nd half | small | 0.96 | 0.00 | 0.15 |
| 1st → 2nd half | large, RoPE | 1.00 | -0.01 | 0.15 |
| 1st → 2nd half | small, RoPE | 0.97 | 0.00 | 0.17 |
| 2nd → 1st half | large | 0.99 | 0.00 | 0.18 |
| 2nd → 1st half | small | 0.98 | 0.00 | 0.18 |
| 2nd → 1st half | large, RoPE | -6.67 | 0.00 | -40.41 |
| 2nd → 1st half | small, RoPE | -3.91 | 0.00 | -11.70 |

</details>

<!-- /results -->

### ε = 0

<!-- results eps0 -->

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---:|---:|---:|---:|---:|
| large | 1.1e-6 | 0.79 ± 0.09 | 0.71 ± 0.07 | 0.68 ± 0.07 | 0.34 ± 0.16 |
| small | 2.0e-4 | 0.49 ± 0.10 | 0.45 ± 0.11 | 0.40 ± 0.10 | -1.81 ± 4.82 |
| large, RoPE | 4.5e-6 | 0.92 ± 0.03 | 0.89 ± 0.04 | 0.87 ± 0.07 | -154.47 ± 105.37 |
| small, RoPE | 1.6e-3 | 0.64 ± 0.03 | 0.62 ± 0.03 | 0.59 ± 0.03 | -76.83 ± 107.70 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 0.99 | 0.74 | 0.09 |
| small | 0.93 | 0.52 | 0.09 |
| large, RoPE | 1.00 | 0.78 | 0.13 |
| small, RoPE | 0.92 | 0.56 | 0.13 |

<details>
<summary>Process weighting</summary>

**Test KL and belief-state R² by probe split**

| model | test KL | random | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---:|---:|---:|---:|---:|
| large | 1.1e-6 | 0.79 ± 0.09 | 0.71 ± 0.07 | 0.68 ± 0.07 | 0.34 ± 0.15 |
| small | 2.0e-4 | 0.49 ± 0.10 | 0.45 ± 0.11 | 0.40 ± 0.10 | -1.82 ± 4.84 |
| large, RoPE | 4.5e-6 | 0.92 ± 0.03 | 0.89 ± 0.04 | 0.87 ± 0.07 | -154.51 ± 105.52 |
| small, RoPE | 1.6e-3 | 0.64 ± 0.03 | 0.62 ± 0.03 | 0.59 ± 0.03 | -76.70 ± 107.41 |

**R² of the controls, random split**

| model | next-token distribution | shuffled belief state | untrained network |
|---|---:|---:|---:|
| large | 0.99 | 0.74 | 0.09 |
| small | 0.93 | 0.52 | 0.09 |
| large, RoPE | 1.00 | 0.77 | 0.13 |
| small, RoPE | 0.92 | 0.56 | 0.13 |

</details>

<details>
<summary>R² of the controls, held-out splits</summary>

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| odd/even | large | 0.98 | 0.59 | 0.08 |
| odd/even | small | 0.92 | 0.40 | 0.08 |
| odd/even | large, RoPE | 0.99 | 0.65 | 0.11 |
| odd/even | small, RoPE | 0.91 | 0.46 | 0.12 |
| 1st → 2nd half | large | 0.99 | 0.53 | 0.07 |
| 1st → 2nd half | small | 0.94 | 0.31 | 0.07 |
| 1st → 2nd half | large, RoPE | 0.99 | 0.67 | 0.06 |
| 1st → 2nd half | small, RoPE | 0.91 | 0.41 | 0.08 |
| 2nd → 1st half | large | 0.93 | 0.27 | 0.11 |
| 2nd → 1st half | small | 0.83 | -0.19 | 0.11 |
| 2nd → 1st half | large, RoPE | -2.48 | -90.03 | -19.51 |
| 2nd → 1st half | small, RoPE | -2.21 | -37.75 | -5.01 |

</details>

<!-- /results -->

The late-to-early split tests extrapolation across history lengths. At ε = 0, RRXOR synchronizes: after a few tokens the history usually determines the hidden state, and the mean belief entropy falls from 1.33 nats after one token to 0.05 after 16. At ε = 0.05, the corresponding entropies are 1.33 and 0.68 nats (8,192 process trajectories, seed 0). The distribution of residual activations also changes with length. A low late-to-early R² measures how the fitted readout transfers across these changes. A negative value means it does worse than predicting the test-set mean belief.

### Large models without LayerNorm

We trained each large model at ε = 0.05 for 100,000 updates with seed 0, removing the two LayerNorms in each block and the final LayerNorm. The MLPs, linear biases, training batches, and learning-rate schedule match the corresponding seed-0 baseline. The affine probe reads the four block inputs and the input to the output projection, giving 320 raw residual coordinates when LayerNorm is absent.

| Position embeddings | LayerNorm | Test KL (nats/token) | Belief R², process | Belief R², uniform | Seed-0 files |
|---|---|---:|---:|---:|---|
| RoPE | Off | 9.78e-5 | 0.9713 | 0.9709 | [Checkpoint](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.json) |
| RoPE | On | 8.39e-5 | 0.9748 | 0.9782 | [Checkpoint](./runs/L4_d64_rope/eps0.05/s0.pt) · [Probes](./runs/L4_d64_rope/eps0.05/s0.json) |
| Learned absolute | Off | 2.61e-4 | 0.8848 | 0.8878 | [Checkpoint](./ablations/no-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64/eps0.05/s0.json) |
| Learned absolute | On | 4.98e-5 | 0.9346 | 0.9355 | [Checkpoint](./runs/L4_d64/eps0.05/s0.pt) · [Probes](./runs/L4_d64/eps0.05/s0.json) |

The table above gives belief-state R² on the random trajectory split.

#### Held-out-length belief probes

Each column reports seed-0 belief-state R². The arrow gives the history lengths used to fit the affine probe and the lengths used to score it on held-out trajectories.

| History weighting | Fit → score | RoPE without LayerNorm | RoPE with LayerNorm | Learned without LayerNorm | Learned with LayerNorm |
|---|---|---:|---:|---:|---:|
| Process | Odd → even | 0.969 | 0.971 | 0.868 | 0.881 |
| Process | 1–15 → 16–31 | 0.959 | 0.965 | 0.794 | 0.826 |
| Process | 16–31 → 1–15 | -21.45 | -299.97 | 0.566 | 0.631 |
| Uniform | Odd → even | 0.968 | 0.976 | 0.851 | 0.875 |
| Uniform | 1–15 → 16–31 | 0.963 | 0.970 | 0.826 | 0.798 |
| Uniform | 16–31 → 1–15 | -15.39 | -92.20 | 0.514 | 0.542 |

For both RoPE models, probes fitted on short histories transfer well to long histories. In the reverse direction, removing LayerNorm reduces the extrapolation error, although both scores remain negative under each weighting. Both learned-position models have positive R² in both directions.

The linked probe files also contain next-token and shuffled-belief controls and probes at initialization. To reproduce the two training runs, rerun the probes on the published weights, or summarize the ablation results, use the commands below from the repository root.

```sh
python train.py --no-layernorm --rope --out outputs/no-layernorm/L4_d64_rope/eps0.05/s0
python train.py --no-layernorm --no-rope --out outputs/no-layernorm/L4_d64/eps0.05/s0
python probe.py ablations/no-layernorm/*/eps0.05/s0.pt
python summarize.py ablations/no-layernorm
```

### Linear attention and softmax attention at seed 0

We trained the four-block, width-64 models for 100,000 updates on MRRXOR at ε = 0.05. Each linear-attention run uses the initial weights, training batches, and Adam schedule of its seed-0 softmax counterpart. In the linear head, the weight on visible position $j$ at position $i$ is $q_i^\top k_j/\sqrt{8n_i}$, where 8 is the head dimension and $n_i$ is the number of visible positions including BOS. These signed weights act directly on the values.

**Prediction and belief decoding.** Test KL is the mean divergence from the exact Bayesian forecast on 4,096 process-sampled trajectories. The belief probe fits one affine map across history lengths 1–31 and scores it on held-out trajectories.

| Positions | LayerNorm | Attention | Test KL (nats/token) | Belief R², process | Belief R², uniform | Seed-0 files |
|---|---|---|---:|---:|---:|---|
| RoPE | On | Linear | 3.32e-04 | 0.8580 | 0.8721 | [Checkpoint](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/s0.json) |
| RoPE | On | Softmax | 8.39e-05 | 0.9748 | 0.9782 | [Checkpoint](./runs/L4_d64_rope/eps0.05/s0.pt) · [Probes](./runs/L4_d64_rope/eps0.05/s0.json) |
| RoPE | Off | Linear | 3.70e-04 | 0.8447 | 0.8413 | [Checkpoint](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/s0.json) |
| RoPE | Off | Softmax | 9.78e-05 | 0.9713 | 0.9709 | [Checkpoint](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64_rope/eps0.05/s0.json) |
| Learned absolute | On | Linear | 9.79e-05 | 0.7105 | 0.7340 | [Checkpoint](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/s0.json) |
| Learned absolute | On | Softmax | 4.98e-05 | 0.9346 | 0.9355 | [Checkpoint](./runs/L4_d64/eps0.05/s0.pt) · [Probes](./runs/L4_d64/eps0.05/s0.json) |
| Learned absolute | Off | Linear | 7.73e-05 | 0.8526 | 0.8458 | [Checkpoint](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/s0.json) |
| Learned absolute | Off | Softmax | 2.61e-04 | 0.8848 | 0.8878 | [Checkpoint](./ablations/no-layernorm/L4_d64/eps0.05/s0.pt) · [Probes](./ablations/no-layernorm/L4_d64/eps0.05/s0.json) |

At this seed, all four linear-attention models have lower pooled belief R² than their matched softmax models under both weightings. With learned positions and no LayerNorm, linear attention nevertheless gives a lower prediction KL (7.73e-5 versus 2.61e-4 nats/token).

**Belief R² at held-out history lengths.** Each arrow gives the fitting lengths → scoring lengths. Short histories have lengths 1–15 and long histories have lengths 16–31.

| Positions | LayerNorm | Attention | Process: odd → even | Process: short → long | Process: long → short | Uniform: odd → even | Uniform: short → long | Uniform: long → short |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RoPE | On | Linear | 0.855 | -3.365 | -1.466 | 0.868 | -8.971 | -0.731 |
| RoPE | On | Softmax | 0.971 | 0.965 | -299.97 | 0.976 | 0.970 | -92.20 |
| RoPE | Off | Linear | 0.843 | 0.115 | 0.593 | 0.838 | -1.801 | 0.527 |
| RoPE | Off | Softmax | 0.969 | 0.959 | -21.45 | 0.968 | 0.963 | -15.39 |
| Learned absolute | On | Linear | 0.546 | 0.401 | -0.233 | 0.581 | 0.473 | -0.322 |
| Learned absolute | On | Softmax | 0.881 | 0.826 | 0.631 | 0.875 | 0.798 | 0.542 |
| Learned absolute | Off | Linear | 0.810 | 0.597 | 0.601 | 0.810 | 0.513 | 0.654 |
| Learned absolute | Off | Softmax | 0.868 | 0.794 | 0.566 | 0.851 | 0.826 | 0.514 |

For RoPE with LayerNorm, the linear-attention probe transfers from odd to even lengths under process weighting (R² = 0.855), but its short-to-long score falls to −3.365. The matched softmax probe scores 0.971 and 0.965 on those splits.

To reproduce training, add `--linear-attention` to `train.py`, use `--rope` or `--no-rope` for the position embeddings, and add `--no-layernorm` for the unnormalized runs. The following command recomputes all four probe files from the published checkpoints.

```sh
python probe.py ablations/linear-attention/*/*/eps0.05/s0.pt
```

## Setup

**Process.** MRRXOR (Mixing Random-Random-XOR) is a five-state hidden Markov model. It emits two independent random bits, then their XOR, and starts over. Before each emission, the hidden state jumps to one of the other four states with probability ε. With ε = 0 it is the RRXOR process of Crutchfield and Feldman (2003), studied by Shai et al. (2024). Belief states are computed exactly by Bayesian filtering from the stationary distribution.

**Mixing probabilities.** We run ε = 0.05 and ε = 0. With ε = 0.05, every binary sequence has positive probability, and the beliefs form a fractal set. With ε = 0, supported histories obey the XOR constraint, and the belief takes 36 distinct values, including the initial one.

**Models.** The large model is that of Shai et al. (2024), Appendix A.6: 4 layers, d_model 64, one attention head of dimension 8, ReLU MLPs of width 256, pre-LayerNorm, learned positional embeddings, causal attention, and no dropout (144k parameters). The small model has 2 layers, d_model 32, MLP width 128, and the same attention head (20k parameters).

The RoPE models are the large and small ones with rotary position embeddings (Su et al., 2021) on the queries and keys in place of the learned positional embeddings (142k and 19k parameters). Every weight matrix and embedding is drawn from N(0, σ²) with σ = 0.1; biases start at 0, and LayerNorm at gain 1 and bias 0.

**Training.** The network reads a beginning-of-sequence (BOS) token followed by the first 31 tokens of a sequence, so that its 32 outputs predict all 32 tokens. The loss is the mean next-token cross entropy on batches of 512 sequences sampled from the stationary process.

We use Adam with learning rate 1e-3 (otherwise PyTorch defaults), linear warmup over 1,000 steps, then cosine decay to 1e-5 at step 100,000. Every 1,000 steps we log the *test KL*, the mean KL divergence from the exact Bayes-optimal predictions to the model's predictions on a fixed, separately sampled set of 4,096 sequences.

**Probe.** The features are the LayerNorm-ed input of each block and the LayerNorm-ed output of the last block, giving 320 features for the large model and 96 for the small one. At each history length n = 1, …, 31, the target is the Bayesian belief after the first n tokens.

For each weighting, we draw 8,192 trajectories of length 32 and split them 80/20 into training and test sets (probe seed 0). For each split, we fit one affine ridge probe shared across its fitting positions, with an unpenalized intercept. R² is computed on the held-out rows, pooled over the scoring positions and target coordinates.

We choose the ridge penalty separately for each target and weighting by **leave-one-position-out cross-validation**, using only the training trajectories. For each candidate penalty, we leave out one fitting position, fit on the others, and measure the weighted mean squared prediction error at the omitted position. We repeat this for every fitting position and choose the penalty with the lowest average error.

For example, for the odd/even split, we fit on all odd lengths except 1 and validate at 1, then leave out 3, and so on. Once we have chosen the penalty, we refit on all odd lengths and test on even lengths in the held-out trajectories.

We try 19 penalties, spaced by half-decades from 1e−8 to 10. Each is multiplied by the mean eigenvalue of the weighted feature covariance for that fit. For every split, we refit the final probe on all fitting rows at the chosen penalty.

R² is undefined when the target is constant, such as the next-bit probability after a single observation. These entries are stored as `null` and displayed as `undefined`.

## Files

| File | What it does |
|---|---|
| `mrrxor.py` | The process: exact transition tensor, sampling, Bayesian belief states, optimal next-token probabilities |
| `model.py` | The transformer, with the number of layers, d_model, and learned or rotary position embeddings as parameters |
| `train.py` | Training for a fixed number of steps, logging the KL from Bayes-optimal predictions to the model's |
| `probing.py` | Probe data preparation, ridge fitting, scoring, and test KL |
| `probe.py` | Loads checkpoints and saves probe results with their provenance |
| `summarize.py` | Checks the saved probe results and prints Markdown tables |
| `run_sweep.sh` | Trains and probes ε = 0.05 and 0 with 5 seeds each (or the seeds in `SEEDS`), for one model size and kind of position embedding |
| `tests.py` | Self-contained checks of the process, the model, the probe and the scripts |

Each run in `runs/L<layers>_d<d_model>[_rope]/eps<ε>/` includes the final checkpoint (`s<seed>.pt`) and its probe results (`s<seed>.json`), including the penalty chosen for each split, target, and weighting. The untrained network is regenerated from its seed. Logs and intermediate checkpoints stay local.

The BOS token is always available to subsequent positions under causal
attention. There is no BOS-visibility configuration or command-line option.

The transformer is separated into `Config`, rotary encoding, `Block`, and
`Transformer`. Each block uses the same forward method for ordinary sequences
and cached continuations. Its optional cache is a pair of key/value tensors
with shape `(batch, heads, positions, d_head)`; the returned pair includes the
new positions and preserves gradients through supplied cache entries. The
usual transformer logits and probe-feature interface is unchanged.

Each results file stores `config`, numeric `training_settings`, `probe_settings`, and the completed training `step`. SHA-256 hashes identify the checkpoint and numerical code used. Summarization verifies checkpoint identities and checks that the runs being compared have consistent settings.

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

Steps and warmup counts must be nonnegative; model dimensions, batch size, and logging/checkpoint intervals must be positive. Counts are checked before model initialization or output creation. Zero steps saves the untrained model. If a sweep fails or receives an interrupt or termination signal, it stops and waits for its remaining training jobs before exiting.

Learning rate and initialization scale must be finite and nonnegative. Training stops on a nonfinite loss or gradient. Test KL must be finite at logging, checkpoint, and final evaluation steps, and every saved model tensor is checked before writing a checkpoint. These checks detect numerical failure without clipping gradients or changing the optimizer.

Mixing probabilities must lie in `[0, 1]`; the probe's `--test-fraction` must be strictly between 0 and 1. Invalid and nonfinite values are rejected.

To print the tables from the saved probe results:

```sh
python summarize.py
```

For a different output root, use `python summarize.py outputs/reproduction`.

To rerun the probes on the stored checkpoints:

```sh
python probe.py runs/*/*/*.pt    # updates runs/<model>/eps<ε>/s<seed>.json
```

To follow a run while it trains, `python probe.py runs/<model>/eps<ε>/s<seed> --checkpoint latest` probes the checkpoint with the highest numeric step. With `--checkpoint all`, existing results are reused when their checkpoint, probe code, and settings match; missing or stale results are recomputed.

## Tests

```sh
python tests.py    # about half a minute
```

The tests compare the process, its belief states and its optimal predictions with a brute-force sum over hidden-state paths. They check that the model is causal and returns the stated features, that the probe pairs each position with the right belief, splits the rows and weights histories as described, and they run the scripts end to end on a tiny model.
