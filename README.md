# belief-state

A small, self-contained PyTorch implementation of a transformer trained on the MRRXOR process, with a held-out linear probe from its residual stream to the Bayesian belief state. The setup follows

> A. S. Shai, S. E. Marzen, L. Teixeira, A. G. Oldenziel, and P. M. Riechers, *Transformers represent belief state geometry in their residual stream*, NeurIPS 2024, [arXiv:2405.15943](https://arxiv.org/abs/2405.15943).

## Results

Each comparison gives two tables of held-out belief R², **with ridge** and **without ridge**. Each pair uses the same model weights, float64 residual activations, training trajectories, and test trajectories. The belief is the posterior over the five hidden states after the observed prefix. A shared probe uses the same slope matrix and intercept at every position. A position-specific probe fits a separate affine map at each length and pools the held-out predictions across lengths.

- **Shared** fits one probe on lengths 1–31 and scores it at the same lengths on held-out trajectories. **Position-specific** uses the same fitting and scoring trajectories.
- **Odd/even** fits one probe on odd lengths and tests it on even lengths. **1st → 2nd half** fits on lengths 1–15 and tests on 16–31. **2nd → 1st half** reverses these ranges.
- The controls use the exact next-token distribution as target, a random permutation of the distinct beliefs as target, or the residual stream of the untrained model as input.

Each table reports process weighting and uniform weighting over supported length-32 trajectories. Test KL always measures the mean divergence from the exact Bayesian forecast on process-sampled sequences.

<a id="large-models-without-layernorm"></a>

### Linear attention and softmax attention at seed 0

Each model has four width-64 residual blocks, one width-8 attention head per block, and width-256 ReLU MLPs. All eight runs use the same training batches, ε = 0.05, and 100,000 updates. Within each pair, the linear-attention and softmax models start with identical weights. In the linear head, visible position $j$ contributes its value with weight $q_i^\top k_j/\sqrt{8n_i}$, where $n_i$ counts the visible positions including BOS. Switching LayerNorm off removes both normalizations in every block and the final one.

<a id="held-out-length-belief-probes"></a>

Both tables give shared and position-specific belief R² on held-out trajectories, followed by the three held-out-length scores. Each attention label links to the checkpoint and its full probe results.

**With ridge**

| positions | LayerNorm | attention | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| RoPE | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/) | process | 3.32e-04 | 0.8580 | 0.9025 | 0.8550 | -3.3645 | -1.4658 |
| RoPE | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/) | uniform | 3.32e-04 | 0.8721 | 0.9132 | 0.8676 | -8.9712 | -0.7313 |
| RoPE | On | [Softmax](./runs/L4_d64_rope/eps0.05/) | process | 8.39e-05 | 0.9748 | 0.9810 | 0.9714 | 0.9654 | -299.98 |
| RoPE | On | [Softmax](./runs/L4_d64_rope/eps0.05/) | uniform | 8.39e-05 | 0.9782 | 0.9826 | 0.9760 | 0.9705 | -92.17 |
| RoPE | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/) | process | 3.70e-04 | 0.8447 | 0.8918 | 0.8428 | 0.1149 | 0.5934 |
| RoPE | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/) | uniform | 3.70e-04 | 0.8413 | 0.8944 | 0.8383 | -1.8012 | 0.5274 |
| RoPE | Off | [Softmax](./ablations/no-layernorm/L4_d64_rope/eps0.05/) | process | 9.78e-05 | 0.9713 | 0.9772 | 0.9692 | 0.9589 | -21.45 |
| RoPE | Off | [Softmax](./ablations/no-layernorm/L4_d64_rope/eps0.05/) | uniform | 9.78e-05 | 0.9709 | 0.9758 | 0.9678 | 0.9631 | -15.39 |
| Learned | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/) | process | 9.79e-05 | 0.7105 | 0.9856 | 0.5465 | 0.4006 | -0.2335 |
| Learned | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/) | uniform | 9.79e-05 | 0.7340 | 0.9785 | 0.5815 | 0.4734 | -0.3223 |
| Learned | On | [Softmax](./runs/L4_d64/eps0.05/) | process | 4.98e-05 | 0.9346 | 0.9893 | 0.8809 | 0.8261 | 0.6310 |
| Learned | On | [Softmax](./runs/L4_d64/eps0.05/) | uniform | 4.98e-05 | 0.9355 | 0.9873 | 0.8750 | 0.7984 | 0.5423 |
| Learned | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/) | process | 7.73e-05 | 0.8526 | 0.9770 | 0.8105 | 0.5967 | 0.6005 |
| Learned | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/) | uniform | 7.73e-05 | 0.8458 | 0.9681 | 0.8096 | 0.5129 | 0.6543 |
| Learned | Off | [Softmax](./ablations/no-layernorm/L4_d64/eps0.05/) | process | 2.61e-04 | 0.8848 | 0.9233 | 0.8676 | 0.7938 | 0.5661 |
| Learned | Off | [Softmax](./ablations/no-layernorm/L4_d64/eps0.05/) | uniform | 2.61e-04 | 0.8878 | 0.9268 | 0.8507 | 0.8258 | 0.5137 |

**Without ridge**

| positions | LayerNorm | attention | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| RoPE | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/) | process | 3.32e-04 | 0.8679 | 0.7777 | 0.8674 | -13.90 | -1.1775 |
| RoPE | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64_rope/eps0.05/) | uniform | 3.32e-04 | 0.8815 | 0.9205 | 0.8803 | -23.05 | -0.7971 |
| RoPE | On | [Softmax](./runs/L4_d64_rope/eps0.05/) | process | 8.39e-05 | 0.9821 | 0.9840 | 0.6010 | 0.9753 | -2505.01 |
| RoPE | On | [Softmax](./runs/L4_d64_rope/eps0.05/) | uniform | 8.39e-05 | 0.9841 | 0.9853 | 0.7766 | 0.9789 | -4016.61 |
| RoPE | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/) | process | 3.70e-04 | 0.8451 | 0.8880 | 0.8436 | -8.3098 | -0.7758 |
| RoPE | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64_rope/eps0.05/) | uniform | 3.70e-04 | 0.8415 | 0.8943 | 0.8393 | -5.1040 | -0.9256 |
| RoPE | Off | [Softmax](./ablations/no-layernorm/L4_d64_rope/eps0.05/) | process | 9.78e-05 | 0.9735 | 0.9773 | 0.9641 | 0.9639 | -3017.88 |
| RoPE | Off | [Softmax](./ablations/no-layernorm/L4_d64_rope/eps0.05/) | uniform | 9.78e-05 | 0.9718 | 0.9758 | 0.9615 | 0.9639 | -2144.11 |
| Learned | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/) | process | 9.79e-05 | 0.8249 | 0.9886 | -0.4012 | -15.56 | -2.0507 |
| Learned | On | [Linear](./ablations/linear-attention/with-layernorm/L4_d64/eps0.05/) | uniform | 9.79e-05 | 0.8341 | 0.9819 | -0.4089 | -15.79 | -1.3543 |
| Learned | On | [Softmax](./runs/L4_d64/eps0.05/) | process | 4.98e-05 | 0.9504 | 0.9912 | 0.7435 | -3.7545 | -1.2002 |
| Learned | On | [Softmax](./runs/L4_d64/eps0.05/) | uniform | 4.98e-05 | 0.9506 | 0.9890 | 0.8455 | -6.6033 | -1.7364 |
| Learned | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/) | process | 7.73e-05 | 0.8659 | -5.7073 | -2.0440 | -1841.42 | -22.20 |
| Learned | Off | [Linear](./ablations/linear-attention/no-layernorm/L4_d64/eps0.05/) | uniform | 7.73e-05 | 0.8579 | 0.9128 | -2.3813 | -2165.93 | -22.38 |
| Learned | Off | [Softmax](./ablations/no-layernorm/L4_d64/eps0.05/) | process | 2.61e-04 | 0.8993 | 0.9242 | -16.83 | -299.60 | -5260.25 |
| Learned | Off | [Softmax](./ablations/no-layernorm/L4_d64/eps0.05/) | uniform | 2.61e-04 | 0.9012 | 0.9272 | -11.16 | -245.42 | -2022.99 |

For linear attention with learned positions and no LayerNorm, the length-24 process-weighted probe gives R² = -178.3 without ridge and 0.970 with ridge. Pooling the position-specific predictions over all lengths gives -5.707 and 0.977, respectively. With LayerNorm, the position-specific scores are high under both fits (0.989 without ridge and 0.986 with ridge).

Use `--linear-attention` with `train.py` for the linear head, `--rope` or `--no-rope` for the position embeddings, and `--no-layernorm` to remove LayerNorm. The default head uses softmax.

### Five-seed softmax sweep

The large models have four layers of width 64 and the small models have two layers of width 32. Each row gives the mean over five seeds at 100,000 updates, with the sample standard deviation for belief R². Both sizes use LayerNorm. “RoPE” denotes rotary positions and the other rows use learned absolute positions.

### ε = 0.05

**With ridge**

| model | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---:|---:|---:|---:|---:|---:|
| large | process | 6.1e-5 | 0.89 ± 0.05 | 0.99 ± 0.00 | 0.84 ± 0.07 | 0.69 ± 0.14 | 0.20 ± 0.50 |
| large | uniform | 6.1e-5 | 0.90 ± 0.04 | 0.99 ± 0.00 | 0.85 ± 0.05 | 0.71 ± 0.09 | 0.30 ± 0.38 |
| small | process | 8.9e-4 | 0.60 ± 0.11 | 0.89 ± 0.04 | 0.56 ± 0.11 | 0.41 ± 0.09 | 0.45 ± 0.04 |
| small | uniform | 8.9e-4 | 0.64 ± 0.10 | 0.90 ± 0.03 | 0.60 ± 0.10 | 0.45 ± 0.10 | 0.47 ± 0.03 |
| large, RoPE | process | 9.5e-5 | 0.97 ± 0.01 | 0.97 ± 0.01 | 0.95 ± 0.02 | 0.95 ± 0.02 | -382.24 ± 213.83 |
| large, RoPE | uniform | 9.5e-5 | 0.97 ± 0.01 | 0.98 ± 0.00 | 0.97 ± 0.01 | 0.96 ± 0.01 | -340.41 ± 208.00 |
| small, RoPE | process | 1.9e-3 | 0.67 ± 0.03 | 0.74 ± 0.03 | 0.66 ± 0.02 | 0.63 ± 0.03 | -203.27 ± 186.16 |
| small, RoPE | uniform | 1.9e-3 | 0.72 ± 0.04 | 0.78 ± 0.04 | 0.70 ± 0.04 | 0.69 ± 0.04 | -148.48 ± 91.02 |

**Without ridge**

| model | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---:|---:|---:|---:|---:|---:|
| large | process | 6.1e-5 | 0.92 ± 0.04 | 0.99 ± 0.00 | 0.36 ± 0.52 | -1.79 ± 1.34 | -2.15 ± 2.24 |
| large | uniform | 6.1e-5 | 0.93 ± 0.03 | 0.99 ± 0.00 | 0.44 ± 0.40 | -2.06 ± 2.69 | -1.42 ± 1.41 |
| small | process | 8.9e-4 | 0.66 ± 0.11 | 0.91 ± 0.04 | 0.30 ± 0.17 | -1.30 ± 1.15 | -13.76 ± 29.57 |
| small | uniform | 8.9e-4 | 0.69 ± 0.10 | 0.91 ± 0.03 | 0.30 ± 0.10 | -1.75 ± 2.86 | -6.90 ± 13.99 |
| large, RoPE | process | 9.5e-5 | 0.97 ± 0.01 | 0.96 ± 0.04 | -19.12 ± 42.57 | 0.96 ± 0.01 | -1.98e+09 ± 4.36e+09 |
| large, RoPE | uniform | 9.5e-5 | 0.98 ± 0.00 | -219.88 ± 493.81 | -6.20 ± 13.27 | 0.97 ± 0.01 | -1.58e+09 ± 3.41e+09 |
| small, RoPE | process | 1.9e-3 | 0.70 ± 0.03 | 0.75 ± 0.02 | 0.68 ± 0.02 | 0.66 ± 0.03 | -202.60 ± 232.35 |
| small, RoPE | uniform | 1.9e-3 | 0.75 ± 0.04 | 0.79 ± 0.04 | 0.72 ± 0.04 | 0.72 ± 0.05 | -136.26 ± 107.78 |

<details>
<summary>Controls with ridge</summary>

**Process weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.02 | 0.15 |
| random | small | 0.98 | 0.01 | 0.15 |
| random | large, RoPE | 1.00 | 0.02 | 0.21 |
| random | small, RoPE | 0.97 | 0.01 | 0.20 |
| odd/even | large | 1.00 | 0.00 | 0.14 |
| odd/even | small | 0.98 | 0.00 | 0.14 |
| odd/even | large, RoPE | 1.00 | 0.00 | 0.18 |
| odd/even | small, RoPE | 0.97 | 0.00 | 0.19 |
| 1st → 2nd half | large | 0.99 | -0.01 | 0.12 |
| 1st → 2nd half | small | 0.98 | -0.01 | 0.12 |
| 1st → 2nd half | large, RoPE | 1.00 | -0.01 | 0.12 |
| 1st → 2nd half | small, RoPE | 0.96 | -0.01 | 0.14 |
| 2nd → 1st half | large | 0.99 | 0.00 | 0.17 |
| 2nd → 1st half | small | 0.98 | 0.00 | 0.17 |
| 2nd → 1st half | large, RoPE | -5.90 | 0.00 | -37.82 |
| 2nd → 1st half | small, RoPE | -0.28 | 0.00 | -4.51 |

**Uniform weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.02 | 0.18 |
| random | small | 0.97 | 0.01 | 0.17 |
| random | large, RoPE | 1.00 | 0.01 | 0.26 |
| random | small, RoPE | 0.97 | 0.01 | 0.24 |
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
| 2nd → 1st half | large, RoPE | -6.68 | 0.00 | -40.41 |
| 2nd → 1st half | small, RoPE | -3.91 | 0.00 | -11.70 |

</details>

<details>
<summary>Controls without ridge</summary>

**Process weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.13 | 0.19 |
| random | small | 0.98 | 0.06 | 0.16 |
| random | large, RoPE | 1.00 | 0.15 | 0.27 |
| random | small, RoPE | 0.97 | 0.07 | 0.21 |
| odd/even | large | 1.00 | -1.29 | -17.37 |
| odd/even | small | 0.97 | -4.11 | -5.95 |
| odd/even | large, RoPE | 0.95 | -167.47 | -0.73 |
| odd/even | small, RoPE | 0.97 | -0.11 | 0.12 |
| 1st → 2nd half | large | 0.98 | -29.01 | -47.11 |
| 1st → 2nd half | small | 0.94 | -33.52 | -6.28 |
| 1st → 2nd half | large, RoPE | 1.00 | -0.09 | -0.66 |
| 1st → 2nd half | small, RoPE | 0.96 | -0.05 | 0.09 |
| 2nd → 1st half | large | 0.98 | -0.23 | -8.87 |
| 2nd → 1st half | small | 0.98 | -0.18 | -3.43 |
| 2nd → 1st half | large, RoPE | -5.61e+07 | -4.17e+09 | -135.50 |
| 2nd → 1st half | small, RoPE | -0.19 | -0.60 | -9.11 |

**Uniform weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.11 | 0.24 |
| random | small | 0.97 | 0.06 | 0.20 |
| random | large, RoPE | 1.00 | 0.13 | 0.32 |
| random | small, RoPE | 0.98 | 0.06 | 0.26 |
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

**With ridge**

| model | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---:|---:|---:|---:|---:|---:|
| large | process | 1.1e-6 | 0.79 ± 0.09 | 0.96 ± 0.03 | 0.71 ± 0.07 | 0.68 ± 0.07 | 0.34 ± 0.15 |
| large | uniform | 1.1e-6 | 0.79 ± 0.09 | 0.96 ± 0.03 | 0.71 ± 0.07 | 0.68 ± 0.07 | 0.34 ± 0.16 |
| small | process | 2.0e-4 | 0.49 ± 0.10 | 0.77 ± 0.05 | 0.45 ± 0.11 | 0.40 ± 0.10 | -1.84 ± 4.88 |
| small | uniform | 2.0e-4 | 0.49 ± 0.10 | 0.77 ± 0.05 | 0.45 ± 0.11 | 0.40 ± 0.10 | -1.83 ± 4.87 |
| large, RoPE | process | 4.5e-6 | 0.92 ± 0.03 | 0.95 ± 0.02 | 0.89 ± 0.04 | 0.87 ± 0.07 | -154.50 ± 105.52 |
| large, RoPE | uniform | 4.5e-6 | 0.92 ± 0.03 | 0.95 ± 0.02 | 0.89 ± 0.04 | 0.87 ± 0.07 | -154.46 ± 105.37 |
| small, RoPE | process | 1.6e-3 | 0.64 ± 0.03 | 0.70 ± 0.04 | 0.62 ± 0.03 | 0.59 ± 0.03 | -76.70 ± 107.41 |
| small, RoPE | uniform | 1.6e-3 | 0.64 ± 0.03 | 0.70 ± 0.04 | 0.62 ± 0.03 | 0.59 ± 0.03 | -76.82 ± 107.69 |

**Without ridge**

| model | weighting | test KL | shared | position-specific | odd/even | 1st → 2nd half | 2nd → 1st half |
|---|---|---:|---:|---:|---:|---:|---:|
| large | process | 1.1e-6 | 0.88 ± 0.05 | 0.97 ± 0.02 | -6.99 ± 7.85 | -28.50 ± 51.74 | -50.04 ± 100.87 |
| large | uniform | 1.1e-6 | 0.88 ± 0.05 | 0.97 ± 0.02 | -6.96 ± 7.80 | -28.60 ± 52.02 | -49.48 ± 99.65 |
| small | process | 2.0e-4 | 0.54 ± 0.09 | 0.79 ± 0.04 | -0.49 ± 0.73 | -1.77 ± 3.39 | -5.99 ± 5.66 |
| small | uniform | 2.0e-4 | 0.54 ± 0.09 | 0.79 ± 0.04 | -0.49 ± 0.73 | -1.77 ± 3.40 | -5.98 ± 5.64 |
| large, RoPE | process | 4.5e-6 | 0.94 ± 0.03 | 0.80 ± 0.34 | -0.26 ± 2.27 | 0.87 ± 0.11 | -4.41e+08 ± 9.87e+08 |
| large, RoPE | uniform | 4.5e-6 | 0.94 ± 0.03 | 0.80 ± 0.34 | -0.28 ± 2.33 | 0.87 ± 0.11 | -4.42e+08 ± 9.87e+08 |
| small, RoPE | process | 1.6e-3 | 0.65 ± 0.03 | 0.71 ± 0.03 | 0.64 ± 0.03 | 0.60 ± 0.04 | -75.51 ± 105.39 |
| small, RoPE | uniform | 1.6e-3 | 0.65 ± 0.03 | 0.71 ± 0.03 | 0.64 ± 0.03 | 0.60 ± 0.04 | -75.63 ± 105.67 |

<details>
<summary>Controls with ridge</summary>

**Process weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 0.99 | 0.74 | 0.09 |
| random | small | 0.93 | 0.52 | 0.09 |
| random | large, RoPE | 1.00 | 0.77 | 0.13 |
| random | small, RoPE | 0.92 | 0.56 | 0.13 |
| odd/even | large | 0.98 | 0.59 | 0.08 |
| odd/even | small | 0.92 | 0.40 | 0.08 |
| odd/even | large, RoPE | 0.99 | 0.65 | 0.11 |
| odd/even | small, RoPE | 0.91 | 0.45 | 0.12 |
| 1st → 2nd half | large | 0.99 | 0.53 | 0.07 |
| 1st → 2nd half | small | 0.94 | 0.31 | 0.07 |
| 1st → 2nd half | large, RoPE | 0.99 | 0.66 | 0.06 |
| 1st → 2nd half | small, RoPE | 0.91 | 0.41 | 0.08 |
| 2nd → 1st half | large | 0.93 | 0.27 | 0.11 |
| 2nd → 1st half | small | 0.83 | -0.18 | 0.11 |
| 2nd → 1st half | large, RoPE | -2.60 | -90.47 | -19.48 |
| 2nd → 1st half | small, RoPE | -2.20 | -37.58 | -5.03 |

**Uniform weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 0.99 | 0.74 | 0.09 |
| random | small | 0.93 | 0.52 | 0.09 |
| random | large, RoPE | 1.00 | 0.78 | 0.13 |
| random | small, RoPE | 0.92 | 0.56 | 0.13 |
| odd/even | large | 0.98 | 0.59 | 0.08 |
| odd/even | small | 0.92 | 0.40 | 0.08 |
| odd/even | large, RoPE | 0.99 | 0.65 | 0.11 |
| odd/even | small, RoPE | 0.91 | 0.46 | 0.12 |
| 1st → 2nd half | large | 0.99 | 0.53 | 0.07 |
| 1st → 2nd half | small | 0.94 | 0.31 | 0.07 |
| 1st → 2nd half | large, RoPE | 0.99 | 0.67 | 0.06 |
| 1st → 2nd half | small, RoPE | 0.91 | 0.41 | 0.08 |
| 2nd → 1st half | large | 0.93 | 0.27 | 0.11 |
| 2nd → 1st half | small | 0.83 | -0.18 | 0.11 |
| 2nd → 1st half | large, RoPE | -2.48 | -90.04 | -19.51 |
| 2nd → 1st half | small, RoPE | -2.21 | -37.75 | -5.01 |

</details>

<details>
<summary>Controls without ridge</summary>

**Process weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.88 | 0.12 |
| random | small | 0.94 | 0.60 | 0.10 |
| random | large, RoPE | 1.00 | 0.90 | 0.19 |
| random | small, RoPE | 0.92 | 0.60 | 0.14 |
| odd/even | large | 0.79 | -59.73 | -15.33 |
| odd/even | small | 0.40 | -1.39 | -4.63 |
| odd/even | large, RoPE | 0.98 | -6.70 | -1.11 |
| odd/even | small, RoPE | 0.92 | 0.45 | 0.02 |
| 1st → 2nd half | large | 0.70 | -139.92 | -40.55 |
| 1st → 2nd half | small | 0.13 | -70.02 | -4.63 |
| 1st → 2nd half | large, RoPE | 0.99 | 0.57 | -0.95 |
| 1st → 2nd half | small, RoPE | 0.91 | 0.49 | 0.02 |
| 2nd → 1st half | large | 0.56 | -7.56 | -7.43 |
| 2nd → 1st half | small | 0.76 | -0.99 | -2.73 |
| 2nd → 1st half | large, RoPE | -1.33e+06 | -3.97e+07 | -378.50 |
| 2nd → 1st half | small, RoPE | -2.41 | -36.55 | -32.93 |

**Uniform weighting**

| split | model | next-token distribution | shuffled belief state | untrained network |
|---|---|---:|---:|---:|
| random | large | 1.00 | 0.88 | 0.12 |
| random | small | 0.94 | 0.60 | 0.10 |
| random | large, RoPE | 1.00 | 0.90 | 0.19 |
| random | small, RoPE | 0.92 | 0.60 | 0.14 |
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

## Setup

**Process.** MRRXOR (Mixing Random-Random-XOR) is a five-state hidden Markov model. It emits two independent random bits, then their XOR, and starts over. Before each emission, the hidden state jumps to one of the other four states with probability ε. With ε = 0 it is the RRXOR process of Crutchfield and Feldman (2003), studied by Shai et al. (2024). Belief states are computed exactly by Bayesian filtering from the stationary distribution.

**Mixing probabilities.** We run ε = 0.05 and ε = 0. With ε = 0.05, every binary sequence has positive probability, and the beliefs form a fractal set. With ε = 0, supported histories obey the XOR constraint, and the belief takes 36 distinct values, including the initial one.

**Models.** The large model is that of Shai et al. (2024), Appendix A.6: 4 layers, d_model 64, one attention head of dimension 8, ReLU MLPs of width 256, pre-LayerNorm, learned positional embeddings, causal attention, and no dropout (144k parameters). The small model has 2 layers, d_model 32, MLP width 128, and the same attention head (20k parameters).

The RoPE models are the large and small ones with rotary position embeddings (Su et al., 2021) on the queries and keys in place of the learned positional embeddings (142k and 19k parameters). Every weight matrix and embedding is drawn from N(0, σ²) with σ = 0.1; biases start at 0, and LayerNorm at gain 1 and bias 0.

**Training.** The network reads a beginning-of-sequence (BOS) token followed by the first 31 tokens of a sequence, so that its 32 outputs predict all 32 tokens. The loss is the mean next-token cross entropy on batches of 512 sequences sampled from the stationary process.

We use Adam with learning rate 1e-3 (otherwise PyTorch defaults), linear warmup over 1,000 steps, then cosine decay to 1e-5 at step 100,000. Every 1,000 steps we log the *test KL*, the mean KL divergence from the exact Bayes-optimal predictions to the model's predictions on a fixed, separately sampled set of 4,096 sequences.

**Probe.** The inputs are the four block inputs to the query, key, and value projections and the input to the output projection in the large model (320 features). The small model uses two block inputs and the final input (96 features). These are normalized residuals when LayerNorm is on and raw residuals when it is off. At history length $t$, each feature comes from position $t$, and the target is the posterior after the first $t$ tokens.

Each weighting uses 8,192 length-32 trajectories and the same 80/20 split by trajectory (probe seed 0). At ε = 0, the uniform probe reweights supported trajectories by inverse sequence probability. Both methods center features and targets using the fitting weights and leave the intercept unpenalized. For the unregularized fit, QR factors are combined across fitting positions, and an SVD gives the minimum-norm slopes at numerical rank. The relative singular-value cutoff is float64 machine epsilon times the larger of the original fitting-row count and the feature width.

For ridge, each candidate penalty is a multiple of the mean eigenvalue of the weighted feature covariance for that fit. We try 19 multipliers from $10^{-8}$ to $10$ in half-decades. Each target and weighting chooses its multiplier by the mean weighted validation error, then refits on all fitting rows. The shared and held-out-length probes leave out one fitting length at a time. A position-specific probe tunes on five folds of fitting trajectories at its own length (fold seed 0). The outer test trajectories and held-out scoring lengths play no part in selection.

R² pools squared errors over belief coordinates and scoring lengths relative to the weighted test-set mean. A negative value means the probe does worse than predicting that mean. Extrapolation to unseen lengths can give large negative scores when features vary there along directions that were weakly constrained during fitting. A constant target has undefined R², stored as `null`.

## Files

| File | What it does |
|---|---|
| `mrrxor.py` | The process: exact transition tensor, sampling, Bayesian belief states, optimal next-token probabilities |
| `model.py` | The transformer, with the number of layers, d_model, and learned or rotary position embeddings as parameters |
| `train.py` | Training for a fixed number of steps, logging the KL from Bayes-optimal predictions to the model's |
| `probing.py` | Float64 residual extraction, weighted affine least squares, scoring, and test KL |
| `ridge.py` | Weighted affine ridge paths and cross-validation |
| `probe.py` | Loads checkpoints and saves probe results with their provenance |
| `summarize.py` | Checks the saved probe results and prints Markdown tables |
| `run_sweep.sh` | Trains and probes ε = 0.05 and 0 with 5 seeds each (or the seeds in `SEEDS`), for one model size and kind of position embedding |
| `tests.py` | Self-contained checks of the process, the model, the probe and the scripts |

Each published run includes its final checkpoint (`s<seed>.pt`) and probe results (`s<seed>.json`). The top-level scores are unregularized. The `ridge` object contains the corresponding scores and selected penalty multipliers. Each file also records checkpoint and code hashes, training and probe settings, and unregularized numerical ranks. Per-length scores distinguish the shared decoder evaluated at each length (`r2_by_position_*`) from a decoder fitted at each length (`position_specific_r2_by_position_*`). The `init_` results use the network regenerated from its initialization seed. Logs and intermediate checkpoints stay local.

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
python summarize.py               # five-seed sweeps
python summarize.py --seed-zero   # matched softmax and linear-attention checkpoints
```

For a different output root, use `python summarize.py outputs/reproduction`.

To rerun the probes on the stored checkpoints:

```sh
python probe.py runs/*/*/*.pt ablations/no-layernorm/*/*/*.pt ablations/linear-attention/*/*/*/*.pt
```

The default probe extracts features and fits readouts in float64 on CPU. It evaluates independent ridge folds and wide position-specific fits concurrently. On a Mac with Metal available, `python probe.py --device mps <checkpoint>` extracts float32 features on the GPU and still fits both readouts in float64 on CPU. Float32 activations can change the numerical rank and the least-squares scores. Metal results record their activation precision and are stored in an `mps/` subdirectory alongside the usual result.

To follow a run while it trains, `python probe.py runs/<model>/eps<ε>/s<seed> --checkpoint latest` probes the checkpoint with the highest numeric step. With `--checkpoint all`, existing results are reused when their checkpoint, probe code, and settings match; missing or stale results are recomputed.

## Tests

```sh
python tests.py    # about half a minute
```

The tests compare the process, its belief states and its optimal predictions with a brute-force sum over hidden-state paths. They check that the model is causal and returns the stated features, that the probe pairs each position with the right belief, splits the rows and weights histories as described, and they run the scripts end to end on a tiny model.
