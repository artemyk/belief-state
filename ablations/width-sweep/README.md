# Residual-width sweep

We trained four-layer softmax transformers on MRRXOR at ε = 0.05 for 100,000 updates with seeds 0, 1, and 2. Each block has LayerNorm, one width-8 attention head, and a ReLU MLP with hidden width four times the residual width. We compare residual widths 4, 8, 16, and 64 with RoPE or learned absolute positions. Each seed determines the initialization and the stream of training batches. Within a seed, both encodings and all widths use the same batches of 128 length-32 sequences.

Attention projection weights start with standard deviation 0.001. The other weight matrices and embeddings start with standard deviation 0.1. Adam warms up over 250 updates to a learning rate of 0.001 and follows a cosine schedule down to 0.00001 at 100,000 updates. Training uses eager PyTorch on Apple Metal.

The [live table](https://belief-state.pages.dev/?view=means&batch=128&width=&positions=) reports next-token KL from the Bayes-optimal forecast to the model forecast and the shared, position-specific, and held-out-length belief probes. Both probe fits use float64 activations and 8,192 trajectories per weighting with probe seed 54321. Test KL uses the common held-out sample of 4,096 sequences. Each model directory contains the final checkpoint and full probe JSON for each seed.

## Results

Entries give the mean ± sample standard deviation across three training seeds. Test KL is in nats per token. Belief R² is for the shared ridge probe fitted and scored on process-sampled trajectories.

| Residual width | RoPE KL | Learned-position KL | RoPE belief R² | Learned-position belief R² |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.00424 ± 0.00084 | 0.0197 ± 0.0080 | 0.579 ± 0.050 | 0.399 ± 0.082 |
| 8 | 0.00117 ± 0.00031 | 0.00269 ± 0.00012 | 0.720 ± 0.057 | 0.627 ± 0.012 |
| 16 | 0.000528 ± 0.000082 | 0.00121 ± 0.00011 | 0.871 ± 0.037 | 0.719 ± 0.023 |
| 64 | 0.000364 ± 0.00012 | 0.000477 ± 0.00030 | 0.946 ± 0.019 | 0.911 ± 0.044 |

At widths 4, 8, and 16, RoPE had lower KL and higher belief R² in all three seeds. At width 64, the ordering reversed in seed 2, where learned positions gave KL 0.000133 and belief R² 0.960, compared with 0.000238 and 0.958 for RoPE. [Individual runs](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=)

## Reproduce

From the repository root, set `run_root` to a fresh output directory and run

```sh
run_root=outputs/width-sweep
for width in 4 8 16 64; do
  for positions in rope learned; do
    model=L4_d${width}
    position_flag=--no-rope
    if [ "$positions" = rope ]; then
      model=${model}_rope
      position_flag=--rope
    fi
    for seed in 0 1 2; do
      run=$run_root/$model/eps0.05/s$seed
      python train.py --layers 4 --d-model "$width" "$position_flag" \
        --eps 0.05 --seed "$seed" --steps 100000 --batch 128 --warmup 250 \
        --attention-init-std 0.001 --eager --out "$run"
      python probe.py "$run" --seed 54321
    done
  done
done
```
