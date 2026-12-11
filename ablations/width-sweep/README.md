# Residual-width sweep

Eight four-layer softmax transformers were trained on MRRXOR at ε = 0.05 for 100,000 updates with seed 0. Each block has LayerNorm, one width-8 attention head, and a ReLU MLP with hidden width four times the residual width. We compare residual widths 4, 8, 16, and 64 with RoPE or learned absolute positions. Both encodings and all widths use the same stream of batches of 128 length-32 sequences.

Attention projection weights start with standard deviation 0.001. The other weight matrices and embeddings start with standard deviation 0.1. Adam warms up over 250 updates to a learning rate of 0.001 and follows a cosine schedule down to 0.00001 at 100,000 updates. Training uses eager PyTorch on Apple Metal.

The [live table](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=) reports next-token KL to the Bayes-optimal forecast and the shared, position-specific, and held-out-length belief probes. Both probe fits use float64 activations and 8,192 trajectories per weighting with probe seed 54321. Test KL uses the common held-out sample of 4,096 sequences. Each run directory contains the final checkpoint and full probe JSON.

## Results

Test KL is in nats per token. Belief R² is for the shared ridge probe fitted and scored on process-sampled trajectories.

| Residual width | RoPE KL | Learned-position KL | RoPE belief R² | Learned-position belief R² |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.00359 | 0.0125 | 0.553 | 0.460 |
| 8 | 0.000902 | 0.00282 | 0.782 | 0.635 |
| 16 | 0.000442 | 0.00119 | 0.915 | 0.731 |
| 64 | 0.000367 | 0.000692 | 0.955 | 0.898 |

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
    run=$run_root/$model/eps0.05/s0
    python train.py --layers 4 --d-model "$width" "$position_flag" \
      --eps 0.05 --seed 0 --steps 100000 --batch 128 --warmup 250 \
      --attention-init-std 0.001 --eager --out "$run"
    python probe.py "$run" --seed 54321
  done
done
```
