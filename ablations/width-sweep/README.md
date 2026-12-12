# Residual-width sweep

We train four-layer softmax transformers on MRRXOR at ε = 0.05. Each block has LayerNorm, one width-8 attention head, and a ReLU MLP with hidden width four times the residual width. We compare residual widths 4, 8, 16, and 64 with RoPE or learned absolute positions. Each seed determines the initialization and the stream of training batches. Within a seed, both encodings and all widths use the same batches of 128 length-32 sequences.

Attention projection weights start with standard deviation 0.001. The other weight matrices and embeddings start with standard deviation 0.1. Adam warms up over 250 updates to a learning rate of 0.001 and follows a cosine schedule down to 0.00001 at 100,000 updates. Training uses eager PyTorch on Apple Metal.

The [200,000-update runs](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=&step=200000) continue from the corresponding 100,000-update checkpoints, retaining the Adam moments, step count and training data stream. The learning rate rises linearly from 0.00001 to 0.0003 over 250 updates and decays by a second cosine schedule to 0.000003 at update 200,000. The second endpoint is stored under [200k/](200k/).

The [live table](https://belief-state.pages.dev/?view=means&batch=128&width=&positions=) reports next-token KL from the Bayes-optimal forecast to the model forecast and the shared, position-specific, and held-out-length belief probes. Both probe fits use float64 activations and 8,192 trajectories per weighting with probe seed 54321. Test KL uses the common held-out sample of 4,096 sequences. Each model directory contains the final checkpoint and full probe JSON for each seed.

## Results

The table gives the mean ± sample standard deviation at 100,000 updates for seeds 0 through 3. Test KL is in nats per token. Belief R² is for the shared ridge probe fitted and scored on process-sampled trajectories using all layers. The [probe comparison](https://belief-state.pages.dev/?batch=128&width=&positions=&target=&source=) reports belief, shuffled-belief and next-token scores for all layers and for the final residual before and after LayerNorm. The 200,000-update sweep is in progress. For paired comparisons, select the same seed at [both endpoints](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=&seed=0).

| Residual width | RoPE KL | Learned-position KL | RoPE belief R² | Learned-position belief R² |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.00432 ± 0.00071 | 0.0209 ± 0.0070 | 0.556 ± 0.063 | 0.384 ± 0.074 |
| 8 | 0.00119 ± 0.00025 | 0.00271 ± 0.00011 | 0.734 ± 0.054 | 0.630 ± 0.012 |
| 16 | 0.000549 ± 0.000079 | 0.00122 ± 0.000098 | 0.865 ± 0.033 | 0.717 ± 0.019 |
| 64 | 0.000352 ± 0.00010 | 0.000503 ± 0.00025 | 0.949 ± 0.017 | 0.904 ± 0.039 |

At 100,000 updates and widths 4, 8, and 16, RoPE had lower KL and higher belief R² in all four seeds. At width 64, the ordering reversed in seed 2, where learned positions gave KL 0.000133 and belief R² 0.960, compared with 0.000238 and 0.958 for RoPE. [Individual runs](https://belief-state.pages.dev/?view=runs&batch=128&width=&positions=&step=100000)

## Reproduce

Use a fresh output directory from the repository root. The numbered 100,000-update checkpoint contains the optimizer and generator state needed for continuation. The published checkpoints contain only the model and training summary.

```sh
run_root=outputs/width-sweep
for seed in 0 1 2 3 4; do
  for width in 16 64 8 4; do
    for positions in rope learned; do
      model=L4_d${width}
      position_flag=--no-rope
      if [ "$positions" = rope ]; then
        model=${model}_rope
        position_flag=--rope
      fi
      run=$run_root/$model/eps0.05/s$seed
      continued=$run_root/200k/$model/eps0.05/s$seed
      set -- --layers 4 --d-model "$width" "$position_flag" --eps 0.05 --seed "$seed" \
        --batch 128 --warmup 250 --attention-init-std 0.001 --eager --save-training-state
      python train.py "$@" --steps 100000 --lr 0.001 --out "$run"
      python train.py "$@" --steps 200000 --lr 0.0003 --out "$continued" \
        --continue-from "$run/step_100000.pt"
      python probe.py "$run" "$continued" --seed 54321
    done
  done
done
```
