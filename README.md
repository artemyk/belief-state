# MRRXOR prediction with weak affine belief decodability

How much of a transformer’s Bayesian belief state must be accessible to a single affine probe for it to predict well? We trained a transformer on Mixing Random-Random-XOR (MRRXOR), then continued training with a penalty on affine belief decodability. A shared probe across prefix lengths fell from **0.976 to 0.398** in held-out $R^2$. The current bit and output logit alone explained **0.381**, and a partial probe explained only **2.8%** of the remaining belief variance. Prediction KL recovered to **0.00107 nats per token above Bayes** over the penalized run. The prediction-only checkpoint achieved **0.000069 nats per token**. These results establish that good prediction is possible with weak shared affine access to the full belief. The attainable trade-off at exact Bayes prediction remains open.

![Test KL above Bayes and held-out affine belief R-squared from the first optimizer update to 1.3 million](nobelief/figures/learning_curves.png)

**Figure 1.** One training history, from the first update to the final checkpoint. We switch on the penalty after one million prediction-only updates. The common update count is logarithmic before the switch and linear afterward. The first update was replayed from the saved initialization, reproducing the update-10 weights and test KL exactly. [PDF](nobelief/figures/learning_curves.pdf) · [Data](nobelief/data/learning_curves.csv)

## Training and evaluation

MRRXOR is a five-state hidden Markov process. It emits two fair bits followed by their XOR. Before each emission, with probability 0.05 it jumps to one of the other four hidden states, chosen uniformly. The belief state is the posterior over the five hidden states after a prefix. We compute this posterior and the Bayes-optimal next-token probabilities by filtering from the stationary distribution.

The model has four pre-LayerNorm blocks, a residual width of 64, one width-8 attention head per block, and width-256 ReLU MLPs. The queries and keys use rotary positional embeddings. We train on batches of 512 stationary length-32 sequences. Prediction-only training uses 1,000 updates of warmup to a learning rate of $10^{-3}$, cosine decay to $10^{-5}$ through 100k updates, and another 900k updates at $10^{-5}$ with fresh Adam state and a fresh data stream at 100k.

Starting from the 1M checkpoint, we keep the architecture, Adam state, data stream, and learning rate fixed at the switch and minimize

$$
\mathcal L = \mathcal L_{\mathrm{CE}} + 0.1 R^2_{\mathrm{batch}}.
$$

At each update, we draw eight prefix lengths from 1–31. A single affine ridge probe is fitted on that batch using the 320 concatenated normalized features entering the four blocks and the unembedding. We standardize each feature within the batch, use ridge strength $10^{-4}$, and differentiate the unregularized score of the fitted probe through the ridge solution. The probe solve and its gradient use CPU float64.

The **held-out affine probe** is refitted independently of the training penalty. It fits one map shared across lengths 1–31 on 80% of 8,192 process-sampled trajectories and scores it on the other 20%, pooling squared errors over lengths and belief coordinates. The ridge coefficient is selected by leave-one-length-out validation on the fitting trajectories. **Test KL** is the mean KL divergence from the exact Bayes next-token distribution to the model’s distribution on a separate set of 4,096 stationary trajectories. [Original prediction-only setup](BASELINE.md)

| Updates with penalty | Test KL above Bayes, nats/token | Held-out affine belief score | Partial affine score beyond bit and logit |
|---:|---:|---:|---:|
| 0 | 0.0000689 | 0.976 | 0.962 |
| 10,000 | 0.00508 | 0.568 | 0.314 |
| 100,000 | 0.00176 | 0.466 | 0.140 |
| 200,000 | 0.00139 | 0.410 | 0.048 |
| 300,000 | 0.00107 | 0.398 | 0.028 |

## Bounds on held-out affine belief decodability

For belief vectors $b_i$ on the scoring set, with mean $\bar b$, the reported score of a readout $\widehat b_i$ is

$$
R^2 = 1-\frac{\sum_i \lVert b_i-\widehat b_i\rVert^2}{\sum_i \lVert b_i-\bar b\rVert^2}.
$$

Let $h_t$ denote the 320 probed features, $x_t$ the current bit, and $\ell_t$ the model’s next-token log-odds. The first normalized residual is one of two distinct token embeddings at the probed positions, so an affine map recovers $x_t$. The final normalized residual feeds the affine unembedding, so subtracting the two output logits recovers $\ell_t$ by an affine map. Any readout of the form $a+c x_t+d\ell_t$ is therefore also an affine readout of $h_t$. If $R^2_\star$ denotes the best affine score on the same set of histories, inclusion of the two readout classes gives

$$
R^2_\star(x_t,\ell_t) \le R^2_\star(h_t) \le 1 .
$$

An affine fit on the current bit and **model** logit gives **0.381** on held-out data at 300k. This is a conservative lower bound on the best score available from the full features on that scoring set. Using the **Bayes** logit gives **0.3845**, the corresponding reference for exact Bayes prediction. These bounds concern the best affine readout. A particular regularized probe can score lower.

We also estimate a tighter **upper bound on this fixed test set** by solving least squares directly on its features and labels. The resulting orthogonal projection minimizes its squared error among affine predictors. A QR reduction followed by SVD gives an oracle score of approximately **0.412** at 300k, stable to about 0.001 across the smallest tested singular-value cutoffs. The oracle uses the test labels, so it serves as a ceiling on this set. A least-squares readout fitted only on the training trajectories scores **0.409** on the test set. Thus the validation-selected ridge score of 0.398 leaves limited room for a stronger shared affine fit. [Numerical bounds and rank checks](nobelief/data/affine_ceiling.json)

The bit–logit product leaves the Bayes control at 0.3845. Adding the magnitude of the logit gives 0.576, and fitting a separate affine map for each last-two-bit pattern gives 0.608. These calculations grant the probe extra functions of the history. They supply a lower bound for the full affine probe only if those functions are themselves affine in the tested features. [Interaction checks](nobelief/data/logit_interactions_24k.json)

![Whole-belief and partial affine probe scores for the 0.1 penalty continuation](nobelief/figures/probe_controls.png)

**Figure 2.** Both predictors in the left panel use the whole belief variance as the denominator. The right panel measures the variance left by a fit on the current bit and model logit. We regress these controls out of both the features and belief targets using training trajectories, then fit a fresh affine probe of the residuals. Its partial score is one minus the ratio of the combined prediction’s test squared error to that of the controls alone. The dotted line marks the prediction-only checkpoint. [PDF](nobelief/figures/probe_controls.pdf)

## What remains decodable

The decrease depends on the readout class. In a refit on the same process-sampled trajectories, giving the penalized model a separate affine readout for each prefix length raises the pooled score from **0.408 to 0.636**. The prediction-only model gains 0.003 from the same change. At length 16, on a separate split of distinct histories, the affine probe of the normalized features falls from **0.984 to 0.676**, while a two-hidden-layer nonlinear probe still attains **0.976**, down from **0.996**. The joint affine probe of the normalized features and the final *raw* residual attains **0.881** at length 16. Thus the results concern shared affine accessibility from the specified features. The belief remains highly recoverable at a fixed length with a nonlinear readout. [Length-conditioned results](nobelief/data/endpoint_length_conditioning.json) · [Length-16 audit](nobelief/data/endpoint_belief_audit.json)

## Checkpoints and reproduction

[Prediction-only checkpoint at 1M](nobelief/checkpoints/prediction_only_1m.pt) · [Final 0.1 checkpoint](nobelief/checkpoints/penalty_0p1_300k.pt) · [Provenance and hashes](nobelief/data/provenance.json)

Both files contain weights, Adam state, and random-number generator states. The prediction-only checkpoint is prepared with update zero for the penalized phase. The code counts updates from this checkpoint.

```bash
python -m pip install -r nobelief/requirements.txt
python nobelief/plot.py
python nobelief/evaluate.py nobelief/checkpoints/penalty_0p1_300k.pt
python nobelief/evaluate_length16.py nobelief/checkpoints/penalty_0p1_300k.pt
python nobelief/train.py \
  --source nobelief/checkpoints/prediction_only_1m.pt \
  --out outputs/mrrxor-nobelief --steps 300000 --probe-every 500
```

The original continuation used PyTorch 2.14.1 on Apple MPS. To continue from the final checkpoint, use it as `--source` with a new output directory and a total `--steps` greater than 300000. [Training code](nobelief/train.py) · [Probe evaluation](nobelief/evaluate.py) · [Fresh prediction check](nobelief/data/fresh_kl_300k.json)
