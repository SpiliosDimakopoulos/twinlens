# How far can you trust an attribution graph?
### Measuring, explaining, predicting and fixing the counterfactual fidelity of transcoder replacement models in GPT-2 small, Qwen3-0.6B and Gemma-2-2B

*Technical report, TwinLens project, October 2026; version 1.4, December 2026. Code, data and figures: https://github.com/SpiliosDimakopoulos/twinlens*

> **Correction, 24 November 2026.**
> - **What was wrong.** Versions up to 1.2 compared the graph with "attribution patching", but
>   the script that computed it detached every layer's MLP output. That cut every path through
>   later MLPs, so it was not attribution patching (DECISIONS.md D10, deviation;
>   `tests/test_atp.py`).
> - **What changes.** With the correct gradient, attribution patching predicts the edits far
>   better than any graph level in all three configurations (two models): ρ 0.95 on GPT-2 (not
>   0.38), 0.96 on Gemma-2-2B with Gemma Scope transcoders (not 0.31), and 0.94 on Gemma-2-2B
>   with the CLT (not 0.39). The
>   claim that Fix B beats or ties attribution patching is withdrawn.
> - **What was recomputed.** §4.8–4.10 and §4.12 are recomputed with the corrected gradient.
> - **Title.** The previous title, "Attribution graphs fail because of the derivatives they
>   drop, not because they are linear", is withdrawn as well (§4.8).

---

## Abstract

Attribution graphs explain a language model's computation through an interpretable
*replacement model*: MLPs are swapped for sparse transcoders, while attention patterns and
LayerNorm scales are frozen at the clean run. Their edges are read as causal claims: "turn this
feature off and the output moves by this much". We test those claims directly. On GPT-2 small
with per-layer transcoders, we make 8,064 feature interventions (ablate or amplify ×2) across 56
prompts in 8 task families. We predict each intervention's effect with a ladder of twins, each
unfreezing one more component of the real model, and then measure it on the real model.

Six findings:

1. **The linear twin that attribution graphs describe is a weak counterfactual predictor.** Its
   rank correlation with the real effect is ρ = 0.20 [0.14, 0.25]. On edits that measurably move
   the output, it is within tolerance only 54% [47, 60] of the time, which is worse than
   predicting "no change" (75%). It is worst on attention-mediated tasks: ρ ≈ 0.01 on IOI and
   0.07 on induction.
2. **The error comes from two frozen components.** Frozen LayerNorm accounts for 88% of the
   replacement twin's clipped mean error (70–96% depending on the clip) and almost all
   catastrophic misses, which are concentrated in the first three layers. Frozen attention
   accounts for most of the remaining *ranking* error.
3. **The fix keeps the graph linear.** Freezing a scale or a pattern drops its first-order
   derivative. Restoring both terms (the LayerNorm-scale Jacobian and the softmax-pattern
   Jacobian) still gives an exactly linear twin, so effects stay additive over sources. That
   linear twin matches the fully nonlinear replacement model on every metric:
   - ρ 0.20 → **0.53** [0.49, 0.56] (nonlinear twin: 0.52);
   - sign agreement 67% → **86%**;
   - catastrophic misses 2.2% → **0.05%** (4 of 8,064 edits);
   - IOI ρ 0.01 → **0.59**.

   The fix replicates on a second, architecturally different model, Qwen3-0.6B (§4.7): the
   paired improvement in ρ is +0.12 [0.05, 0.20] and catastrophic misses fall from 3.0% to
   0.8%. The gain is smaller than on GPT-2, on 16 prompts. After a Holm correction over the
   28 paired tests of §4.12, the gains in ρ, within tolerance and catastrophic misses survive;
   the gain in sign agreement does not. It replicates again on Gemma-2-2B with
   Gemma Scope transcoders (§4.9): 17,472 edits on all 26 layers, ρ 0.21 → 0.36, paired
   Δρ +0.15 [0.12, 0.18].
4. **Failures of today's graph can be anticipated without running the real model.** A logistic
   "trust model" over nine signals computed from the clean run alone predicts whether the
   graph prediction will hold: AUROC 0.93 on held-out prompts and on held-out *task families*
   over all edits, and 0.84 on the edits with a noticeable effect, where the task is not
   trivial (95% interval 0.80–0.87). Simpler signals do about as well or better: the size of
   the graph's own prediction (0.87 on noticeable edits), or its disagreement with the fixed
   graph (0.95). Among the top attribution edges with a noticeable effect, the graph is right 54% of the time overall, 71%
   on the edges the trust model clears, and 22% on those it flags.

5. **A gradient through the real model predicts these edits far better than any graph.**
   Attribution patching is one backward pass through the model itself. On the same edits it
   reaches:
   - ρ = 0.95 on GPT-2, against 0.20 for today's graph and 0.53 for Fix B;
   - 0.96 on Gemma-2-2B with per-layer transcoders, against 0.21 and 0.36;
   - 0.94 with the cross-layer transcoder that circuit-tracer uses, against 0.27 and 0.40
     (§4.8).

   Sign agreement is 96–99%, and it names 82–85% of each prompt's ten most important edited
   features, against 40–57% for the graph (§4.12). With LayerNorm scales and attention
   patterns detached, the same gradient falls to 0.52–0.53 on every model. So the graph's
   error has two sources: frozen derivatives, and the replacement of MLPs by transcoders. The
   replacement costs at least as much as the frozen derivatives. Fix B removes only the
   frozen derivatives.
6. **Unfreezing does not give better circuits.** In a pre-registered test through
   circuit-tracer itself, on Gemma-2-2B with the CLT and 60 held-out prompts, circuits ranked
   by influence in the unfrozen graph keep slightly *less* of the model's behaviour than
   those from today's graph. The keep-area difference is −0.033 [−0.053, −0.012], and −0.049
   [−0.086, −0.015] with Gemma Scope transcoders (§4.13).

Effects in this study are small: only 9.0% of edits move the output by more than 0.05 nats and
96 edits by more than 0.2 nats. The rank and sign results are the robust ones; the
within-tolerance and mean-error numbers should be read against the "no change" baseline (§3).

The repository includes a dashboard and a command-line audit (`twinlens audit`) that show, for
any feature, the effect predicted at each twin level, the real effect, and the trust score.

---

## 1. Motivation

Mechanistic interpretability increasingly explains model behaviour through replacement models:
sparse autoencoders, transcoders and cross-layer transcoders, assembled into attribution graphs
(Dunefsky et al., 2024; Ameisen et al., 2025; Lindsey et al., 2025). Such a graph is a *digital
twin* of the model's computation on one prompt. Like an industrial digital twin, it is useful
only if its simulations agree with the real system under intervention. Ameisen et al. validate
graphs with perturbation experiments, note that the replacement model's agreement with the
real model degrades with depth after an intervention, and suspect the frozen normalisation
denominators as a cause of magnitude errors; they also state that frozen attention patterns
leave QK circuits out of the graph. For gradient attribution on the real model, Kramár et al.
(2024) show that a saturated attention softmax makes first-order estimates fail. We measure, edit by edit, four things these works leave open for transcoder graphs: when the
graph's predictions fail, how much of the failure each frozen component causes, whether adding
back the missing first-order terms removes it, and whether a failure can be spotted without
running the real model. We are not aware of earlier work that measures them together. The
last question matters in practice. A user reading a graph cannot re-run every edge as an experiment.

## 2. Setup

**Model.** GPT-2 small (124M parameters, 12 layers, 12 heads, d_model = 768). It runs on our own
~250-line PyTorch implementation (`twinlens/core/gpt2.py`), which exposes TransformerLens-style
hook points and reads weights through memory-mapped safetensors. The whole system (model, 12
transcoders, activation caches) fits in 0.82 GB of private memory on a laptop CPU. Logits match
Hugging Face `GPT2LMHeadModel` to 7×10⁻⁵ (max abs).

**Twin features.** We use the per-layer MLP transcoders for GPT-2 small of Dunefsky, Chlenski &
Nanda (2024): 24,576 ReLU features per layer. Each reads `LayerNormPre(resid_mid)` and predicts
`mlp_out`. We verified this convention empirically: at layer 8 it gives L0 ≈ 66 and FVU 0.41,
while the alternatives give FVU > 1. On an 87-token paragraph, splicing a transcoder in place of
its MLP recovers 63–94% of the loss gap to mean-ablating that MLP (layers 2, 5, 8, 11).

**Validating the instrument.** Before making any new measurement, the implementation is checked
against published circuit results. Each check is pinned as a test
(`tests/test_reproduction.py`):

- **Induction heads** (score as defined by Olsson et al., 2022, who do not study GPT-2 small).
  On repeated random tokens, the five highest induction scores are heads 5.1, 5.5, 6.9, 7.2
  and 7.10. These are the heads commonly reported as induction heads in GPT-2 small; we treat
  this as a consistency check, not as a reproduction of a published table.
- **Indirect object identification** (Wang et al., 2022):
  - The top-3 heads by direct logit attribution to IO − S are the name movers 9.9, 9.6 and 10.0.
  - The two most negative heads are the negative name movers 10.7 and 11.10.
  - Activation patching of heads ranks 9.9 first.
  - Mean-ablating the name movers lowers the logit difference from 2.85 to 2.0, while three
    random heads leave it unchanged. The drop is only partial, consistent with the backup name
    movers the paper reports.
- **Causal tracing** (Meng et al., 2022, whose main model is GPT-2 XL; we check only the
  qualitative pattern on GPT-2 small):
  - Restoring the residual stream reproduces the early site (last subject token) and the late
    site (final token).
  - Attention effects concentrate at the final token in layers 8–10.
  - In GPT-2 small the MLP effect at the last subject token peaks in layers 0–1. This is earlier
    than the mid-layer site reported for GPT-2 XL.
- **Completeness.** Per-component direct logit attributions sum to the logit difference
  (within 10⁻³).

## 3. The twin ladder

Fix a prompt and its clean run. A *feature edit* sets transcoder feature *f* at layer *l* and
position *p* from its clean activation *a* to *a′*: 0 to ablate, 2a to amplify. We compare the
change it causes in the log-probability of the clean top-1 token, Δlog p, under five twin levels, two fixes and the real model:

| level | downstream features | LayerNorm scales | attention patterns |
|---|---|---|---|
| 1 Direct edges | held at clean values | frozen | frozen |
| 2 Linear (graph) | ReLU gates frozen (linear) | frozen | frozen |
| 3 Replacement | recomputed (ReLU) | frozen | frozen |
| 4 + live LayerNorm | recomputed | live | frozen |
| 5 + live attention | recomputed | live | live |
| Fix A: graph + LN Jacobian | ReLU gates frozen (linear) | frozen + first-order term | frozen |
| Fix B: graph + LN & attention Jacobians | ReLU gates frozen (linear) | frozen + first-order term | frozen + first-order term |
| Real GPT-2 | real MLPs | live | live |

In every twin level, each MLP is replaced by its transcoder plus that layer's clean-run error
term (`mlp_out − transcoder(mlp_in)`), held fixed. So at zero perturbation every level
reproduces the clean logits exactly; this is tested for every level. In the real model, an edit
moves the feature's decoder direction, `mlp_out[p] += (a′ − a)·W_dec[f]`, and everything
downstream is recomputed.

Level 2 is the attribution graph itself, run as a model: a change at any feature spreads
through the graph's edges and nothing else, so its output is a linear (affine) function of the
edit, which is tested. In the rest of the report "the graph twin", "today's graph" and
"level 2" all mean this level. Level 1 keeps only the edited feature's direct path. Its prediction equals the gradient × activation attribution, and our
tests check this equality to 1%. Because levels 3–5 each unfreeze one component, the gaps
between consecutive levels attribute the twin's error to its sources.

**Edits.** For each prompt and each layer we take two groups of features:
- the 3 active features with the largest |direct effect| on the predicted token ("top": the
  edges a user would inspect first);
- 3 uniformly random active features ("random").

Each feature is both ablated and amplified. BOS is excluded. The 56 prompts span 8 families:
factual recall, IOI, induction/copying, syntax, code, sequences (named `arithmetic` in the
data), narrative and sentiment
(`experiments/prompts.json`). That gives 8,064 edits, each predicted by five twin levels and two fixes and measured on the real model.

**Metrics.**
- Spearman ρ between predicted and real Δlog p.
- Median cosine between the predicted and real change in centred logits.
- Sign agreement, on edits where |real Δlog p| > 0.05.
- Catastrophic misses: |error| > 1 nat.
- *Within tolerance*: |predicted − real| ≤ 0.1 + 0.25·|real|, i.e. off by at most 0.1 nats
  plus a quarter of the real effect.
- *Clipped mean error*: mean |predicted − real|, with each error capped at 5 nats so that a
  few runaway predictions cannot dominate the average.

Intervals are 95% cluster bootstraps over prompts (1,000 resamples; 300 in the robustness
checks, and 500 for the per-level intervals of the Qwen3 and attribution-patching blocks,
whose paired differences use 1,000). The tables in §4.1 and
§4.5 come from separate bootstrap runs, so the intervals of a shared row can differ in the
second decimal.

**Most edits barely matter.** The median |real Δlog p| is 0.0024, and only 9.0% of edits (729)
move it by more than 0.05. Aggregate tolerance rates are therefore inflated by easy cases. We
also report every headline number on this subset of edits with a noticeable effect, called
"big edits" below. Almost all
of it (718 of 729) comes from the top-attribution group. Even this subset is mostly small
effects: its mean |real Δlog p| is 0.13, 96 edits exceed 0.2 nats and 21 exceed 0.5.

**The "no change" baseline.** Because effects are small, a predictor that always answers
"nothing happens" is a strong reference for the threshold and error metrics. It is within
tolerance on 97.7% of all edits and 74.8% of big edits, with a clipped mean error of 0.018.
It carries no rank or sign information, so ρ and sign agreement are the metrics that
discriminate between twins; the within-tolerance and mean-error columns should be read
against this baseline.

## 4. Results

### 4.1 The ladder

![Twin ladder](../experiments/figures/F1_ladder.png)

| level | ρ (all) | ρ (big) | median cos | sign agree (big) | within tol (big) | catastrophic |
|---|---|---|---|---|---|---|
| 1 Direct edges | 0.19 [0.14, 0.24] | 0.27 [0.12, 0.39] | 0.38 [0.37, 0.40] | 64.6% [58.1, 70.2] | 73.1% [67.5, 78.3] | 0.3% [0.1, 0.4] |
| 2 Linear (graph) | 0.20 [0.15, 0.25] | 0.24 [0.09, 0.37] | 0.27 [0.25, 0.30] | 66.5% [60.5, 71.9] | 54.2% [47.4, 60.5] | 2.2% [1.8, 2.7] |
| 3 Replacement | 0.22 [0.16, 0.26] | 0.28 [0.16, 0.41] | 0.27 [0.25, 0.30] | 68.7% [63.6, 73.3] | 55.1% [49.1, 60.9] | 4.3% [3.7, 4.9] |
| 4 + live LayerNorm | 0.31 [0.25, 0.37] | 0.41 [0.26, 0.53] | 0.50 [0.49, 0.52] | 73.1% [66.8, 78.3] | 73.7% [67.8, 78.7] | 0.2% [0.1, 0.3] |
| 5 + live attention | 0.52 [0.49, 0.56] | 0.64 [0.56, 0.71] | 0.62 [0.61, 0.64] | 84.4% [81.2, 87.1] | 79.3% [75.7, 82.5] | 0.2% [0.1, 0.3] |

**The graph twin is a weak counterfactual predictor, and it fails in the cases that matter
most.** For the 50% of edits taken from the top attribution edges, catastrophic misses rise to
4.2% at level 2, against 0.3% for random features. The edges a user is most likely to act on
are the ones most likely to be badly wrong. On big edits the graph twin's within-tolerance
rate (54%) is below the "no change" baseline (75%). Its clipped mean error is six times that
baseline's over all edits (0.113 against 0.018) and five times on the big edits (0.652
against 0.134).

**Catastrophic misses are an early-layer phenomenon.** Of the 181 catastrophic misses at
level 2, 137 are edits in layer 0 (20% of all layer-0 edits) and 174 are in layers 0–2; 127
are ablations and 54 amplifications. Excluding layer 0 entirely, the graph twin still has
ρ = 0.23 and 72% sign agreement on big edits, so the weak ranking is not a layer-0 artefact,
but its catastrophic rate falls to 0.6%.

**Reading a single edge beats propagating through the frozen linear twin.** The direct-edge
prediction has higher median cosine (0.38 vs 0.27), a higher within-tolerance rate on big
edits (73% vs 54%), and almost no catastrophic misses (0.3% vs 2.2%). With LayerNorm frozen, a change that travels through later layers is never scaled back down,
so it grows instead. Adding the indirect paths therefore makes the prediction worse.

### 4.2 Where the error comes from

![Error sources](../experiments/figures/F3_error_sources.png)

Measured by clipped mean error (errors capped at 5 nats), frozen LayerNorm accounts for **88%**
of the replacement twin's error. Frozen attention accounts for 1.5%, and the transcoders (their
reconstruction error, held fixed) for the remaining 11%. Two caveats. The shares depend on the
clip, because the frozen-scale errors are heavy-tailed: the LayerNorm share is 70% with a
1-nat clip, 79% at 2 nats and 96% at 20 nats. And the decomposition follows one unfreezing
order (LayerNorm, then attention); we did not run the reverse order, so the split between the
two is not unique.

Single cases show the mechanism. An edited layer-0 feature whose decoder
contribution is 50–90% of the residual-stream norm pushes the frozen-scale twin far outside the
transcoders' training distribution. Downstream features then grow layer after layer, and in
extreme cases the predicted change in log-probability exceeds 10⁷ nats. The real model, with
live LayerNorm, renormalises the perturbation away.

Frozen attention adds little to the *mean* error but a lot to the *ranking* error: its errors
are many and moderate rather than few and huge. Making attention live lifts ρ from 0.31 to
0.52 and sign agreement from 73% to 84%. The per-family breakdown agrees. At level 2, ρ is 0.01 on IOI
and 0.07 on induction (both attention-mediated circuits) but 0.36 on factual recall. At level 5
all families sit between 0.43 and 0.58.

### 4.3 Fidelity decays with depth

![Decay](../experiments/figures/F2_decay.png)

The median cosine between predicted and real Δlogits falls with the number of layers between
the edit and the output, at every level. The decline matches the per-layer compounding Ameisen
et al. describe. For the graph twin it goes from 0.71 (0–2 layers) to 0.05 (9–11 layers). For
the live-attention twin it goes from 0.89 to 0.32.

### 4.4 Predicting when the twin is wrong

![Trust](../experiments/figures/F4_trust.png)

The trust model predicts *within tolerance* for the graph twin from nine signals of the clean
run, with no access to the real model's response. Under 5-fold cross-validation grouped by
prompt:

- **AUROC 0.93** over all edits (base rate 90%). Most of this is the easy distinction between
  negligible edits, which are within tolerance almost by definition, and the rest.
- AUROC 0.84 on big edits, where the base rate is only 54%; this is the more informative number.
  A cluster bootstrap over prompts (CV scores held fixed) gives 0.80–0.87 for big edits and
  0.92–0.94 over all edits.
- **Simpler baselines.** The absolute size of the graph's own prediction, which is also
  available before the real model runs, reaches AUROC 0.99 over all edits and 0.87 on big
  edits with no fitting: about the same as the trust model, within its interval. The
  disagreement between today's graph and Fix B (§4.5) reaches 0.99 and 0.95, clearly better.
  The nine-signal model is therefore not needed to flag failures; a prediction the fixed
  graph contradicts is the better warning.
- The best single signal, relative edit size (‖Δa·W_dec‖ / ‖resid‖), reaches 0.90. Activation
  reaches 0.85, layers to output 0.78, and |direct effect| 0.78.
- **Trusted vs flagged.** Ranking edits by predicted trust, the top half is within tolerance
  99.8% of the time and the bottom half 80.6%.
- **Calibration.** Calibration is reasonable at the top, where most edits sit: predicted 0.95 vs
  observed 0.96. It is slightly over-confident between 0.3 and 0.7.

The standardised coefficients are interpretable. Trust falls with edit size (−0.53),
activation (−0.66), the number of layers to the output (−0.53), the number of active downstream
features (−0.33), and attention from the output position to the edited token (−0.30). It rises
with model confidence (+0.56).

### 4.5 The fix: keep the derivatives, keep the linearity

![The fix](../experiments/figures/F5_fix.png)

**LayerNorm.** LayerNorm divides the centred residual stream u by its scale σ(u). Today's
graph keeps σ at its clean value σ₀, so a change du passes through as da = du/σ₀. But σ itself
changes when u changes. Taking that into account to first order gives

    dn = da − n₀ (n₀ · da) / d,

where n₀ is the clean normalised output and d = 768 is the width of the residual stream. The
second term removes the part of the change that only rescales the vector, which LayerNorm
would undo. Today's graph keeps only `da`.

**Attention.** Today's graph keeps each attention pattern p at its clean value p₀. But a change
in the queries and keys (dq, dk) changes the scores by ds = (dq · k₀ + q₀ · dk) / √d_head, and
the softmax turns that into

    dp = p₀ ⊙ (ds − Σₖ p₀ ds).

The head output z = p·v then becomes z = p₀v₀ + p₀·dv + dp·v₀. We drop the product of the two
changes (dp·dv), which is second-order.

Adding both terms keeps the model linear: Fix B is affine in the perturbation (tested), and it
is the exact first-order expansion of the twin with frozen ReLU gates but live LayerNorm and
attention. On a 1% edit it agrees with that twin to within 5%, while the frozen versions do not
(`tests/test_twin.py`). In practice it is the attribution graph obtained by not detaching the
LayerNorm scales and attention scores during backpropagation.

| twin | ρ (all) | ρ (big) | median cos | sign agree (big) | within tol (big) | catastrophic | mean err |
|---|---|---|---|---|---|---|---|
| Graph today (frozen LN + attention) | 0.20 [0.14, 0.25] | 0.24 [0.07, 0.36] | 0.27 [0.25, 0.30] | 66.5% [59.6, 71.7] | 54.2% [47.1, 60.1] | 2.2% [1.7, 2.8] | 0.113 |
| Fix A: + LN Jacobian | 0.31 [0.25, 0.36] | 0.41 [0.28, 0.53] | 0.50 [0.49, 0.52] | 73.0% [67.4, 78.2] | 74.6% [69.0, 80.1] | 0.2% [0.1, 0.4] | 0.024 |
| **Fix B: + LN & attention Jacobians** | **0.53 [0.49, 0.56]** | **0.66 [0.59, 0.72]** | **0.62 [0.61, 0.64]** | **85.7% [82.1, 88.8]** | **80.1% [75.6, 84.6]** | **0.0% [0.0, 0.1]** | **0.019** |
| Nonlinear twin (live LN + attention) | 0.52 [0.49, 0.56] | 0.64 [0.56, 0.71] | 0.62 [0.61, 0.64] | 84.4% [81.6, 87.1] | 79.3% [75.5, 82.8] | 0.2% [0.1, 0.3] | 0.022 |

- Fix A matches level 4 (live LayerNorm) within the intervals on every metric while staying
  linear. It cuts mean error by 79%, and catastrophic misses among the top
  edges from 4.2% to 0.47%.
- Fix B matches the nonlinear twin within the intervals on every metric. Top-edge catastrophic misses
  fall to 0.10%. Since Fix B is linear and the nonlinear twin is not, the remaining gap to the
  real model is due to the transcoders, not to linearisation.
- Against the "no change" baseline the gain is in rank and sign, not in error size. Fix B
  is within tolerance on 80% of big edits against 75% for "no change", and its clipped mean
  error (0.019) equals that baseline's (0.018). What it adds is the direction and ordering of
  effects: ρ 0.53 and 86% sign agreement, where "no change" has neither.
- **The gain does not depend on layer 0.** Excluding layer-0 edits, ρ goes from 0.23 to 0.56
  and sign agreement on big edits from 72% to 91%.

![Per family](../experiments/figures/F6_families.png)

The gains are largest exactly where today's graphs fail: IOI ρ goes from 0.01 to 0.59 and
induction from 0.07 to 0.48. These are the attention-mediated circuits, where freezing attention
patterns removes the mechanism itself.

### 4.6 Does the trust model transfer, and what does it buy?

- **Transfer.** Leaving out one task family at a time (training on 7, testing on the 8th), the
  trust model's AUROC is 0.93 on average over all edits, ranging from 0.88 (sentiment) to 0.98
  (sequences). On big edits only, the held-out-family AUROC averages 0.84, from 0.72 (IOI) and
  0.77 (induction) to 0.92 (sequences). It is not memorising task types, but it transfers
  worst to the attention-mediated families.
- **Payoff.** Consider the edges a user would actually inspect: the top attribution edges, on
  edits with a noticeable effect (n = 718).
  - Today's graph is within tolerance on 54% of them.
  - Keeping only the edges the trust model clears (66% of them) raises that to 71%.
  - The flagged third is right only 22% of the time.

  The 0.7 cut-off was fixed by hand, not tuned on held-out data; at 0.5 the kept edges are
  right 68% of the time and at 0.9, 91% (keeping 31%). Keeping instead the same share of edges
  with the *smallest* graph prediction gives 77%, so the simple baseline of §4.4 is at least
  as good a filter. Either way, failures can be screened without running an extra
  intervention, but a cleared edge is still wrong about a quarter of the time.

### 4.7 Does the fix generalise? Qwen3-0.6B

We replicated Fix B (graph + LayerNorm and attention Jacobians, level `linear_fulljac`) on a
second, architecturally different model: Qwen3-0.6B, which uses RMSNorm instead of LayerNorm,
grouped-query attention, RoPE, QK-norm and SwiGLU. We used its public `circuit-tracer`
transcoders (163,840 features per layer, `mwhanna/qwen3-0.6b-transcoders-lowl0`). The scope is
smaller than for GPT-2: 2,304 feature edits on 16 prompts (2 per task family), with edits in
layers 10-27 of 28 (the upper two thirds). Qwen3 has no BOS token, and its first token is an
attention sink on which transcoders fire thousands of features; we leave that position to the
error term, so the first word of a prompt is never edited. The levels compared are direct edges, graph today
(linear), Fix A (adding the normalisation Jacobian, here RMSNorm including QK-norm), Fix B, and
the real model. The nonlinear replacement twins were not run on Qwen3, because a full
164k-feature encode per simulation is too slow on CPU.

The Jacobians are verified by tests on Qwen3 as well (`tests/test_qwen.py`, not run in CI
because they need ~7 GB of transcoders): the levels used here reproduce the clean run under a
no-op edit, the linear levels are exactly affine, and Fix B agrees with the
live-norm/live-attention twin to within 5% on a 1% edit.

| Level | ρ [95% CI] | sign agree | within tol (big) | catastrophic | mean err |
|---|---|---|---|---|---|
| Graph today | 0.33 [0.23, 0.43] | 78.5% | 51.5% | 3.0% | 0.138 |
| Fix A | 0.42 [0.33, 0.50] | 85.6% | 58.6% | 1.4% | 0.083 |
| Fix B | 0.45 [0.36, 0.53] | 87.7% | 62.0% | 0.8% | 0.070 |

On induction prompts ρ rises from 0.04 to 0.28.

![Generalisation](../experiments/figures/F7_generalization.png)

Paired improvement of Fix B over graph today (same edits, 95% cluster bootstrap over prompts):

- **GPT-2 small:** Δρ +0.33 [0.27, 0.39]; Δ sign agreement +19 pp [15, 24]; Δ within tolerance
  (big) +26 pp [20, 32]; Δ catastrophic -2.2 pp [-2.7, -1.7].
- **Qwen3-0.6B:** Δρ +0.12 [0.05, 0.20]; Δ sign agreement +9 pp [2, 17]; Δ within tolerance
  (big) +10 pp [3, 18]; Δ catastrophic -2.2 pp [-3.7, -0.8].

All intervals exclude zero, but there are only 16 prompt clusters on Qwen3, and after a Holm
correction over the 28 paired tests of §4.12 the gain in sign agreement (p = 0.01) no longer
counts; ρ, within tolerance and catastrophic misses do. The gain points the same way on every metric, but it is smaller than on
GPT-2. One possible reason is that this transcoder family has a larger reconstruction error,
which no Jacobian can repair; we have not tested this.

Fix B also does less against the "no change" baseline here. On big edits (n = 326) it is
within tolerance 62% of the time, against 59% for "no change". Its clipped mean error is
twice that baseline's over all edits (0.070 against 0.035) and higher on the big edits too
(0.272 against 0.209). On Qwen3 the fix improves the ranking and the sign of
predicted effects, but their size is still often wrong. We also cannot say whether the linear
fix matches the nonlinear twin on Qwen3, because that twin was not run. The gain is also
not uniform across task families: it is largest on induction, syntax, sentiment and IOI, and
roughly flat on code and narrative.

### 4.8 A gradient through the real model, and where the graph's error comes from

Attribution patching estimates an edit's effect with one gradient through the real model:
Δlog p ≈ ∂log p/∂mlp_out[l, p] · (a′ − a) W_dec[f] (Syed et al., 2024; Kramár et al., 2024).
LayerNorm and attention are differentiated, and the MLPs are the real ones. The real edit adds
exactly (a′ − a) W_dec[f] to `mlp_out[l, p]`, so attribution patching is the first-order
expansion of the ground truth itself. We computed it for all 8,064 edits, plus three variants
pre-registered in DECISIONS.md D10-C: the gradient through the LayerNorm scales detached, the
gradient through the attention patterns detached, and both. Code:
`experiments/atp_baseline.py --detach`, `experiments/analyze_atp.py`.

| predictor | ρ [95% CI] | sign agree (big) | within tol (big) | catastrophic |
|---|---|---|---|---|
| Graph today | 0.20 [0.14, 0.25] | 66.5% | 54.2% | 2.2% |
| Fix B | 0.53 [0.49, 0.56] | 85.7% | 80.1% | 0.0% |
| Attribution patching (real GPT-2) | **0.95 [0.94, 0.95]** | **96.4%** | **94.4%** | 0.0% |
| … LayerNorm scales detached | 0.67 [0.63, 0.70] | 86.4% | 83.0% | 0.1% |
| … attention patterns detached | 0.61 [0.54, 0.67] | 84.5% | 84.6% | 0.1% |
| … both detached | 0.53 [0.47, 0.59] | 80.7% | 78.3% | 0.2% |

**Fix B against attribution patching.** Paired on the same edits, Fix B − attribution patching
is:
- Δρ −0.42 [−0.46, −0.38];
- −11 pp [−14, −7] in sign agreement;
- −14 pp [−19, −10] within tolerance.

The same holds on both Gemma-2-2B replacements (ρ with the real effect, 95% intervals over
prompts):

| predictor | GPT-2 (PLT) | Gemma-2-2B (PLT) | Gemma-2-2B (CLT 426K) |
|---|---|---|---|
| Graph today | 0.20 | 0.21 | 0.27 |
| Fix B | 0.53 | 0.36 | 0.40 |
| Attribution patching | **0.95** [0.94, 0.95] | **0.96** [0.95, 0.96] | **0.94** [0.94, 0.95] |
| … LayerNorm scales detached | 0.67 | 0.65 | 0.62 |
| … attention patterns detached | 0.61 | 0.76 | 0.78 |
| … both detached | 0.53 | 0.53 | 0.52 |
| Fix B − attribution patching | −0.42 [−0.46, −0.38] | −0.60 [−0.63, −0.57] | −0.55 [−0.57, −0.52] |
| Fix B − (both detached) | −0.00 [−0.07, 0.07] | −0.17 [−0.22, −0.12] | −0.12 [−0.15, −0.08] |

The edits are small enough that the real model responds almost linearly, so a first-order
predictor through the real model gets nearly everything right.

**Two sources of error.**
1. **Frozen derivatives.** Detaching the LayerNorm scales and attention patterns in the
   real-model gradient takes ρ from 0.95 to 0.52–0.53 on every model.
2. **The replacement.** Keeping those derivatives but propagating through transcoders, with
   frozen gates and error terms, instead of through the real MLPs, takes ρ from 0.95 to 0.53
   on GPT-2 and to 0.36–0.40 on Gemma (Fix B).

With both, ρ is 0.20–0.27, which is today's graph. The replacement costs as much as the frozen
derivatives on GPT-2 and more on Gemma: there Fix B is below the detached gradient by 0.12 to
0.17.

Fix B removes the first source. The second is a property of the transcoders, and no change to
how the graph is differentiated can repair it.

On the CLT, attribution patching also predicts circuit-tracer's frozen-attention intervention
well (ρ 0.78, sign agreement 95%), though it is a first-order expansion of the live model.

Versions up to 1.2 reported ρ 0.38 here, from a truncated gradient (see the correction at the
top).

### 4.9 A third model: Gemma-2-2B

We ported the twin to Gemma-2-2B (`twinlens/core/gemma2.py`, DECISIONS.md D4) with the Gemma
Scope 16k-feature JumpReLU transcoders and circuit-tracer's per-layer L0 choice. Gemma adds
four RMSNorms per block, alternating sliding-window attention, an attention-score softcap
(`50 tanh(s/50)`, whose derivative Fix B includes) and a final logit softcap. Which activations
the transcoders read and write was settled on real weights before the sweep: the
pre-feedforward norm output *without* its weight, and the MLP output after the post-feedforward
norm. That choice has the lowest reconstruction error (mean FVU 0.45 over layers 2, 8, 14 and
20) and L0 close to the published values. Single-layer splice recovery is uneven, though: 1.00
at layer 8, 0.34–0.45 at layers 14 and 20, and −0.50 at layer 2. So the Gemma replacement is
weaker than GPT-2's.

The scope is the full model: 17,472 edits on 56 prompts (the GPT-2 prompt set). In each of the
26 layers, 3 top and 3 random active features are each ablated and amplified (12 edits per layer
per prompt). BOS is never edited. Unlike
on Qwen3, the nonlinear replacement twin was run, and so was attribution patching on the real
model (`experiments/atp_baseline.py --model gemma2`).

| Level | ρ [95% CI] | sign agree | within tol (big) | catastrophic | mean err |
|---|---|---|---|---|---|
| Direct edges | 0.22 [0.19, 0.26] | 75.0% | 83.4% | 0.02% | 0.012 |
| Graph today | 0.21 [0.17, 0.24] | 77.3% | 78.5% | 0.02% | 0.019 |
| Fix A | 0.29 [0.25, 0.32] | 83.2% | 85.2% | 0.01% | 0.012 |
| Fix B | 0.36 [0.33, 0.39] | 87.4% | 89.6% | 0.01% | 0.011 |
| Nonlinear replacement twin | 0.23 [0.20, 0.25] | 82.1% | 79.5% | 0.02% | 0.033 |
| Attribution patching (real Gemma) | 0.96 [0.95, 0.96] | 98.6% | 97.3% | 0.01% | 0.002 |

Paired, Fix B − graph today is Δρ +0.15 [0.12, 0.18], +10 pp [7, 14] in sign agreement and
+11 pp [8, 14] within tolerance on big edits. Attribution patching is far better than both
(Fix B − attribution patching: Δρ −0.60 [−0.63, −0.57]; §4.8). The gain over today's graph holds in every task family: ρ rises on
all eight, most on IOI (0.12 → 0.34), syntax (0.19 → 0.38) and narrative (0.28 → 0.45), least
on code (0.31 → 0.38).

Three caveats. First, catastrophic misses are almost absent on Gemma at every level (at most 4
of 17,472 edits), so that metric does not separate the levels here. Second, on big edits
(n = 809) "no change" is within tolerance 80% of the time, so Fix B beats that baseline on
tolerance (90%). On clipped mean error the two tie over all edits (0.011 each); on the big
edits Fix B is lower (0.060 against 0.117). Third, unlike on GPT-2, the nonlinear
replacement twin is much *worse* than Fix B (ρ 0.23 against 0.36, mean error three times
larger). A plausible reason is the weak splice recovery above: running the transcoders live at
every downstream layer compounds their reconstruction error, while the linear twin only uses
them through gates and Jacobians at the clean point. We have not tested this.

### 4.10 Cross-layer transcoders: the graphs circuit-tracer builds today

Current circuit tracing uses cross-layer transcoders (CLTs): a feature read at layer l writes a
separate vector into the MLP output of every layer l′ ≥ l (Ameisen et al., 2025). We extended
the twin to CLTs with one code path, in which a per-layer transcoder is the special case of a
decoder that writes only to its own layer (`CrossLayerTranscoderSet`, DECISIONS.md D5), and ran
it with the public 426K-feature CLT for Gemma-2-2B (`mntss/clt-gemma-2-2b-426k`: 26 × 16,384
ReLU features, reading the raw `resid_mid` and writing `mlp_out`). The twin's conventions follow
circuit-tracer's graph: the target is the demeaned logit, the final softcap is off and BOS
features are zero. On three prompts (factual, IOI, induction; 2,047 to 8,226 active features), the twin's feature → logit effects equal the edges of circuit-tracer's own graph built with the same CLT (`experiments/clt_parity.py`): Pearson r > 0.9999999 on every prompt, largest absolute difference 9 × 10⁻⁵ on edges up to 3.9. The only features circuit-tracer lists that the twin does not are layer-25 features at earlier positions, whose edge is exactly zero on both sides. So the numbers below are about the graph circuit-tracer builds, not about a reimplementation of it.

The analysis and the decision rule were fixed before the sweep ran (DECISIONS.md D7,
`experiments/analyze_clt.py`). Edits were chosen as for §4.9: 17,466 edits on the 56 prompts
(six fewer than §4.9 because of selection ties in three prompts). The nonlinear replacement
twin was not run, because it needs a full encode of all 426K features per run. In the real
model an edit adds Δa · W_dec[l→l′][f] to every downstream `mlp_out[l′]` and everything else is
recomputed live; circuit-tracer's default intervention, which freezes attention patterns, is
reported as a second ground truth.

| Level (CLT) | ρ [95% CI] | sign agree (big) | within tol (big) | catastrophic | mean err |
|---|---|---|---|---|---|
| Direct edges | 0.27 [0.24, 0.31] | 73.4% | 77.8% | 0.04% | 0.015 |
| Graph today | 0.27 [0.24, 0.30] | 74.6% | 68.3% | 0.29% | 0.025 |
| Fix A | 0.33 [0.30, 0.36] | 74.0% | 70.5% | 0.18% | 0.021 |
| Fix B | 0.40 [0.37, 0.42] | 79.0% | 74.5% | 0.13% | 0.019 |
| Attribution patching (real Gemma) | 0.94 [0.94, 0.95] | 96.7% | 95.1% | 0.03% | 0.004 |

Paired, Fix B − graph today is Δρ +0.13 [0.10, 0.16], +4 pp [1, 8] in sign agreement and
+6 pp [1, 11] within tolerance on big edits (n = 1,198); it also has fewer catastrophic misses
(−0.2 pp [−0.3, −0.1]). After the Holm correction of §4.12 only the gains in ρ and in
catastrophic misses survive; those in sign agreement (p = 0.04) and within tolerance (p = 0.01)
do not. The pre-registered gate came out **A**: the interval of Δρ is above
zero, and the CLT graph without the fix ranks effects worse than the per-layer graph with it
(ρ(CLT linear) − ρ(PLT Fix B) = −0.09 [−0.12, −0.05] on the same prompts). Cross-layer
transcoders do help on their own: the plain CLT graph has ρ 0.27 against 0.21 for the per-layer
graph (§4.9), and Fix B on the CLT reaches 0.40 against 0.36. The gain holds in every task
family (most on IOI, 0.14 → 0.33, and arithmetic, 0.25 → 0.44; least on narrative,
0.42 → 0.47) and grows with depth: by edited layer, Fix B's ρ rises from 0.15–0.35 in layers
0–11 to 0.59–0.83 in layers 20–25, where it is highest of all levels at the last layer.

Attribution patching on the real model ranks far better than every graph level on the CLT
too:
- Fix B − attribution patching is Δρ −0.55 [−0.57, −0.52];
- −18 pp [−20, −15] in sign agreement;
- −21 pp [−25, −17] within tolerance.

Against circuit-tracer's frozen-attention ground truth, which agrees with the fully live one at
ρ 0.80, Fix B's margin over the plain graph shrinks to Δρ +0.05 [0.02, 0.08] and Fix A ranks
best (ρ 0.41 against 0.39 for Fix B): part of what Fix B restores is the attention response
that this ground truth removes by construction.

### 4.11 Feature → feature edges

Sections 4.1 to 4.10 test only what a feature does to the output. An attribution graph also
asserts edges between features: "feature A moves feature B by w". We tested those edges with
the same edit procedure, on 2 top and 2 random features per layer instead of 3 and 3 (DECISIONS.md D8, fixed before any edge number; `twinlens/fidelity/edges.py`,
`experiments/edge_sweep.py`, `experiments/analyze_edges.py`). For each edit at (l, p, f) the
targets are downstream features (l′ > l, p′ ≥ p, active on the clean prompt): up to 10 with the
largest predicted change according to the graph, and up to 10 drawn at random from the rest
(fewer when too few targets are eligible), so that
the test does not only cover what the graph itself selects. The prediction of a level is the
change of the target's pre-activation inside that twin, which for the plain linear twin is
exactly Δa times the graph's total effect of the source on the target, summed over all paths
through intermediate features (not only the direct edge). The truth is the target's activation when its
transcoder reads the residual stream of the real model after the edit. All numbers are 95%
cluster bootstraps over the 56 prompts.

| Model (transcoders) | pairs | ρ graph today | ρ Fix B | Δρ Fix B − graph | sign agree, graph → Fix B |
|---|---|---|---|---|---|
| GPT-2 small (PLT) | 98,560 | 0.45 [0.43, 0.47] | 0.68 [0.66, 0.69] | +0.23 [0.21, 0.24] | 76.3% → 86.9% |
| Gemma-2-2B (PLT) | 336,000 | 0.49 [0.47, 0.51] | 0.57 [0.56, 0.59] | +0.08 [0.08, 0.09] | 88.0% → 89.8% |
| Gemma-2-2B (CLT 426K) | 315,658 | 0.61 [0.59, 0.62] | 0.65 [0.64, 0.67] | +0.04 [0.04, 0.05] | 84.2% → 86.2% |

Sign agreement is measured on targets that really move (|Δact| > 0.1 · act₀).

![Feature-to-feature edges](../experiments/figures/F9_edges.png)

Three things stand out. First, the graph's internal edges are more faithful than its
feature → output effects. Without the fix the graph ranks the change of downstream features
at ρ 0.45, 0.49 and 0.61, against 0.20, 0.21 and 0.27 for the change of the output on the
same edits (§4.5, §4.9, §4.10). Second, fidelity falls with the number of layers between the
two features, as for the output (§4.3): one layer apart, Fix B predicts the ranking almost
perfectly on all three models (ρ 0.99, 0.99 and 1.00; graph today 0.81, 0.92 and 0.94), while
eight or more layers apart ρ is 0.39, 0.25 and 0.47 (graph today 0.17, 0.21 and 0.43). At one
layer distance most of Fix B's remaining squared error comes from targets that switch off in
the real model, which no linear prediction can follow. That is 3.0% to 5.3% of the targets at
that distance (2.6% to 3.5% over all distances). Third, Fix B helps inside the graph on every model: the interval of Δρ lies above
zero in every distance bin and for both target groups. The gain is largest on GPT-2 and on
random targets (+0.31 [0.29, 0.32] on GPT-2, +0.16 on Gemma PLT, +0.10 on Gemma CLT), and it
is smaller than at the output on both Gemma models.

Against circuit-tracer's frozen-attention intervention as ground truth, the picture changes
on the CLT. There, Fix B's gain over today's graph disappears (Δρ −0.01 [−0.01, −0.00]), and
keeping only the LayerNorm Jacobian ranks best (ρ 0.67 against 0.66 for the plain graph). On
the per-layer transcoders the gain shrinks but stays (+0.06 [0.05, 0.07] on Gemma, +0.16
[0.14, 0.18] on GPT-2). As for the output (§4.10), what Fix B adds on the CLT is the response
of attention, which this ground truth removes by construction. So for the question that
circuit-tracer's intervention asks, the edges of today's CLT graph are already about as good
as the fix makes them; read as statements about the model with live attention, they miss part
of the effect.

### 4.12 Re-analysis: what the existing sweeps say about use

No new runs. This section re-reads the sweeps of §4.1–4.11 with questions fixed before any number
was computed (DECISIONS.md D10-0, `experiments/analyze_reanalysis.py`, block `reanalysis` of
`summary.json`; 95% cluster bootstraps over prompts).

**Disagreement as a warning light.** Even where Fix B is not the better predictor, the gap
between today's graph and Fix B tells a user *which* of today's predictions to distrust. On big
edits, |graph − Fix B| separates the graph's misses from its hits better than the size of the
graph's own prediction, the best simple signal of §4.6:

| Model | AUROC, |graph − Fix B| | AUROC, |graph| | paired difference |
|---|---|---|---|
| GPT-2 small (PLT) | 0.95 [0.92, 0.97] | 0.87 [0.82, 0.92] | +0.08 [0.03, 0.12] |
| Qwen3-0.6B (PLT) | 0.81 [0.72, 0.88] | 0.78 [0.69, 0.85] | +0.04 [−0.08, 0.13] |
| Gemma-2-2B (PLT) | 0.83 [0.79, 0.88] | 0.73 [0.67, 0.80] | +0.10 [0.03, 0.18] |
| Gemma-2-2B (CLT 426K) | 0.80 [0.77, 0.83] | 0.72 [0.68, 0.76] | +0.08 [0.03, 0.13] |

By the pre-registered reading (AUROC ≥ 0.80 and a paired interval above zero) this is a use on
GPT-2, Gemma PLT and, only just, the CLT; not on Qwen3.

**Normalisation alone, against circuit-tracer's own intervention.** circuit-tracer's default
`feature_intervention` freezes attention patterns but keeps LayerNorm live, while its graph
freezes both. Against that intervention, keeping only the normalisation Jacobian (Fix A) helps
on the CLT at the output, Δρ +0.07 [0.04, 0.10] (0.35 → 0.41), and on its edges, though barely,
+0.010 [0.009, 0.011] (0.665 → 0.675); Fix B helps less at the output (+0.05 [0.01, 0.08]) and
hurts on the edges (−0.008 [−0.012, −0.004]). On per-layer transcoders Fix A also beats Fix B
on edges against this truth (GPT-2 +0.22 vs +0.17, Gemma +0.07 vs +0.06 over the plain graph).

**Where something happens.** On big edits only, which are almost all top-selected features
(random features rarely move the output: 11 to 33 big edits per model):

| Model | ρ graph | ρ Fix B | ρ AtP | within tol: graph / Fix B / AtP / "no change" | clipped mean error: graph / AtP / "no change" |
|---|---|---|---|---|---|
| GPT-2 | 0.24 | 0.66 | 0.89 | 54% / 80% / 94% / 75% | 0.65 / 0.04 / 0.13 |
| Qwen3 | 0.62 | 0.78 | – | 52% / 62% / – / 59% | 0.47 / – / 0.21 |
| Gemma PLT | 0.65 | 0.79 | 0.94 | 79% / 90% / 97% / 80% | 0.09 / 0.03 / 0.12 |
| Gemma CLT | 0.53 | 0.55 | 0.90 | 68% / 75% / 95% / 68% | 0.17 / 0.04 / 0.14 |

On the CLT, today's graph is no closer than "no change" on big edits, and its clipped mean error
is larger.

A user typically asks which features matter most for a prompt. Per prompt, among the
ablations, the share of the 10 features with the largest predicted effect that are among the 10
with the largest real effect (chance 0.14 on GPT-2 and Qwen3, 0.06 on Gemma):

| Model | graph | Fix B | AtP | Fix B − graph | Fix B − AtP |
|---|---|---|---|---|---|
| GPT-2 | 0.57 | 0.64 | 0.85 | +0.07 [0.03, 0.11] | −0.21 [−0.26, −0.17] |
| Qwen3 | 0.40 | 0.50 | – | +0.10 [0.04, 0.18] | – |
| Gemma PLT | 0.40 | 0.56 | 0.84 | +0.16 [0.12, 0.20] | −0.28 [−0.33, −0.24] |
| Gemma CLT | 0.52 | 0.59 | 0.82 | +0.06 [0.02, 0.11] | −0.24 [−0.28, −0.20] |

So today's graph names about half of the ten most important edited features. Fix B adds 6–16
points. One backward pass through the real model names more than four in five. The pool is the edited features (top by direct effect plus random), not every active feature.

**Depth, CLT against PLT.** Lange et al. (2026) argue that CLTs rewrite deep circuits as shallow
ones. On Gemma-2-2B, the plain CLT graph predicts better than the plain PLT graph for edits in
layers 0–19 (by +0.09 to +0.18 in ρ per bin, all intervals above zero), but worse in layers
20–25 (0.42 against 0.52, −0.10 [−0.15, −0.04]); with Fix B that last gap closes (−0.03
[−0.08, 0.02]). Our data do not show the CLT graph being less predictive in early layers.

**Multiple comparisons.** The family is every paired difference behind a headline claim: Fix B −
graph on four models and Fix B − attribution patching on three, four metrics each, 28 tests.
With the corrected gradient, 22 survive a Holm correction at 0.05, including:
- every gain in ρ over today's graph;
- every Fix B − attribution-patching difference in ρ, sign agreement and within tolerance, all
  in favour of attribution patching.

Four Fix B − graph claims do not survive: sign agreement on Qwen3 and on the CLT, within
tolerance on the CLT, and catastrophic misses on Gemma PLT, which the report did not claim.
§4.7 and §4.10 are worded accordingly.

### 4.13 Pruned circuits from unfrozen graphs

The fix of §4.5 is two opt-in flags on circuit-tracer's `attribute()` (`freeze_attention`,
`freeze_layernorm`; proposed in circuit-tracer PR #123, closed without merging on 2 December
2026 after this test). What a user takes from a graph is usually a pruned
circuit, not single-edit predictions. So the question is whether circuits picked from a graph
with the derivatives kept are more faithful. The test was pre-registered before any number
(DECISIONS.md D10). Every graph is built by circuit-tracer itself, on the PR's branch (commit
`8c35dc2`). Interventions run through a batched TwinLens engine (`twinlens/ct/fast.py`) that
matches circuit-tracer's `feature_intervention` to 10⁻⁴ (`tests/test_ct.py`).

**Setup.**
- Gemma-2-2B with the 426K CLT (primary) and with the Gemma Scope PLTs.
- Prompts: the first 20 of each external family of D9 (`ioi`, `sva`, `factual`), 60 in total.
- The graph attributes the answer token. The metric m is its demeaned logit.
- Three graphs per prompt:
  - G1: today's graph, both frozen;
  - G2: LayerNorm live;
  - G3: both live.
- Candidate features: the union of the three graphs' feature nodes.
- Six rankings of the candidates:
  - R1–R3: node influence in G1–G3;
  - R4: |attribution patching| on the real model;
  - R5: |activation × direct edge| in G1;
  - R6: random.
- keep(K) zeroes every candidate outside the top K. The score is the area under
  F_keep(K) = (m(keep K) − m(keep 0)) / (m(all) − m(keep 0)) over log K, for K = 10 to 1,000.
  remove(K) zeroes the top K instead.
- Truth: circuit-tracer's `feature_intervention` with live attention (T1, primary) and with
  its default frozen attention (T2).
- Code: `experiments/circuits_sweep.py`, `experiments/analyze_d10.py`, block `d10` of
  `summary.json`. Intervals are 95% bootstraps over prompts.

**Result.** The answer is top-1 on all 60 prompts, and no prompt is excluded on m. Area under
T1, CLT:

| Ranking | keep-area | remove-area |
|---|---|---|
| R1, influence in today's graph | **0.595** [0.564, 0.624] | **0.661** [0.605, 0.727] |
| R2, influence with LayerNorm live | 0.562 [0.531, 0.592] | 0.605 [0.557, 0.655] |
| R3, influence with both live | 0.562 [0.526, 0.597] | 0.610 [0.560, 0.661] |
| R4, \|attribution patching\| | 0.540 [0.506, 0.573] | 0.558 [0.494, 0.622] |
| R5, \|activation × direct edge\| | 0.579 [0.550, 0.609] | 0.583 [0.528, 0.639] |
| R6, random | 0.145 [0.114, 0.175] | 0.119 [0.083, 0.158] |

The primary comparison, keep-area R3 − R1, is **−0.033 [−0.053, −0.012]**. Its upper bound
is below zero, so by the pre-registered rule the result is **negative**: the circuits picked
from the unfrozen graph are slightly *less* faithful than today's.

The secondary comparisons agree:
- remove-area, R3 − R1: −0.051 [−0.085, −0.024];
- R2 − R1 under T2, the truth that freezes attention like the graph: keep +0.031 [−0.019,
  0.090], remove −0.042 [−0.059, −0.026];
- the unfrozen graph against the other rankings: R3 − R4 keep +0.022 [0.001, 0.043], and
  R3 − R5 keep −0.017 [−0.042, 0.005].

**Per-layer transcoders (secondary).** With the Gemma Scope PLTs, the same comparisons point
the same way, more strongly:

| PLT, area under T1 | keep-area | remove-area |
|---|---|---|
| R1, influence in today's graph | **0.442** [0.380, 0.495] | **0.480** [0.412, 0.557] |
| R3, influence with both live | 0.393 [0.344, 0.439] | 0.388 [0.304, 0.490] |
| R3 − R1 | −0.049 [−0.086, −0.015] | −0.092 [−0.148, −0.037] |
| R4, \|attribution patching\| | 0.319 [0.252, 0.378] | 0.345 [0.277, 0.422] |
| R6, random | 0.067 [0.044, 0.093] | 0.061 [0.041, 0.082] |

The answer is top-1 on all 60 prompts, and no prompt is excluded on m (8 are excluded on the
logit difference).
- Under T2 the gap widens: keep-area R3 − R1 is −0.150 [−0.233, −0.051], and R2 − R1 is
  −0.166 [−0.247, −0.064].
- Here the unfrozen ranking does beat |attribution patching|: R3 − R4 keep +0.074 [0.024,
  0.125].

Every graph ranking is far above random. On the CLT, ranking by |attribution patching| does not beat
today's graph here, although attribution patching predicts single edits far better (§4.8).
Zeroing hundreds of features at once is not a small edit, so a first-order score is no
guide to which set matters jointly.

**Size of the pruned graphs.** circuit-tracer's default `prune_graph(G, 0.8, 0.98)` keeps more
of the unfrozen graph. On the CLT:
- features (median per prompt): 256 → 283 → 321 for G1 → G2 → G3;
- edges: 12,570 → 14,121 → 17,645, so G3 has 40% more than G1;
- build time: 84 s → 89 s → 106 s.

Those circuits keep about as much of the model's behaviour: mean F_keep under T1 is 0.77,
0.75 and 0.79.

The PLT graphs are far larger: 1,681 → 1,734 → 1,898 features and 0.52 M → 0.53 M → 0.61 M
edges, so G3 has 13% more features and 18% more edges. Mean F_keep is 0.84, 0.80 and 0.82.

**Dose (D10-B, descriptive).** Per prompt, the top 10 features of R1 and 10 random candidates
are set one at a time to s × their clean activation. Each prediction is the change in
activation times the feature's per-unit total effect on the target. Spearman ρ with the real
effect, T1, 1,200 edits per s:

| s | today's graph (G1) | both live (G3) | attribution patching |
|---|---|---|---|
| −2 | 0.44 [0.37, 0.50] | 0.09 [0.00, 0.18] | 0.47 [0.38, 0.54] |
| 0 (ablation) | 0.30 [0.21, 0.38] | 0.19 [0.10, 0.29] | **0.74** [0.67, 0.81] |
| 2 | −0.14 [−0.23, −0.05] | 0.24 [0.14, 0.32] | **0.83** [0.77, 0.88] |
| 5 | −0.31 [−0.37, −0.24] | 0.29 [0.19, 0.38] | 0.50 [0.43, 0.57] |
| 10 | −0.36 [−0.41, −0.30] | 0.31 [0.22, 0.40] | 0.35 [0.27, 0.43] |

The real effects are far from linear in s. The median absolute departure from the linear
extrapolation of the ablation effect is 0.02 at s = 2, 0.21 at s = 5 and 0.76 at s = 10. Every
prediction here is linear in s, so it degrades away from s ≈ 0–2.
- Attribution patching is best near the clean activation. On large effects its share within
  tolerance falls from 76% at s = 2 to 27% at s = 10.
- Today's graph ranks steering effects in the wrong direction for s ≥ 2.
- The unfrozen graph stays weakly positive.

With the PLTs the real effects are closer to linear: the median departure is 0.01, 0.08 and
0.26 at s = 2, 5 and 10.
- Attribution patching is the best predictor at every s: ρ 0.71, 0.90, 0.92, 0.65 and 0.40 for
  s = −2 to 10.
- Today's graph does not invert, but it falls to 0.05 [−0.04, 0.14] at s = 10. The unfrozen
  graph stays at 0.28 [0.20, 0.35] there.

So unfreezing helps in one place: large positive steering, where today's graph inverts (CLT)
or fades (PLT). Even there, attribution patching is as good or better.

**Reading.** On both transcoder families, keeping the derivatives does not give better
circuits. It gives slightly worse ones, and larger pruned graphs. Together with §4.8, this
closes the question left open on circuit-tracer PR #123: the flags do not earn their
complexity in circuit-tracer, and the PR was closed without merging on 2 December 2026.

### 4.14 Held-out prompts from public benchmarks

Every single-edit number above comes from the 56 prompts we wrote. To check that they hold on
prompts we did not choose, the sets, the filter and the analysis were fixed before any external
number existed (DECISIONS.md D9, with the attribution-patching addition of 24 November).

**Setup.**
- Families, each pinned to a revision (`experiments/build_external_prompts.py`):
  - `ioi`: the MIB release of the Wang et al. (2023) templates (`mib-bench/ioi`, test split);
  - `sva`: six subject-verb agreement paradigms of BLiMP, cut before the verb;
  - `factual`: 13 LRE factual relations (Hernandez et al., 2024);
  - `greater_than`: the template of Hanna et al. (2023), GPT-2 only, since Gemma's tokenizer
    splits numbers into digits.
- Filter: the answer and a contrast token (a wrong answer of the same kind) are single tokens,
  and the model's top-1 is the answer. The first N candidates that pass are kept, per model.
  N is 100 per family on GPT-2 and 60 on Gemma-2-2B. BLiMP yields fewer: 39 `sva` prompts on
  GPT-2 and 33 on Gemma. They are reported as they are; the filter was not loosened.
- Edits, levels and seeds as in §4.1, §4.9 and §4.10. The ground truth is the real model,
  with attention live.
- Second target: the change of logit(answer) − logit(contrast), next to Δ log p of the answer.
- Analysis: `experiments/analyze_external.py`, blocks `external_<model>` of `summary.json`;
  95% cluster bootstraps over prompts (1,000, seed 0).
- Pre-registered reading: the claim "Fix B improves ρ over today's graph" replicates on a model
  if the interval of the paired Δρ is above zero. Attribution patching is read the same way.

The first GPT-2 run lacked Fix A and Fix B: on the development prompts those levels had been
added later by a separate script. It was discarded and the whole sweep rerun with every level,
on the same edits, before any analysis.

**GPT-2 small.** 339 prompts (100 `ioi`, 39 `sva`, 100 `factual`, 100 `greater_than`) and
32,544 edits:

| Level | ρ [95% CI] | sign agree (big) | within tol (big) | catastrophic | mean err | ρ, logit difference |
|---|---|---|---|---|---|---|
| Direct edges | 0.19 [0.17, 0.22] | 63.4% | 65.8% | 0.6% | 0.044 | 0.19 [0.17, 0.22] |
| Graph today | 0.17 [0.15, 0.20] | 64.6% | 57.0% | 2.8% | 0.146 | 0.17 [0.14, 0.20] |
| Fix A | 0.35 [0.33, 0.38] | 73.2% | 70.6% | 0.7% | 0.045 | 0.36 [0.33, 0.39] |
| **Fix B** | **0.54 [0.53, 0.56]** | **84.5%** | **79.9%** | **0.2%** | **0.030** | **0.54 [0.53, 0.56]** |
| Nonlinear twin | 0.54 [0.53, 0.56] | 84.6% | 79.1% | 0.8% | 0.046 | 0.55 [0.54, 0.57] |
| Attribution patching (real GPT-2) | 0.95 [0.94, 0.95] | 97.1% | 93.2% | 0.1% | 0.010 | — |

The development result replicates. Paired, Fix B − today's graph is Δρ **+0.37 [0.34, 0.39]**
(development: 0.20 → 0.53), +20 pp [18, 22] in sign agreement and +23 pp [21, 25] within
tolerance on big edits. On the logit difference it is +0.37 [0.35, 0.40]. The interval is above
zero in every family:

| Family | ρ, graph today | ρ, Fix B | Δρ [95% CI] | ρ, attribution patching |
|---|---|---|---|---|
| `ioi` (100) | −0.11 | 0.55 | +0.66 [0.62, 0.71] | 0.94 |
| `sva` (39) | 0.14 | 0.35 | +0.21 [0.16, 0.26] | 0.96 |
| `factual` (100) | 0.25 | 0.57 | +0.32 [0.28, 0.37] | 0.94 |
| `greater_than` (100) | 0.36 | 0.58 | +0.22 [0.18, 0.26] | 0.95 |

As on the development prompts (§4.5), the gain is largest on IOI, the attention-mediated
circuit, where today's graph ranks effects slightly in the wrong order.

Attribution patching also replicates: it is ahead of today's graph by Δρ +0.77 [0.74, 0.80] and
of Fix B by +0.40 [0.39, 0.42] (development: +0.42), and ahead of Fix B in every family
(smallest gap +0.36 on `greater_than`, largest +0.61 on `sva`).

**Gemma-2-2B, per-layer transcoders.** 153 prompts (60 `ioi`, 33 `sva`, 60 `factual`) and
47,676 edits, with the Gemma Scope transcoders of §4.9:

| Level | ρ [95% CI] | sign agree (big) | within tol (big) | catastrophic | mean err | ρ, logit difference |
|---|---|---|---|---|---|---|
| Direct edges | 0.23 [0.21, 0.25] | 72.1% | 79.1% | 0.04% | 0.020 | 0.28 [0.26, 0.30] |
| Graph today | 0.23 [0.21, 0.25] | 70.9% | 74.1% | 0.07% | 0.026 | 0.30 [0.27, 0.32] |
| Fix A | 0.31 [0.29, 0.33] | 77.0% | 80.9% | 0.02% | 0.018 | 0.33 [0.31, 0.35] |
| **Fix B** | **0.38 [0.37, 0.40]** | **79.8%** | **82.6%** | **0.02%** | **0.017** | **0.41 [0.39, 0.42]** |
| Nonlinear twin | 0.26 [0.24, 0.27] | 77.0% | 72.1% | 0.08% | 0.043 | 0.27 [0.26, 0.29] |
| Attribution patching (real Gemma) | 0.95 [0.95, 0.95] | 98.5% | 96.4% | 0.02% | 0.005 | — |

The development result replicates here too. Paired, Fix B − today's graph is Δρ
**+0.16 [0.13, 0.18]** (development: +0.15 [0.12, 0.18], 0.21 → 0.36), +9 pp [6, 12] in sign
agreement and +8 pp [6, 11] within tolerance on big edits; on the logit difference it is
+0.11 [0.09, 0.13]. The interval is above zero in every family, though the gain is small on
`sva`:

| Family | ρ, graph today | ρ, Fix B | Δρ [95% CI] | ρ, attribution patching |
|---|---|---|---|---|
| `ioi` (60) | 0.12 | 0.35 | +0.23 [0.20, 0.26] | 0.95 |
| `sva` (33) | 0.30 | 0.39 | +0.08 [0.05, 0.13] | 0.97 |
| `factual` (60) | 0.28 | 0.42 | +0.14 [0.10, 0.18] | 0.94 |

As on the development prompts, the nonlinear replacement twin is worse than Fix B (ρ 0.26
against 0.38, mean error 2.5 times larger), and catastrophic misses are too rare on Gemma to
separate the levels. Attribution patching replicates as well: ahead of today's graph by
Δρ +0.72 [0.70, 0.75] and of Fix B by +0.57 [0.55, 0.58] (development: +0.60), and ahead of
Fix B in every family by at least +0.52 (`factual`).

<!-- D9 Gemma CLT: pending -->

## 5. Limitations

- **Three models, three transcoder families.** GPT-2 small with per-layer transcoders,
  Qwen3-0.6B with `circuit-tracer` transcoders, where we covered only the upper 18 layers and
  far fewer edits (§4.7), and Gemma-2-2B with Gemma Scope transcoders whose splice recovery is
  uneven across layers (§4.9). Cross-layer transcoders were tested on one model only
  (Gemma-2-2B with the 426K CLT, §4.10), without the nonlinear replacement twin. Models beyond
  2B parameters remain untested.
- **One gradient baseline.** §4.8 compares the graph with attribution patching on GPT-2 and
  both Gemma-2-2B replacements. Integrated-gradient variants (Marks et al., 2024; Hanna et al.,
  2024) and AtP* (Kramár et al., 2024) were not run, and Qwen3 was not tested. Because the edits
  are small, first-order attribution patching is close to the truth. On larger edits it does
  degrade: on the CLT, ρ falls from 0.83 at twice the clean activation to 0.35 at ten times it
  (§4.13).
- **Feature → feature edges are tested only for single edits on the development prompts.**
  §4.11 measures downstream features' responses for the edits of §4.1, §4.9 and §4.10, with
  20 targets per edit. Paths through several features and the trust model were not tested on
  edges.
- **Effects are small and early layers dominate the failures.** See §3 and §4.1: few edits
  move the output by more than 0.2 nats, and three quarters of the catastrophic misses are
  layer-0 edits. Results for large, behaviour-changing interventions are not established.
- **Top features are selected by the quantity being evaluated.** The "top" group is chosen by
  |direct effect|, the level-1 prediction, so its predictions are biased towards
  overestimation by selection.
- **The intervention is defined in the twin's basis.** In the real model we move the feature's
  decoder direction rather than "the concept". This is the natural ground truth for the claim
  "this edge matters", but it is not the only possible one.
- **The tolerance threshold is a choice** (0.1 nats + 25%). The ladder's ordering is the same
  under rank correlation and cosine, which use no threshold.
- **Small prompt set** (56 prompts, written by us), and only one prediction target per prompt
  (the top-1 token). The bootstrap is over prompts, so the intervals reflect this.
- **Graphs built on Fix B are denser.** Edges then also flow through attention *scores* (QK
  paths), not only OV paths. Effects remain additive and exact for the linear twin. After
  circuit-tracer's default pruning, the unfrozen CLT graph keeps 25% more features and 40%
  more edges (§4.13).
- **The trust model is fitted to this distribution of edits** (top and random features, ablate
  and ×2). Its transfer to other edit types, such as steering with large coefficients, is untested.

## 6. Related work

- **Circuits and their validation.** Elhage et al. (2021) give the framework. Olsson et al.
  (2022) and Wang et al. (2022) describe the circuits we reproduce. Meng et al. (2022)
  introduced causal tracing. On activation-patching practice: Zhang & Nanda (2024); Heimersheim
  & Nanda (2024).
- **Sparse replacement models.**
  - Sparse autoencoders: Bricken et al. (2023); Cunningham et al. (2023).
  - Sparse feature circuits: Marks et al. (2024).
  - Transcoders: Dunefsky, Chlenski & Nanda (2024).
  - Attribution graphs with cross-layer transcoders (Ameisen et al., 2025; Lindsey et al.,
    2025), and the open-source `circuit-tracer` library.
  - Attention in attribution graphs: Kamath et al. (2025) attribute attention *scores* to
    query and key features while keeping the pattern frozen; Fix B instead differentiates
    through the pattern.
- **Gradient attribution on the real model.** Attribution patching and its refinements (Syed
  et al., 2024; Kramár et al., 2024; Hanna et al., 2024) and the integrated-gradient effects
  of Marks et al. (2024) take gradients through the real model, where LayerNorm and attention
  are differentiated unless explicitly detached (we have not checked each method's exact
  treatment). Kramár et al. identify softmax saturation as a failure mode of first-order
  estimates through attention. Keeping these derivatives is therefore not new outside
  replacement-model graphs; our point is that the graph setting can have them too without
  losing linearity. On these edits attribution patching through the real model still predicts
  far better than the fixed graph (§4.8): the rest of the graph's error is in the
  transcoders.
- **Faithfulness of replacement models.** Ameisen et al. report that perturbation agreement
  decays with depth and suspect the frozen normalisation denominators. Our contributions:
  - decomposing that error into frozen-LN, frozen-attention and transcoder components, on a
    large sampled set of interventions;
  - showing that restoring the two dropped first-order terms removes it without giving up
    linearity;
  - showing that the remaining failures can be anticipated from the clean run.

## 7. Reproducing

```
make test           # 33 tests, including the reproduction suite
make sweep          # 8,064 edits, ~40 min on a laptop CPU (resumable)
python experiments/extend_sweep.py --modes linear_lnjac     # Fix A, ~10 min
python experiments/extend_sweep.py --modes linear_fulljac   # Fix B, ~15 min
python experiments/qwen_prepare.py                                   # Qwen3 transcoders, ~6 GB, ~70 min
python experiments/fidelity_sweep.py --model qwen3 --per-family 2 --n-top 2 --n-random 2   # 2,304 edits, ~30 min
python experiments/gemma_prepare.py                                  # Gemma-2-2B weights + Gemma Scope transcoders
python experiments/fidelity_sweep.py --model gemma2 --n-top 3 --n-random 3   # 17,472 edits, ~5 h on 8 vCPU, 16 GB RAM
python experiments/atp_baseline.py --model gemma2                    # attribution patching on Gemma
make analyze        # analyze.py + analyze_generalization.py: summary.json, trust_model.json, figures
make serve          # dashboard at http://localhost:8000
```

The sweep's raw output (`experiments/results/fidelity.parquet`, 1.3 MB) is committed, so
`make analyze` reproduces every number above without re-running the sweep (the robustness
checks of §3–§4.9 are in the `robustness` and `generalization` blocks of `summary.json`). The
latency figures in the README come from `make bench`.

## References

- Ameisen, E., Lindsey, J., et al. (2025). *Circuit Tracing: Revealing Computational Graphs in
  Language Models.* Transformer Circuits Thread.
- Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With
  Dictionary Learning.* Transformer Circuits Thread.
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). *Sparse Autoencoders
  Find Highly Interpretable Features in Language Models.* arXiv:2309.08600.
- Dunefsky, J., Chlenski, P., & Nanda, N. (2024). *Transcoders Find Interpretable LLM Feature
  Circuits.* NeurIPS 2024.
- Elhage, N., et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer
  Circuits Thread.
- Heimersheim, S., & Nanda, N. (2024). *How to use and interpret activation patching.*
  arXiv:2404.15255.
- Hanna, M., Pezzelle, S., & Belinkov, Y. (2024). *Have Faith in Faithfulness: Going Beyond
  Circuit Overlap When Finding Model Mechanisms.* COLM 2024. arXiv:2403.17806.
- Kamath, H., Ameisen, E., et al. (2025). *Tracing Attention Computation Through Feature
  Interactions.* Transformer Circuits Thread.
- Kramár, J., Lieberum, T., Shah, R., & Nanda, N. (2024). *AtP\*: An efficient and scalable
  method for localizing LLM behaviour to components.* arXiv:2403.00745.
- Lange, G., RGRGRG, Dearstyne, K., & Maher, K. (2026). *Cross-Layer Transcoders are incentivized
  to learn Unfaithful Circuits.* LessWrong, 2 February 2026.
  https://www.lesswrong.com/posts/6CS2NDmoLCFcEJMor/
- Lindsey, J., et al. (2025). *On the Biology of a Large Language Model.* Transformer Circuits
  Thread.
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2024). *Sparse
  Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models.*
  ICLR 2025. arXiv:2403.19647.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing Factual
  Associations in GPT.* NeurIPS 2022.
- Olsson, C., et al. (2022). *In-context Learning and Induction Heads.* Transformer Circuits
  Thread.
- Syed, A., Rager, C., & Conmy, A. (2024). *Attribution Patching Outperforms Automated Circuit
  Discovery.* BlackboxNLP 2024.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). *Interpretability
  in the Wild: a Circuit for Indirect Object Identification in GPT-2 small.* arXiv:2211.00593.
- Zhang, F., & Nanda, N. (2024). *Towards Best Practices of Activation Patching in Language
  Models.* ICLR 2024.
