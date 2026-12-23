# What an intervention means in TwinLens

This file fixes, as equations, the ground truth that `twinlens verify` and `twinlens bench`
measure, before any code computes a number (rule 8 of the v2 plan). Code that disagrees with
this file is a bug in the code or a change to this file, made explicitly, with a version bump.
Agreement with circuit-tracer's `feature_intervention` shows only that the two implementations
agree, not that either is right; the invariants in §7 are what check correctness.

Version: **semantics v1** (2026-12-20).

## 1. Objects

- Model: a decoder-only transformer with `L` layers, run on one prompt of `P` tokens. `r_l[p]`
  is the residual stream entering layer `l` at position `p`.
- Transcoder input and output, the hooks circuit-tracer names `feature_input_hook` and
  `feature_output_hook`: `x_l[p]` is the MLP input of layer `l`, after its normalisation, and
  `y_l[p] = M_l(x_l[p])` is the tensor at `feature_output_hook`: the real MLP branch's output,
  including any post-MLP norm the architecture has (Gemma-2's `ln2_post`). The supported
  architectures (GPT-2, Llama, Qwen3, Gemma-2 in TransformerLens) add `y_l` to the residual
  stream unchanged, so a change `δ` to `y_l[p]` is a change `δ` to `r_{l+1}[p]`. An
  architecture where that is false needs its own section here before it is supported.
- Dictionary at layer `l`, with feature `f`:
  - pre-activation: `u_{l,f}[p] = W_enc^l[f] · x_l[p] + b_enc^l[f]` (after any input
    preprocessing the dictionary defines);
  - activation: `a_l[p] = σ_l(u_l[p])`, applied to the whole vector of layer `l` at position
    `p`: elementwise for ReLU and JumpReLU, a joint selection for TopK;
  - decoder vectors `d_{l→l', f}`. A per-layer transcoder (PLT) has only `l' = l`. A cross-layer
    transcoder (CLT) writes to every `l' ≥ l`.
  - reconstruction at output layer `j`, a function of the activations of every source layer
    `k ≤ j` (only `k = j` for a PLT):
    `R_j(a)[p] = b_dec^j + Σ_{k ≤ j} Σ_f a_{k,f}[p] · d_{k→j, f}`.
  - reconstruction error: `e_j[p] = y_j[p] − R_j(a)[p]`.
- Special positions: circuit-tracer's `zero_positions`, the BOS token. Activations there are
  defined as 0, and no intervention targets them.
- A *node* is `i = (l, p, f)`. Its clean activation is `a_i`, its live activation in an edited
  run is `ã_i`.

## 2. The intervention `do(a_i := v)`

The intervention is **decoder injection into the real model**, as in circuit-tracer's
`feature_intervention` with no `constrained_layers`:

1. Run the real model layer by layer. At layer `l`, compute the live activation `ã_i` of every
   intervened node at that layer from the live input `x̃_l` (after all upstream edits).
2. Set `Δ_i = v_i − ã_i`.
3. For every output layer `l'` the node writes to, add `Δ_i · d_{l→l', f}` to the real MLP output
   at position `p`:

   ỹ_{l'}[p] = MLP_{l'}(x̃_{l'}[p]) + Σ_{i at (·, p) writing to l'} Δ_i · d_{l→l', f}

4. Everything else is recomputed by the real model: real MLPs, and normalisation scales always
   live. Attention is live under truth **T1** (the default). Under **T2** the attention
   probabilities are held at the clean run (circuit-tracer's `freeze_attention=True`); values,
   outputs and everything else stay live. Every quantity below is meant under one truth, written
   `E^{T1}`, `E^{T2}` when it matters.

With `ã` the live encoded activations (from `x̃`, before any override) and `â` the overridden
ones (`â_i = v_i` for edited nodes, `ã_i` otherwise), the edited output at layer `j` is

   ỹ_j = M_j(x̃_j) + Σ_{edited i, l_i ≤ j} (v_i − ã_i) · d_{l_i→j, f_i}  =  R_j(â) + ẽ_j,
   with ẽ_j = M_j(x̃_j) − R_j(ã),

restricted to each node's position. The live error `ẽ_j` is taken *before* the override: an
error computed against `R_j(â)` would cancel the intervention.

Consequences, stated so they are never rediscovered as bugs:
- The real MLP stays in the computation. The transcoder's reconstruction error is therefore
  *live* (`ẽ_j` above). It is not frozen at its clean value as in the attribution graph.
- The intervened feature is not removed from the real MLP. Only its decoder contribution moves,
  by `Δ_i`. Setting `v_i = ã_i` is the identity (invariant I1).
- `Δ_i` is taken against the **live** activation, so in a multi-node edit a downstream node's
  `Δ` already sees the upstream edits. Order is the layer order of the forward pass.
- The value `v_i` is written as given. It does not pass through σ, so a clamp below a JumpReLU
  threshold is allowed and means what it says.
- The output head is `h(r) = S(U · N(r) + b_U)`: final norm `N`, unembedding `U` and bias
  `b_U`, and `S` the architecture's final transform (Gemma-2's soft cap
  `S(z) = c · tanh(z / c)`, the identity elsewhere). Logits are `z = h(r_L[P−1])`.

### Edit values
| name | value `v_i` |
|---|---|
| ablate (zero baseline) | `0` |
| scale ×s | `s · a_i`, s ∈ {−2, 2, 5, 10, 20} (the size ladder) |
| clamp c | `c` (a constant; reported with `c / a_i`) |
| mean baseline | `μ_{l,f}`: the mean of `a_{l,f}[q]` over every non-special position `q` of a reference prompt set `R`, zeros included. `R` and its hash are stored with the result. |
| resample baseline | `a_{l,f}^{(r)}[p_r]` on donor prompt `r ∈ R`, with positions aligned from the end (`p_r = P_r − (P − p)`; skipped if `p_r` is special or < 0). The effect is the mean over `K` donors (default 8); its spread is reported. |

## 3. The output functional

- The primary measure is `m(z) = z_t − (1/V) Σ_v z_v`, the demeaned logit of target token `t` at
  the last position. This is circuit-tracer's logit-node quantity, so graph predictions and
  truth are in the same units.
- Secondary measures are `log softmax(z)_t` and the logit difference `z_t − z_c` against a
  contrast token `c`.
- The **effect** of an edit is `E = m(z̃) − m(z)`. Every number states which measure it uses.

## 4. The three estimands (plan rule 7)

### (α) node → output
`E_α(i, v) = m(z̃ | do(a_i := v)) − m(z)`, with full downstream recomputation (§2). This is the
total effect of node `i` through every path. It does **not** validate any single edge.

Predictions of `E_α`:
- **graph**: `Δ_i · T_G(i)`, where `T_G(i)` is the graph's per-unit total effect, the sum over
  paths through the graph's feature nodes (`graph_math.total_effects`). A node absent from the
  graph has no prediction: it is reported as *not in graph*, never as a predicted 0 (§6).
- **AtP** (attribution patching):
  `Δ_i · Σ_{l'} ⟨ ∂m/∂y_{l'}[p] , d_{l→l', f} ⟩`.
  The gradient is taken in the **real** model at the clean run, with no detach anywhere: every
  path through later real MLPs, attention and norms is kept (the bug corrected on
  2026-11-24). Computed with zero leaves at `feature_output_hook` (`audit.real_gradient`).
  This is the first-order expansion of `E_α^{T1}`; scored against `E_α^{T2}` it is used across
  truths, and reports say so.
- **Graph per-unit effect.** circuit-tracer's adjacency `A[t, s]` is the source's
  activation-scaled contribution to the target (pre-activation units for a feature target,
  demeaned-logit units for a logit target), with source activation included once. The per-unit
  matrix is `W[t, s] = A[t, s] / a_s` over feature nodes and `w[s] = A[logit, s] / a_s`; the
  total is `T_G = w (I + W + W² + …)` (`graph_math.total_effects`, which refuses `a_s = 0`).
  Error and token nodes are sources only. A pruned edge contributes 0 to `T_G` and is not a
  separate claim.

### (β) direct edge s → t
The source is `s = (l_s, p_s, f_s)` and the target is `t = (l_t, p_t, f_t)`, with `l_t > l_s` and
`p_t ≥ p_s`.

`E_β(s → t, v) = ũ_t − u_t` under `do(a_s := v)`, **with the whole MLP branch at every layer
`l_s < l' < l_t` overridden** by its clean value plus the source's own injection:
`ỹ_{l'} = y_{l'} + Δ_s · d_{l_s→l', f_s}`. Intermediate feature and error contributions are
bypassed together; no recomputed intermediate error is asserted to equal the clean one.
- At layer `l_s` itself the real MLP input does not change, so `ỹ_{l_s} = y_{l_s} + Δ_s d_{l_s→l_s}`.
- Attention and norms are recomputed (T1), or attention is frozen (T2).
- `ũ_t` is the target's **pre-activation**: its post-activation is reported as well, but σ's
  threshold would make the estimand non-linear for no reason.

This removes every path through an intermediate MLP, and so through every intermediate feature
and error node. It is the real-model comparator chosen for the graph's direct edge; it is not
identical to the graph's propagation rule, which also freezes norms (and attention under T2).
The graph predicts
`Δ_s · A[t, s] / a_s`, where `A` is the adjacency matrix: an edge is the source's contribution
to the target's pre-activation.

The total feature → feature effect (no freezing) is reported separately as (β-total), the
quantity of report §4.11. It is not a test of an edge.

### (γ) circuit sufficiency and necessity
- Candidates: `C` = every active feature of the graph's prompt at a non-special position
  (`graph.active_features`). The circuit is `K ⊆ C`, e.g. the feature nodes kept by
  `prune_graph` at a node threshold τ.
- Baseline `b`: zero by default, or mean or resample (§2).
- keep(K): every `c ∈ C \ K` is set to `b`. remove(K): every `c ∈ K` is set to `b`.
  Here `m_full` is the clean run and `m_none` has all of `C` set to `b`.

  F_keep(K) = (m_keep − m_none) / (m_full − m_none)        F_remove(K) = (m_full − m_remove) / (m_full − m_none)

- These are undefined when `|m_full − m_none| < 0.1`; the prompt is then reported as
  *uninformative* and not scored. Scores outside [0, 1] are kept, not clipped.
- Meaning: γ is sufficiency and necessity *relative to the clean-active universe `C`*. Features
  outside `C` that turn on after an edit, and every reconstruction error, stay live, so
  keep(∅) is "every clean-active feature at its baseline", not "no feature computation".
- Resample baseline: one donor draw is shared by every node of a run, and the score is the
  ratio of the donor-averaged differences, not the average of per-donor ratios.
- Curves over τ (or over the top-K by a ranking) are summarised by their area over log K
  (`interventions.log_area`).

## 5. Error-node and token-node semantics
- In the graph, error nodes `ε_l = y_l − recon_l` and token embeddings are sources held at their
  clean values.
- In the truth (§2) nothing is held, except under (β), where the whole intermediate MLP branch
  is overridden (§4β).
- Every report says which one it uses.

## 6. Sampling frame (plan rule 9)
Interventions are chosen **before** any predictor is computed, from clean activations and graph
membership only:
- Strata: layer × graph membership (in the pruned graph, or not) × activation tercile, the
  terciles computed within each layer × membership cell.
- Design: simple random sampling without replacement inside each stratum. Allocation: when the
  `--budget` is at least the number of non-empty strata, each stratum first gets one node; the
  rest is split evenly between in-graph and out-of-graph nodes, then evenly over the strata of
  each half, capped by stratum size (`verify.sampling.stratified`).
  Inclusion probability `π_i = n_h / N_h`, stored per row; the seed is in `info`.
- Positivity: population estimates need `n_h ≥ 1` in every non-empty stratum. With a budget
  below the number of non-empty strata they are reported as not available, never computed.
- Population totals are Horvitz–Thompson estimates `Σ_sampled |E_i| / π_i`. The *missed* share
  (of `Σ |E_α|`, carried by nodes outside the graph) is a ratio of two such totals:
  `q̂ = Σ_sampled 1(i ∉ G) |E_i| / π_i  /  Σ_sampled |E_i| / π_i`.
- Predictor scores are design-weighted with `w_i = 1/π_i`: sign agreement is a weighted share,
  Spearman ρ is the weighted Pearson correlation of weighted mid-ranks (each node's estimated
  population rank), so both estimate the population value, not the sample's.
- Predictor scores over the whole frame treat an out-of-graph node as the graph predicting
  nothing (reported separately from a predicted 0); scores over in-graph nodes only are
  labelled as such.
- The primary results are unconditional. Results filtered to `|E| > 0.1` are secondary and
  labelled.

## 7. Invariants (`tests/test_semantics.py`; status in brackets)
- **I1, zero-edit identity** [tested]. `v_i = ã_i` for any node set, or no edited node at all,
  gives the logits of a plain forward pass of the model (max abs difference ≤ 1e-5 in float32),
  also for a downstream node set to its live value after an upstream edit.
- **I2, known effect** [tested]. For a node at the last layer and the last position, `E_α`
  equals `m(h(r_L + Δ d)) − m(h(r_L))`, computed by hand from the cached final residual `r_L`
  and the head `h` (§2), without the intervention code.
- **I2b, cross-layer injection** [tested]. For a CLT node at layer 0, the edit equals an
  independent forward pass that adds `Δ · d_{0→j}` at every layer `j` at the node's position,
  and a decoder whose only non-zero row is a later layer moves the output.
- **I3, finite difference** [tested]. The central difference
  `(E_α(i, a_i + ε) − E_α(i, a_i − ε)) / 2ε` equals the AtP per-unit value, for nodes spread
  over layers (float32 tiny model, ε = 1e-2, rtol 2e-2, atol 2e-3, and at least half of the
  derivatives larger than 10 × atol so the test cannot pass on zeros).
- **I4, parity** [tested]. The batched `fast.Intervener` equals `feature_intervention`, under T1 and T2
  (in `tests/test_ct.py`).
- **I5, adjacent layers** [pending, with β]. For a PLT with `l_t = l_s + 1`, (β) equals (β-total): no
  intermediate MLP exists.
- **I6, circuit endpoints** [pending, with γ]. keep(C) = remove(∅) = `m_full` (score 1 and
  0), keep(∅) = remove(C) = `m_none` (score 0 and 1), checked through the production circuit
  code against independently built interventions, with a proper subset and its complement.
