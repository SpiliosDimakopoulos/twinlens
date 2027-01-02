# Engineering & research decisions

Each entry: the decision, the evidence behind it, and what it rules out.

## D1. Own hookable GPT-2 instead of TransformerLens at runtime (2026-10-16)
**Context.** Target machine: CPU-only laptop (Ryzen 7 5700U, 16 GB RAM), with only ~2.5 GB of
free commit memory while other applications are running.
**Evidence.**
- After `import torch, transformer_lens` the process has **1.39 GB** private memory (0.69 GB of it
  is torch); TransformerLens pulls in transformers, datasets, etc.
- `HookedTransformer.from_pretrained("gpt2")` failed with `DefaultCPUAllocator: not enough memory`
  at ~1 GB RSS, because it keeps the HF model, the converted state dict and folded copies
  alive at the same time.
**Decision.** `twinlens/core/gpt2.py` implements GPT-2 in about 250 lines of PyTorch, using
TransformerLens hook names. `twinlens/core/weights.py` memory-maps safetensors files, so the
weights are served from the OS page cache and never copied.
**Result.** Load plus a full activation cache uses **0.81 GB** of private memory (0.82 GB in the later benchmark, `bench/latency.json`). Logits match HF
`GPT2LMHeadModel` to a max abs diff of 6.9e-5. Speed matches HF (~170 ms per forward pass for
15 tokens on this CPU).

## D2. Model = GPT-2 small; twin = Dunefsky et al. per-layer transcoders (2026-10-16)
**Why GPT-2 small.** It is the most studied model in mechanistic interpretability (IOI,
induction, factual recall), so our measurements can be checked against published results.
It also fits the memory budget. Qwen3-0.6B and Gemma-3-270M transcoders exist, but they would
not fit next to the model in ~2.5 GB. They are left to the Colab notebook.
**Transcoders.** `jacobdunefsky/gpt2small-transcoders`: 12 layers, 24,576 ReLU features each,
fp32, 151 MB per layer, memory-mapped.
**Input convention, verified empirically** (`spike/tc_variant.py`, layer 8): the input is
`LayerNormPre(resid_mid)`, i.e. centred and scaled with **no** LN affine, and `b_dec` is **not**
subtracted from it. The output is `hook_mlp_out`. This gives L0 ≈ 66 and FVU 0.41. Feeding the
affine `ln2` output instead gives FVU > 1, which is wrong.
**Splice test** (`spike/tc_splice.py`, 87-token paragraph, clean loss 2.883). Loss recovered
relative to mean-ablating the MLP:

| layer | spliced loss | mean-ablated loss | recovered |
|---|---|---|---|
| 2 | 2.888 | 2.956 | 94.2% |
| 5 | 2.907 | 2.946 | 63.0% |
| 8 | 2.897 | 2.992 | 87.0% |
| 11 | 2.928 | 3.092 | 78.6% |

The twin is good but imperfect. That gap is exactly what the fidelity study measures.

## D3. Three levels of "twin", from cheapest to most faithful (first design)

*Superseded: the study uses five twin levels plus two linear fixes; see §3 of the report. Kept
as the record of the original design.*

1. **Linear twin** (attribution graph). Attention patterns and LN scales are frozen, MLPs are
   replaced by transcoders plus error terms, and effects propagate linearly. Cheapest, and
   what attribution-graph UIs show.
2. **Local replacement twin.** Same frozen attention and LN, but downstream transcoder features
   are recomputed with their ReLU nonlinearity.
3. **Real model** (ground truth). The intervention is applied as a feature-direction edit
   (`mlp_out -= a_f * W_dec[f]`) and everything is recomputed.

Twin fidelity = agreement between the effect predicted at level 1 or 2 and the effect measured
at level 3.

## D4. Gemma-2-2B port (2026-11-11)

- **Weights**: `unsloth/gemma-2-2b`, an ungated mirror of `google/gemma-2-2b` (same single BF16
  `model.safetensors`), converted once to a memory-mapped F32 copy like Qwen3.
  `twinlens/core/gemma2.py` follows HF `modeling_gemma2.py` (transformers 4.57): embeddings
  × sqrt(d_model), four RMSNorms per block with a `1 + weight` factor, GQA, RoPE, alternating
  sliding-window layers (implemented, not just asserted), GeGLU (tanh GELU), tied unembedding.
  On a tiny random Gemma2 it matches HF to < 1e-5 (`tests/test_gemma_tiny.py`).
- **Transcoders**: Gemma Scope 16k-feature JumpReLU transcoders
  (`google/gemma-scope-2b-pt-transcoders`), with the per-layer L0 choice circuit-tracer uses
  (`mntss/gemma-scope-transcoders`). Each `params.npz` (stored F32 arrays `W_enc` [2304, 16384],
  `W_dec` [16384, 2304], `b_enc`, `b_dec`, `threshold`; checked from the zip directory) is
  streamed into an F32 safetensors file and memory-mapped. Features are `pre * (pre > threshold)`
  everywhere: clean trace, replacement levels, and hence the "active" set. The linear levels
  keep each feature's clean on/off gate, as with ReLU.
- **Norms**: every norm on the twin's path (`ln1`, `ln1_post`, `ln2`, and `ln2_post` if the
  transcoder writes before it) is frozen, linearised or live per level, through the same
  `hook_scale`/`hook_normalized` hooks as GPT-2 and Qwen3. Norms the transcoder replaces are
  computed and then overwritten, so their treatment does not matter.
- **Attention softcap** `50 tanh(s / 50)`: frozen levels freeze the pattern; live levels run the
  real cap; `linear_fulljac` multiplies the score perturbation by `1 - tanh²(s0 / 50)` before the
  softmax Jacobian. On the tiny model, leaving that factor out raises the Jacobian error vs.
  the live reference from 0.1% to 1.1%.
- **Final logit softcap** `30 tanh(l / 30)` is part of the read-out, applied identically at every
  level (like the metrics' log-softmax). The linear levels are affine before it; the tests check
  that with the cap switched off (`model.final_softcap = None`).
- **BOS**: Gemma prepends BOS (id 2); `skip_first` is False, since the sweep never edits BOS.

**Open question: which hooks the transcoders read and write.** The input is either the
pre-feedforward norm output with its `1 + weight` (`hook_mlp_in`) or without it
(`ln2.hook_normalized`). The output is the MLP output either after the post-feedforward norm
(`hook_mlp_out`) or before it (`mlp.hook_out`). Both are parameters of
`GemmaScopeTranscoderSet` (`in_hook`, `out_hook`). The defaults are `hook_mlp_in` and
`hook_mlp_out`. Evidence on circuit-tracer's side: its config names `ln2.hook_normalized` and
`hook_mlp_out`. With TransformerLens loaded `fold_ln=False` (as circuit-tracer does),
`hook_normalized` is taken *before* the weight, and its nnsight backend maps it to the inner
`_norm` call. That points to the input **without** the weight, and to the output after the
post-norm. `experiments/gemma_convention.py` settles it on real weights: FVU and single-layer
splice loss recovery for all four combinations at layers 2, 8, 14 and 20. Pick the combination
with low FVU, recovery near 1 and L0 near the published value, and change the defaults to match.

**Settled (2026-11-12, `out/convention.log`, real weights, 86 tokens):** input
`ln2.hook_normalized` (without the `1 + weight`), output `hook_mlp_out`, as circuit-tracer's
config suggests. It has the lowest mean FVU (0.45 vs 0.93 for `hook_mlp_in`; both `mlp.hook_out`
variants are > 1000) and L0 matches the published values (47.7/49, 63.4/52, 8.4/8, 14.4/11 at
layers 2/8/14/20); with `hook_mlp_in`, L0 is 2-3x too high at layers 2 and 8. Those are now the
defaults. Caveat: single-layer splice recovery is uneven (1.00 at layer 8, 0.34-0.45 at 14 and 20,
-0.50 at layer 2), so the Gemma twin starts from a weaker replacement than GPT-2's.

## D5. Cross-layer transcoder format, Gemma-2-2B 426K (2026-11-13)

Read from `decoderesearch/circuit-tracer` (commit `8c35dc2`, 2026-10-17:
`transcoder/cross_layer_transcoder.py`, `replacement_model/replacement_model_transformerlens.py`,
`utils/tl_nnsight_mapping.py`, `graph.py`) and from the safetensors headers of
`mntss/clt-gemma-2-2b-426k` (HTTP range reads, nothing downloaded). Several of these differ from
what the extension plan assumed; the facts below are the ones to build on.

- **Repo**: ungated. 81 files, 33.1 GB: `W_enc_{i}.safetensors` (i = 0..25, 75.5 MB each),
  `W_dec_{i}.safetensors` (1.96 GB for i = 0 down to 75.5 MB for i = 25, 26.5 GB in all),
  `features/layer_{i}.bin` (≈4.6 GB, feature visualisations, not needed) and `config.yaml`
  (`model_name: google/gemma-2-2b`, `model_kind: cross_layer_transcoder`,
  `feature_input_hook: hook_resid_mid`, `feature_output_hook: hook_mlp_out`).
- **Tensors, all BF16**: `W_enc_i` [16384, 2304] (feature-major, the transpose of the Gemma Scope
  PLT layout), `b_enc_i` [16384], `b_dec_i` [2304] (stored in the *encoder* file), `W_dec_i`
  [16384, 26 − i, 2304]: feature f of layer i has one output vector for every layer l' = i..25,
  at index l' − i. 26 layers × 16384 = 425,984 features. No `threshold_i` and no `W_skip_i`.
- **Activation: ReLU, not JumpReLU.** `load_clt` picks JumpReLU only when `threshold_i` exists,
  and it does not here. So `acts = relu(resid_mid @ W_enc_iᵀ + b_enc_i)`.
- **Input: the raw residual `hook_resid_mid`** (the input of `pre_feedforward_layernorm`), with no
  norm in front of the encoder. The Gemma Scope PLTs read `ln2.hook_normalized` instead (D4).
  Our `twinlens/core/gemma2.py` already exposes `hook_resid_mid`.
- **Output: `hook_mlp_out`**, after `post_feedforward_layernorm`, as for the PLTs. Reconstruction:
  `mlp_out[l'] ≈ Σ_{i ≤ l'} Σ_f acts_i[f] · W_dec_i[f, l' − i] + b_dec_{l'}`. The plan's
  assumed shape holds. Since `ln2` and `ln2_post` sit wholly inside the replaced MLP, the only
  norms left on the twin's path are `ln1`, `ln1_post` and the final norm.
- **Size**: 28.5 GB to download (encoders + decoders, BF16); 57 GB if converted to F32. Decision:
  keep BF16 on disk, memory-map, convert only the rows read (active features) to F32. The full
  encoder (1.96 GB BF16) is read per layer for the clean trace.
- **BOS**: attribution zeroes all feature activations at position 0 (`zero_positions =
  slice(0, 1)`); Gemma prepends BOS, so the twin does the same for the CLT.
- **Intervention in the real model** (`feature_intervention`, `constrained_layers=None`, i.e.
  iterative patching): at layer i's `hook_mlp_out` it reads the feature's *current* activation
  (recomputed from the live residual), sets `Δ = value − current`, and adds
  `Δ · W_dec_i[f, l' − i]` to `hook_mlp_out[l']` for every l' ≥ i. All MLPs stay the real ones;
  later features are not clamped. This matches the plan's definition of `real`. One difference:
  the **default is `freeze_attention=True`**, which freezes `hook_pattern` (attention patterns)
  at their clean values; norms and MLPs still run live. With `constrained_layers` covering all
  layers it also freezes norm scales and the MLP outputs, which gives direct effects.
  Decision: `real` stays fully live, as for every existing number in the report, and the CLT
  sweep adds a second ground truth `real_frozen_attn` that reproduces circuit-tracer's default,
  so both comparisons can be reported. Fixed now, before any sweep.
- **Graph conventions** (needed for the parity check, plan 0.6): logit nodes use the *demeaned*
  unembedding column (`W_U[:, t] − mean_t W_U`), and edges are checked with the final softcap
  switched off (`zero_softcap`), so feature→logit edges are pre-softcap and demeaned. Pruning
  defaults: `node_threshold = 0.8`, `edge_threshold = 0.98`; targets: `max_n_logits = 10`,
  `desired_logit_prob = 0.95`; `max_feature_nodes = None`. circuit-tracer itself tests this CLT
  (`tests/test_attributions_gemma.py::test_gemma_2_2b_clt`, CUDA only).

## D6. One twin for per-layer and cross-layer transcoders (2026-11-13)

- **One code path.** A feature of source layer `i` has one decoder vector per output layer
  (`trace.dec[i]` is `[k, n_out, d_model]`; a PLT has `n_out = 1`, a CLT writes to every
  `l >= i`). The twin's output at layer `l` is the sum over the sources writing there, plus
  `b_dec` of layer `l` and its error term. With one source the sum is that single term, so every
  PLT number is unchanged: checked bit for bit against the previous code on the tiny Gemma for
  all levels, `real`, both transcoder hook choices, batched multi-layer edits, `feature_effects`
  and the reliability signals.
- **Sources upstream of the first edit** read an unperturbed input, so their clean contribution
  is used; each later source's activations are computed once per run at its own layer and reused
  by every output layer it writes to (`tests/test_clt_tiny.py` checks the two agree).
- **Edits** set a feature relative to its clean activation and add `Δ · W_dec[f → l]` at every
  output layer `l`, in the twin and in `real` alike. For a single edit this is circuit-tracer's
  iterative patching: the feature's own input is upstream of the edit, so clean = current.
- **`real_frozen_attn`**: `real` with attention patterns frozen at the clean run (D5).
- **Reliability signals and labels for a CLT**: `rel_edit_size` uses the norm of all of a
  feature's output vectors together; `feature_label` reads the sum of them. Both are the old
  values for a PLT.
- **BOS**: the CLT set sets `skip_first`, so position-0 activations are zero and the whole
  position-0 output sits in the error term, like Qwen's attention sink and like circuit-tracer.

## D7. CLT pilot: analysis and decision gate, fixed before the sweep (2026-11-13)

Written before any CLT sweep number was seen (the `--small` run is for timing only and is not
analysed for the decision). Script: `experiments/analyze_clt.py`, section `gemma2_clt` of
`summary.json`, seed 0, 1000 cluster-bootstrap resamples over prompts.

- **Sweep**: all 56 prompts, `--n-top 3 --n-random 3` (edit selection as for the PLT sweep:
  `sample_edits`, ablate and ×2), levels `direct`, `linear`, `linear_lnjac`, `linear_fulljac`,
  plus both ground truths `real` and `real_frozen_attn`. The nonlinear `replacement*` levels are
  left out: they need a full 426K-feature encode of every layer per run. AtP on the same edits
  (`atp_baseline.py --transcoders clt426k`), summed over every output layer of the feature.
- **Primary ground truth `real`** (everything live), as for every existing number; every block is
  repeated against `real_frozen_attn`, and the agreement of the two ground truths is reported.
- **Metrics**: Spearman ρ with the real Δlog p, sign agreement on edits with |real| > 0.05 nats,
  share within tolerance, share with error > 1 nat ("catastrophic"), clipped mean error; paired
  differences Fix B − linear and Fix B − AtP; Spearman per edited layer; the PLT twin's metrics on
  the same prompts.
- **Gate** (plan 0.9). Let `[lo, hi]` be the interval of Δρ = ρ(Fix B) − ρ(linear) on the CLT, and
  `g = ρ(CLT linear) − ρ(PLT Fix B)` with a joint bootstrap over prompts (`[g_lo, g_hi]`):
  - **A** (finding holds on CLTs): `lo > 0` and `g_hi < 0`;
  - **B** (CLTs fix it themselves): `lo ≤ 0` and `g_hi ≥ 0`;
  - **C** (mixed): anything else.
  The script prints the outcome; it is not revisited after seeing the numbers.

## D8. Feature-to-feature edges: definition and analysis, fixed before code (2026-11-15)

Plan phase 1. So far only feature → output effects were tested; a graph also asserts
"feature A moves feature B by w". This fixes what that claim means and how it is scored before
any edge number exists.

- **Edits**: exactly the edits of the output sweeps (`sample_edits`, seed = prompt id; GPT-2
  `--n-top 2 --n-random 2`, Gemma PLT and CLT `--n-top 3 --n-random 3`), so every edge row
  joins the output row of its edit. Edits in the last layer have no targets and are skipped.
- **Targets** of an edit at (l, p, f): features (l′, p′, f′) with l′ > l, p′ ≥ p, p′ > 0 (no
  BOS) and clean activation > 0. An edit changes `mlp_out[l]`, which no transcoder at layer ≤ l
  reads, hence l′ > l. Per edit, K = 10 targets with the largest |graph prediction| (the
  `linear` level below) and K = 10 drawn uniformly from the other targets (seeded), so that the
  test is not limited to what the graph itself picked (`selection` = top / random).
- **Quantity**: the target's pre-activation `pre = x · W_enc[f′] + b_enc[f′]`, where x is the
  transcoder input at (l′, p′) in the run. Clean value `pre0`, clean activation `act0 > 0`.
  - *Prediction of a twin level* (`linear`, `linear_lnjac`, `linear_fulljac`): the change of
    `pre` inside that level's run. The gates are frozen and every target is clean-active, so
    this is also the predicted change of the activation. For `linear` it is exactly the
    attribution graph's edge weight times Δa (the linear twin is the graph).
  - *Truth*: `pre` in the real model with the edit (`real`, everything live; and
    `real_frozen_attn`, circuit-tracer's default intervention), passed through the
    transcoder's own nonlinearity (ReLU or JumpReLU) to give `Δact_real = act_real − act0`.
    `Δpre_real` is kept as well, so that the error splits into a linearisation part
    (prediction − Δpre_real) and a gate part (Δpre_real − Δact_real, non-zero only when the
    target turns off).
- **Metrics** (script `experiments/analyze_edges.py`, block `edges_<model>` in `summary.json`,
  seed 0, 1000 cluster-bootstrap resamples over prompts):
  - primary: Spearman ρ between predicted and real Δact over all (edit, target) pairs, per
    level, with the paired difference Fix B − linear;
  - ρ of the relative change Δact / act0 (scale-free across features);
  - sign agreement on targets that really move (|Δact_real| > 0.1 · act0);
  - share of targets that turn off in the real model (gate errors), and the share of the
    squared error that is the gate part;
  - all of the above by selection (top / random) and by distance l′ − l.
- **Reading** (not a gate, the phase continues either way): the graph's internal edges are
  "trustworthy" to the degree their ρ matches the output ρ of the same level; Fix B "helps
  inside the graph" if the interval of its Δρ over linear is above zero.

## D9. External prompts and a contrast target, fixed before the sweep (2026-11-15)

Plan tasks 2.1 and 2.2. All numbers so far come from 56 prompts we wrote ourselves; the
reviewer's first question is whether they hold on prompts we did not choose. This fixes the
sets, the filter and the analysis before any external number exists.

- **Sets** (script `experiments/build_external_prompts.py`, every source pinned to a revision):
  - `ioi`: `mib-bench/ioi` test split (MIT), the MIB release of the Wang et al. (2023)
    templates. Answer = indirect object, contrast = subject.
  - `sva`: `nyu-mll/blimp` (CC BY 4.0), six subject-verb agreement paradigms
    (regular/irregular plural 1-2, distractor relational noun, distractor relative clause),
    pairs with `one_prefix_method`, cut before the single differing word. Answer = first token
    of the grammatical verb, contrast = first token of the ungrammatical one.
  - `factual`: `evandez/relations` (MIT), 13 LRE factual relations (Hernandez et al., 2024),
    first prompt template. Answer = first token of the object, contrast = first token of
    another object of the same relation (seeded).
  - `greater_than` (GPT-2 only): generated from the template of Hanna et al. (2023), seven
    nouns × YY ∈ 02..98; answer = the model's top-1 when it is a two-digit number above YY,
    contrast = YY − 1. Gemma's tokenizer splits numbers into digits, so the family does not
    exist there.
  - CounterFact was left out: its data licence could not be confirmed.
- **Filter**: answer and contrast are single (first) tokens and differ, and the model's top-1
  next token is the answer. Candidates are shuffled with seed 0 per family; the first N that
  pass are kept, separately per model (the sets differ between GPT-2 and Gemma). N = 100 per
  family on GPT-2 (≤ 400 prompts) and N = 60 on Gemma (≤ 180), set by CPU cost (Gemma PLT and
  CLT run ~0.6 s per edit, ~310 edits per prompt). If a family yields fewer, it is reported
  with what it has; the filter is not loosened afterwards.
- **Runs**: the output sweep unchanged (`fidelity_sweep.py --prompts external`, same edit
  selection, levels and seeds as §4.1, §4.9, §4.10) on GPT-2, Gemma PLT and Gemma CLT. The
  only addition is the second target `<level>_dld`: the change of logit(answer) −
  logit(contrast), next to the existing Δ log p of the top-1 (= answer). Existing columns and
  every number of the development set are unchanged.
- **Analysis** (`experiments/analyze_external.py`, block `external_<model>` in
  `summary.json`, seed 0, 1000 cluster bootstraps over prompts): the metrics of
  `analyze_clt.py` per level (ρ, sign agreement and within tolerance on big edits,
  catastrophic misses, mean error) and the paired Fix B − linear differences; for the second
  target, Spearman ρ and sign agreement (on edits with |real Δ| > 0.1 nat) of the predicted
  versus the real `dld`. Also per family.
- **Reading**: the 56 prompts are "development", the external sets are "held-out". The
  development claim "Fix B improves ρ over the graph" replicates on a model if the interval of
  the paired Δρ on the external set is above zero. A failed replication is reported with the
  same weight. The trust model is not refitted here (task 2.6).

## D10-0. Re-analysis of the existing sweeps, fixed before any number (2026-11-24)

Plan v2, phase 0. No new runs: only `fidelity*.parquet`, `fidelity_atp*.parquet` and `edges_*.parquet`
as committed. Script `experiments/analyze_reanalysis.py`, block `reanalysis` in `summary.json`, seed 0,
1000 cluster-bootstrap resamples over prompts. Models: `gpt2`, `qwen3`, `gemma2` (PLT), `gemma2_clt`.
Primary ground truth `real` everywhere; `real_frozen_attn` (circuit-tracer's default intervention:
attention patterns frozen, normalisation live) where it was recorded.

- **0.1 Disagreement as a flag.** On big edits (|real| > 0.05 nats), the label is "the graph
  (`linear`) is outside tolerance". Scores: `dis_full` = |linear − linear_fulljac|, `dis_ln` =
  |linear − linear_lnjac|, and the baseline `size` = |linear| (the graph's own prediction, AUROC 0.87
  on GPT-2, §4.6). AUROC of each, and the paired AUROC(dis_full) − AUROC(size).
  Reading: unfreezing has a use as a *diagnostic* on a model if AUROC(dis_full) ≥ 0.80 **and** the
  paired interval over `size` lies above zero. The decisive model is `gemma2_clt`.
- **0.2 Normalisation alone against circuit-tracer's intervention.** Paired Δρ of `linear_lnjac` −
  `linear`, `linear_fulljac` − `linear` and `linear_lnjac` − `linear_fulljac`, against
  `real_frozen_attn`: at the output on `gemma2_clt` (the only output sweep that recorded it), and on
  the edges of all three edge sweeps. Reading: a `freeze_layernorm`-only change is supported if the
  interval of `linear_lnjac` − `linear` lies above zero at the output and on the edges of `gemma2_clt`.
- **0.3 Where something happens.** Per model and level (`linear`, `linear_lnjac`, `linear_fulljac`,
  `atp` where present, and `zero` = predict no change): ρ, sign agreement, within tolerance and clipped
  mean error on big edits, split by edit selection (top / random). And **top-10 recall**: per prompt,
  on ablations only, the share of the 10 edits with the largest |prediction| that are among the 10 with
  the largest |real| effect, averaged over prompts; chance = 10 / (ablations in the prompt).
- **0.4 Depth, CLT against PLT** (Lange et al., 2026, argue that CLTs rewrite deep circuits as shallow
  ones). On Gemma-2-2B, same prompts: ρ of `linear` and `linear_fulljac` per edited-layer bin
  (0–5, 6–12, 13–19, 20–25), with the joint-bootstrap CLT − PLT difference per bin. Descriptive.
- **0.5 Multiple comparisons.** Bootstrap two-sided p-value p = min(1, 2·min(P*(Δ ≤ 0), P*(Δ ≥ 0)))
  (resolution 0.002) for every paired difference the report states as excluding zero: Fix B − graph
  (ρ, sign agreement, within tolerance on big edits, catastrophic) on the four models, and Fix B −
  attribution patching (same four metrics) on `gpt2`, `gemma2`, `gemma2_clt`: 28 tests, Holm at 0.05.
  A claim that does not survive is reworded in the report.
  *Note, 2026-11-24, after the run:* "states as excluding zero" was loose. Not all 28 had been
  stated so (e.g. Fix B − AtP within tolerance on GPT-2 was reported as indistinguishable). The
  family was run exactly as enumerated; only the rewording rule applies to the ones that had.
- Nothing here changes D10 (circuits, dose, AtP 2×2), which is fixed separately before its runs.

## D10. Pruned circuits, dose and frozen-gradient AtP, fixed before any number (2026-11-24)

Plan v2, phases 1–2. This answers the question left open on circuit-tracer PR #123: are circuits
pruned from graphs that keep the LayerNorm and attention Jacobians more faithful? Every graph and
intervention below goes through circuit-tracer itself. The branch is the PR's
`gradient-flow-options`, rebased onto upstream `82996f1`, with the commit recorded in the results.
The TwinLens engine is used only for the cross-check and for D10-C.

**Shared setup**
- Models: Gemma-2-2B with the 426K CLT (`mntss/clt-gemma-2-2b-426k`), which is primary, and with
  the Gemma Scope PLTs (circuit-tracer's `gemma` set).
- Prompts: the first 20 per family of the Gemma external sets of D9 (`ioi`, `sva`, `factual`),
  60 in total.
- Target: `attribution_targets=[answer token]`, so each graph attributes the quantity that is
  measured.
- Metric m: the demeaned answer logit (circuit-tracer's logit target). The secondary metric is
  logit(answer) − logit(contrast).
- Three graph variants per prompt, with otherwise identical arguments:
  - G1: today's graph (both frozen);
  - G2: `freeze_layernorm=False`;
  - G3: both `False`.
- Node budget: `max_feature_nodes=None` if the pilot shows that a G3 graph takes ≤ 30 min on the
  pilot server. Otherwise the pilot sets one value M ≥ 2000 for every variant.
- Candidate set C: the union of the feature nodes of G1–G3. A feature missing from a variant's
  graph gets influence 0 in that variant (this matters only when M is set).
- Ground truths, both in circuit-tracer's `feature_intervention` with no `constrained_layers`:
  - T1 (primary): `freeze_attention=False`;
  - T2: the default `freeze_attention=True`.
  Following the code, both keep LayerNorm live, and transcoders are recomputed downstream.
- Bootstrap: 95% intervals over prompts, seed 0, 1000 resamples.

**D10-A, circuits**
- Rankings of C:
  - R1, R2, R3: node influence (`compute_node_influence`, as `prune_graph` uses it) in G1, G2, G3;
  - R4: |attribution patching| on the real model (TwinLens `atp_baseline`, CLT summed over output
    layers);
  - R5: |activation × direct edge to the target| in G1;
  - R6: random, averaged over 5 seeds.
- Sizes: K ∈ {10, 30, 100, 300, 1000}, capped at |C|, plus the node set of the default
  `prune_graph(G, 0.8, 0.98)` of each variant.
- Interventions:
  - keep(K) sets every feature in C outside the top K to 0;
  - remove(K) sets the top K to 0.
  - Error nodes and embeddings are untouched.
- F_keep(K) = (m(keep K) − m(keep 0)) / (m(all) − m(keep 0)).
- F_remove(K) = (m(all) − m(remove K)) / (m(all) − m(keep 0)).
- A prompt with |m(all) − m(keep 0)| < 0.5 is excluded, and the count is reported.
- Score: the area under F over log10 K on the grid (trapezoid, normalised to [0, 1]).
- **Primary:** the paired Δ of the keep-area, R3 − R1, CLT, T1.
  - **positive:** lower bound > 0 and mean ≥ 0.03;
  - **negative:** upper bound < 0;
  - **null:** anything else.
- **Secondary:**
  - R2 − R1 under T2;
  - R3 − R4 and R3 − R5;
  - remove-area for the same pairs;
  - the same comparisons on the PLT;
  - nodes and edges kept by the default pruning of G1–G3.
- **PR #123:** positive → comment with the numbers. Null or negative → comment saying so and
  suggest closing.

**D10-B, dose**
- Edits: per prompt, the top 10 of R1 and 10 drawn at random from C (seeded).
- Each feature is set one at a time to s × its clean activation, s ∈ {−2, 0, 2, 5, 10}.
- Predictions:
  - Δa × the signed total effect of the feature on the target in each variant, from the
    graph's adjacency with per-unit edge weights (A_ts / a_s), through features only, with error
    nodes fixed;
  - Δa × attribution patching.
- Truth: T1, and T2 as secondary.
- Per s: ρ, sign agreement and within tolerance on |real| > 0.05, and the departure from the
  linear extrapolation of the true effect at s = 0 and s = 2.
- Descriptive, with no gate.

**D10-C, AtP with frozen gradients**
- Edits: the existing 56-prompt edits.
- AtP four ways: nothing detached (the existing value), LayerNorm scale detached, attention
  pattern detached, and both.
- Models: GPT-2 and Gemma-2-2B, with PLT and CLT features.
- Paired Δρ against the existing `real` truth.
- Reading: if "both detached" falls inside the interval of today's graph, the frozen-derivative
  effect holds without any transcoder.

**Cross-check (before the sweep):** on 3 prompts, the signed total effects from the G1 adjacency
must match the TwinLens `linear` level on the same features at r > 0.99. If they do not, the sweep
does not run until the difference is explained.

**Deviations** are written here, dated, before the analysis is run.

**Deviation, 2026-11-24 (before any D10 number).** The attribution-patching gradient of
`experiments/atp_baseline.py` was wrong: it detached every layer's MLP output, which cuts every
path from a layer through later MLPs. At layer 0 on an IOI prompt its gradient has cosine −0.02
with the real one. Found while testing `circuits_sweep.atp_grads`, which copied the pattern.
Both now add a zero leaf instead (`tests/test_atp.py`, `tests/test_ct.py`). Consequences:
- every attribution-patching number of the report (§4.8, §4.9, §4.10, §4.12, the abstract) is
  recomputed with the fixed gradient before it is used again, for GPT-2 locally and for Gemma
  PLT and CLT in the phase-2 server session;
- in D10-C, "nothing detached" is the recomputed value, not "the existing value";
- the comparison with attribution patching posted on circuit-tracer PR #123 must be corrected
  there once the recomputed numbers exist.

**Addition, 2026-11-24 (before any external number).** Attribution patching is also computed
on the D9 external edits (`atp_baseline.py --prompts external`, GPT-2, Gemma PLT and CLT;
nothing detached), so that "attribution patching predicts far better than the graph" is
tested on prompts we did not write. Reading as for D9: the claim replicates on a model if the
interval of the paired Δρ (AtP − graph today, and AtP − Fix B) on the external set lies above
zero.

**Implementation change, 2026-11-24 (before any D10 number).** Through `feature_intervention`,
one Gemma CLT prompt took about 110 minutes: about 450 single forward passes, with the vocab
unembedded at every position and, for T2, an extra clean pass per call. Interventions now run
through `twinlens/ct/fast.py`, a batched engine with the same semantics: live `encode_layer`
activations, Δ = value − live, and Δ · W_dec added at the feature-output hook. Only the last
position is unembedded, and the T2 patterns are cached once per prompt. `tests/test_ct.py`
checks that it equals `feature_intervention` to 1e-4 (PLT and CLT, T1 and T2). The design of
D10 is unchanged. The one CLT prompt run with the old path is discarded unread.

## D11. Does the context in which an effect is measured decide which circuit it selects? Fixed before any test number (2026-12-23)

**Question.** Scores rank the same pool of features and circuits are the top K. How much circuit loss comes from approximating
an effect (attribution patching against the exact effect), how much from the sign treatment, how much from the context in which
the exact effect is measured, and can a cheap score avoid the last part?

**Not claimed as new:** averaging effects over contexts, set-size effects, signed against magnitude (2610.04017), "better effects do not
give better circuits" (2403.17806, 2504.13151), integrated gradients on the joint path, selecting from noising and denoising together (2505.10039,
heads and MLP edges), effects from random subsets (2404.11534; 2610.21261 on SAE features), attribution patching checked against exact feature
effects (2403.19647), a pre-registered circuit study (2608.13754), an equivalence test of a circuit (2410.13032).

**Definitions** (as the frozen code computes them).
- m = logit of the answer token minus the mean logit of the vocabulary, last position. dld = logit of the answer minus logit of the prompt's own contrast
  token (ioi: the other name, sva: the other verb form, factual: another object). kl = KL(clean run || edited run) over the whole vocabulary, in nats.
- Candidates: the features (layer, position, id) that are active on the prompt; the engine computes effects on the
  real model: (gate - 1) x (live activation - off value) x decoder is added to the real MLP output, everything after it is recomputed, attention and norms
  too. So the part of the MLP the dictionary does not reconstruct is never removed and responds live.
- Donor: another prompt of the same family and split with another answer, the closest in tokens, ties by a seed from the prompt's name. The donor's embeddings
  are laid on this prompt's positions: first token to first token, the others counted from the end; a position without a partner keeps its own
  embedding. Off value = the activation in that run.
- Score of a feature = estimated change of m from switching it from off to on, others as the context says: all on (exact_clean), all off (exact_restore), their
  mean (exact_ends), a random half on (exact_on50: one random order of all features incl. background, its first half on; mean of 2 orders). A feature
  that is on in a context is measured by switching it off. atp_clean = gradient at all-on x (activation - off value); path20 = the same gradient
  averaged over 20 steps from all-off to all-on; graph_total = the signed total effect in the attribution graph, scaled by (activation - off) / activation.
- Pool: the union of the top 30 by value and the top 30 by size of every cheap score (not of the exact ones). Circuit: the first K of the pool by the score,
  largest first ("signed") or by size ("abs"), ties in pool order.

**Data.** Test split only: the D9 external prompts D10 did not use, 93 in all (ioi 40, sva 13, factual 40). Gemma-2-2B, 426K CLT = primary.
PLT = secondary, reported apart; equal K is not comparable across dictionaries, so CLT and PLT losses are never subtracted.

**Off state (baseline).** One primary baseline, the other reported apart:
- noise_all moves the answer, noise_clean_active does not -> primary = donor, all features (also donor-only ones) at donor values
- mlp_noise moves, noise_all does not -> the transcoder error is the gap: donor + error terms, or zero as primary with that limit stated
- mlp_noise does not move, corrupt_run does -> KL as the loss, or the denoise direction
- both noise_all and noise_clean_active move -> donor stays as it is
- not even corrupt_run moves the answer -> donors are too weak; zero is primary, no redesign of donors after seeing scores

DECIDED by the probe (22 Dec, 24 dev prompts): the first case. KL share of the donor run: noise_all .71 factual, .42 ioi, .91 sva;
noise_clean_active .22, .14, .57. Primary = `resample`: all features of either run at the donor run's values; zero is reported apart.
Features active only in the donor run are background: no score ranks them, they are not in the pool, the sample or a circuit's count. They
follow the rest: off in the empty circuit, in keep and at the path's start; on (free, 0 in the clean run) in clean and remove; random in
random contexts, as in the probe. The background costs a keep circuit something: `reach` = every ranked candidate on, background off (no floor of the
loss: a smaller circuit can come closer to the clean run); |reach_m - full_m| /
gap is reported per family beside the losses. noise_all by length of the donor: KL share .83 equal, .33 unequal; reported split.

**What the probe says about the question (Q1, 3 dev prompts, written before any number of the new dev pilot).** With donors an interior
context ranks features as a fit of the two ends does (13 of 15 cells on m read "ends", 2 unreadable, none "beyond"); with zero the interior
draws mostly disagree with each other. So we do NOT expect interior contexts to add anything, and do not claim "context" as a new effect:
noising against denoising is known. C below stays the primary contrast, now with the expected answer "no difference worth having": two
exact sweeps at the ends make the interior ones unnecessary for picking circuits. If C comes out as "matters", that is the surprise and is
reported as such. No density is dropped after dev numbers.
UPDATE 23 Dec, after both dev runs of the final sweep (5 prompts each, the rest have no gap; no evidence, but it changes what we expect). C on donors: CLT -.001,
+.112 on keep and -.114 on remove; PLT -.081, -.074 and -.087 (the ends better). Zero baseline: CLT +.013, PLT -.051. So we now expect that the ends are
at least as good as the interior on average, that keep and remove may disagree on CLT, that the end matched to the use beats the interior (9, 10)
and that it beats the other end (11). The sentence above is kept as it was written.

**Loss.** keep = |m(S on, rest off) - m(clean)| / gap, remove = |m(S off, rest on) - m(none)| / gap, gap = m(clean) - m(none),
each capped at 1 (no better than the empty circuit; on D10 20% of keep losses at K = 10 are above 1 and would carry the mean).
Prompts with gap < 0.5 are left out and counted by family, those with gap <= -0.5 apart: signed scores look for features that support
the answer, and a donor that raises it is no corruption. (Probe, 24 dev prompts, noise_all: 1 small, 0 reversed. So there is no KL fallback.)
L(score) per prompt = mean of keep and remove over K = 10, 20, 30. K stops at `nominate` = 30: beyond it a circuit is
filled with features other scores nominated. K = 3, 5, 50, 100 and keep / remove apart are reported, not tested.

**Scores compared,** all signed: atp_clean, exact_clean, exact_ends, path20, exact_on<P>.
P = 50, the density farthest from both ends. If two draws agree below .5 there (Spearman, mean over the 6 prompts of the new dev pilot, CLT,
resample, on m), take on10 or on90, the one that agrees more; if neither reaches .5, C is UNREADABLE with these draws: it gets no verdict
and is reported so, not as a null. on1 and on99 are never taken: they are the ends. The same P holds for every other run.
RESULT (22 Dec 16:50): P = 50. Agreement of the two draws: factual-00 .47812, factual-01 .64320, ioi-00 .67661, ioi-01 .40947, sva-00 .69968,
sva-01 .09817, mean .50088, so just above the limit; on10 .709, on90 .820. It passes through sva-00, the prompt with a small gap (.461 without
it); the rule, written before, takes all 6. The picks of two draws are noisy; contrast 6 is there for that.
Details of the rule (22 Dec ~12:00, before any number of the new dev pilot was read): the mean runs over all 6 prompts whatever their gap;
a prompt where a draw is constant has no ranking and counts as agreement 0; an exact tie of on10 and on90 goes to on10.

**Primary contrast (one).** C = L(exact_ends) - L(exact_on<P>): does an interior context select better circuits than what the two ends
together know? Above 0 = yes. (exact_clean against exact_on<P> is not primary: the plain mean of two ends could already win it.)

**What C can and cannot say.** It asks whether a two-draw interior estimator picks better circuits than the equal-weight mean of the two
end sweeps, by an amount that matters. It does not test whether the interior holds any other information; "no difference worth having" is
said of this loss only.

**Is the loss sensitive? (rules set before the new dev pilot, reported for it and for the test run)**
- Positive control: L(random) - L(exact_ends) must read "matters" by the verdict rule below, uncorrected. If not, no equivalence verdict is
  given for any contrast. (random has no sign to use: its one ranking of the pool is stored under `abs`.)
- Of the paired cells of C (prompt x keep / remove x K), the share where both raw losses are >= 1. Above one half: no equivalence verdict.
  The same share is computed for each secondary contrast on its own cells and withholds that contrast's equivalence only.
  Both gates are judged on the resampling of prompts, for each dictionary and baseline apart, and hold for the template table too.
- Reported beside C: C from keep alone, from remove alone and uncapped; the share of raw losses >= 1 by score, K, kind and family;
  R = |reach_m - full_m| / gap by family; keep relative to reach, min(1, |m(S) - reach| / |reach - none|), where |reach - none| >= 0.5,
  against the usual keep on the same prompts. The loss relative to clean stays primary whatever these show.

**Secondary contrasts,** Holm-corrected as one family, in this order in the text:
1. context, the usual form: L(exact_clean) - L(exact_ends)
2. approximation: L(atp_clean) - L(exact_clean)
3. sign: L(exact_clean, abs) - L(exact_clean, signed)
4. cheap estimator: L(path20) - L(exact_ends), above 0 = the exact sweeps buy something. (exact_ends is named now, not picked on dev.)
5. graph: L(atp_clean) - L(graph_total), both signed, above 0 = the attribution graph picks the better circuit. This is the observation the
   project began from; on D10's dev prompts the (unsigned) graph won, so the direction is not a surprise and we say so. The unsigned
   graph_influence is reported beside it, not tested. Reported with it: Spearman of both scores with `exact_clean`, in the pool and in the sample.
6. more draws: L(exact_ends) - L(exact_on<P>x8), the mean of 8 draws at P in place of 2 (donor baseline only). C compares equal-sized
   budgets; this asks whether 4 times the interior budget changes the answer. Decided 22 Dec 14:50, whatever the dev pilot shows, before any
   loss of it was read. The first two of the 8 are the two draws of C. If P is unreadable, 6 is not run and C gets no verdict.
(5 and 6 were added on 22 Dec after a critical review of the design.)

7. C on keep alone and 8. C on remove alone (mean over K = 10, 20, 30). ADDED 22 Dec ~17:10 AFTER the losses of the CLT dev pilot were read, and because
   of them, before any test number: on 5 dev prompts C was -.001 but +.112 on keep and -.114 on remove, a null made of two halves that cancel.
9. matched end on keep: L_keep(exact_restore) - L_keep(exact_on<P>), and 10. matched end on remove: L_remove(exact_clean) - L_remove(exact_on<P>). Each half
   of the loss with the end whose background it is measured in: 7 and 8 compare P with the mean of both ends, which leaves open whether P beats the right
   end. Below 0 = an exact sweep in the context of the use picks better than an interior mixture. A prompt without exact_restore circuits is left
   out of all contrasts.
11. matching itself: mean of L_keep(exact_clean) - L_keep(exact_restore) and L_remove(exact_restore) - L_remove(exact_clean). Above 0 = the end that fits the use
   picks better than the other end. 9 and 10 cannot say this: both ends could beat the interior by the same amount on both uses. A verdict on 11 is about
   the average of the two uses. We say that matching helps BOTH uses only if 11 "matters" and each half has a 95% interval above 0 (uncorrected, and said so);
   both halves are printed.
   7 to 10 were ADDED on 22 and 23 Dec, 11 on 23 Dec after a critical review asked for it; its first dev value (PLT, 5 prompts: +.23) was seen while the code was
   written, after the decision to add it and before this text.
   9 and 10 ADDED 23 Dec, after the CLT dev losses were read, including the median losses by kind of exact_restore and exact_clean, where the matched end was
   the best or among the best: a dev-driven hypothesis with a known direction, not a blind one. Before any test number.
The matched end against the mean of both ends is printed for keep and for remove with an interval, not tested.
Holm is over eleven (ten without 6). Only these eleven rows and C carry verdicts; the positive control is a gate (it passes or not), no finding. Every other number, also C on keep and on remove in the table of other losses with
its uncorrected interval, is descriptive.

**A pooled null and its parts** (rule of 23 Dec, after the dev losses, before any test number). A pooled null can hide parts that differ. Each contrast is
split into five parts: the three families, keep, remove (7 to 10: the families only). Each part gets p_zero from the bootstrap of prompts, Holm over
the parts of that contrast; a family with fewer than 8 prompts left cannot raise a flag (p = 1), since a bootstrap of a few prompts of one sign always
gives the smallest p there is. If a part has a corrected p below .05 and a mean of at least the margin in size, "no difference worth having" becomes
"equal when pooled, a part is flagged". The flag is a caution: it can only weaken an equivalence, and shows neither that the parts differ from each other nor that the
part is not equivalent. No flag does not prove the parts equal. All parts are printed. The rule holds for C and every secondary contrast.

**Order of the rules** for each contrast: (1) the verdict from the p values; (2) an equivalence is withheld if the positive control fails (then for all contrasts of
that dictionary and baseline) or if that contrast's own losses are saturated; (3) an equivalence that is left is weakened by a flag. Differences are touched by
neither. The control is judged on prompts by step 1 alone; flags come from prompts and hold for the template table too.
"general" is read only for "matters" and "opposite".

**Unit and interval.** The prompt. Mean over prompts of the paired difference; bootstrap of whole prompts, stratified by family, 10,000
resamples, seed 0. 95% interval for a difference, 90% for equivalence (two one-sided tests at 5%). Templates (sva, factual) resampled
as clusters as a robustness check, each family keeping its share of the prompts in every resample. The test split has only 4 sva and 6 factual
templates, so those intervals are rough; the number of templates, the largest one and the reuse of donors are printed by family.

Donors: a prompt can be the donor of others and several can share one, so prompts are not fully independent. The inference is for these prompts with these donors.
Printed: donors per family, the most used one, and the intervals of all contrasts with prompts that share a donor resampled together. If C's interval
excludes 0 on prompts and not on donors, or the other way round, the text says so next to the verdict.

**Verdict, with margin 0.05** (losses run 0 to 1). The margin is set by meaning and precision, not by our effects: on D10 (60 dev prompts, CLT) the
paired difference of two scores has SD .13-.21, so 93 prompts give a 90% half-width of about .02-.04.
Read in this order, so the cases exclude each other (set before any probe or new dev number):
- **no difference worth having:** p_same < .05, i.e. the 90% interval is inside (-0.05, 0.05), also when 0 is outside the interval
- **matters:** p_zero < .05, i.e. the 95% interval excludes 0, and mean >= 0.05
- **opposite:** the same with mean <= -0.05
- **undecided:** anything else, said in these words
The words mean only this: "matters" = a nonzero effect whose estimate is at least the margin, not a proven effect above the margin. The p
rule decides; the intervals (percentile bootstrap) agree with it up to rounding.
With B = 10,000 resampled means b: tail(X) = (count of b with X + 1) / (B + 1); p_zero = min(1, 2 min(tail(b <= 0), tail(b >= 0)));
p_same = max(tail(b <= -0.05), tail(b >= 0.05)). Intervals: percentiles of b, linear interpolation.
Primary: uncorrected. Secondary: Holm over the eleven p_zero, and apart from that over the eleven p_same (ten where 6 does not exist: the zero
baseline; the size is printed); their printed intervals are uncorrected
and the verdict follows the corrected p.
**Missing circuits.** A prompt that lacks any cell (score, keep / remove, K = 10, 20, 30) of any contrast, e.g. a pool under 30, is left out of
ALL contrasts and named; nothing is averaged over what is there. Every prompt of the approved run gets one status: missing output or failed, not finite
(an endpoint), reversed gap, small gap, missing circuit, not finite (a needed cell), included, in this order. On the test split a missing output stops the analysis: it is for finished runs only.
A result that "matters" counts as general only if its sign is the same in all three families, all present. For equivalence the family
means and intervals are printed, and only the pooled equivalence is claimed. Inference is conditional on the donors drawn.

**Power, normal approximation** (planted, not from our effects). Chance to claim equivalence with 93 prompts, true difference 0 / .02:
- C, uncorrected: SD .13: .96 / .72; SD .15: .88 / .61; SD .18: .70 / .47; SD .21: .49 / .34
- a secondary contrast at the strictest Holm step of eleven: SD .13: .73 / .35; SD .15: .46 / .22; SD .18: .06 / .03; SD .21: 0 / 0
The table leaves out prompts without a gap, the gates and the rule on parts, all of which lower these chances. The halves have a larger SD (.27-.38 for 8 on dev), so equivalence is practically out of
reach for 7 to 10: they can find a difference, not exclude one.
So "undecided" is a live outcome of C, and the margin does not move for it.
(Corrected 23 Dec: the first version of this table had the two columns mislabelled.)

**Diagnostics, reported and never tested:**
- top-K overlap (K = 10, 20, 30) of exact_ends with exact_on<P>, with exact_on<P>x8, and of single draws with each other: similar losses from
  different sets is another finding than the same sets. Draw-to-draw overlap says how noisy the picks are; a Spearman of .5 does not.
- coverage of the pool: in the 200-feature sample, the share of features outside the pool whose exact_clean is above the pool's K-th value.
  Pooled over prompts, with the number of candidates per prompt it stands for. Possible for exact_clean only: the sample has no effect at the other contexts. All claims are conditional on the pool.
- C uncapped with its interval, and C from keep and from remove apart, next to C (already in the list above): capping and cancelling can hide.

**Readability.** ceiling = sqrt(mean over prompts of the agreement of two draws). Rank agreements are read against it, never against 1.
Over the prompts with a gap; a constant draw counts as agreement 0; no ceiling when the mean agreement is not above 0.

**Acceptance of the new endpoint** (fixed before the run): dev ioi-00, resample: full_m 27.92, none 25.22 / dld 2.36 / kl .91, each +-0.02
(= the probe's noise_all); zero scores and circuits, and resample exact_clean / atp_clean on shared features, equal to the run of 22 Dec up to
rank ties; the output folder's fingerprint equals the local one.

**Stops.** First prompt: Gates against Intervener, as in the code. No score, density or K is added after the test run. "Undecided" is never
written as equivalence.

**Environment.** Checkpoints and library versions are named in the json. The sweep refuses other checkpoints; the analysis refuses shards that differ
from each other or from the json in either. Each dictionary runs with a model cache of its own. (The CLT dev run lists `gpt2` too: the unit
tests had put that tokenizer in the server's cache; the sweep never loads it, so it is not in the json.)

**PLT size** (rule written 22 Dec 14:39, before any PLT time or number of this design). h = 93 x the mean over the three families, weighted 40 / 13 / 40,
of the measured time per PLT dev prompt, on the server type of the full run. h <= 100 hours: all 93 prompts. Else the largest m of 12 with
h x m / 12 <= 100, and the run is the shards 0..m-1 of 12 (each takes every 12th prompt, so the families stay mixed); m is written in the json
as "shards". Only time decides m, never a loss. With m < 12 the PLT table says how many prompts it has. CLT always runs all 12.
RESULT (22 Dec 23:30, from times only): ioi 4709 and 3919 s, sva 2610 and 2467, factual 3510 and 2829 on ccx33: h = 92.3 <= 100, so m = 12, all 93 prompts.

**One headline.** CLT, donor baseline, prompts resampled, is the result; its verdicts are the ones in the abstract. The other tables (PLT, zero baseline,
templates) are printed whole next to it. A verdict is called general over dictionaries only if PLT on donors gives the same word; if a table gives another
word (two "undecided" are no agreement), the text says "the verdicts differ" and gives both, and never explains the difference away. ioi has no templates (every prompt is its own cluster).

**Views without verdicts,** fixed now, on D11's prompts, for C, 9, 10 and 11, with uncorrected 95% intervals: the same loss on dld (prompts with dld(clean) - dld(none)
>= .5) and on kl (kl(none) - kl(clean) >= .1 nat), each beside m on the very same prompts; each K of 3, 5, 10, 20, 30, 50, 100 alone; on10 and on90 in place
of P. A view that cannot be computed is printed as not available. Measure flag: C under dld or kl has the other sign than C under m on the same
prompts, and its interval excludes 0. The script prints the flag; if it is up, the abstract says that the sign of the result depends on the measure.

**Prompts that cannot be run.** Only an error of the computation on that prompt counts (out of memory, a numerical check, not finite values that stop the code).
A lost server, a broken transfer or a full disk is no attempt: the prompt is run again. A failing prompt is tried three times with the same settings, the last
alone on a newly made server of the same type. If it still fails, it is listed in D11b before the analysis is run, with the error and the dates of the three
attempts, their logs are kept, and it counts as failed for both baselines. The other prompts of its shard are still run. More than 5 failed prompts of a
dictionary: no verdict for it.

**No early look.** The analysis prints nothing about results until every prompt of that dictionary is there, in both baselines and all three files with
the rows their own counts promise, or is listed in D11b. Each dictionary is opened when it is complete. It refuses results made under another D11 or other
sweep code than the stamp's; the start script refuses to continue such a folder, or one with cut files.

**Deviations** are written, dated, in a section "D11b" of this file, outside the hash of D11, before the analysis is run. A bug found in the analysis file is
fixed only with an entry there: the old stamp, the old file and its output are kept, a new stamp is made with the same hashes of D11 and of the sweep, both
outputs are reported and the analysis prints that its file changed.

**History of this text.** 22 Dec 10:00 draft; then the probe (24 dev prompts) and Q1, Q2 decided; 14:50 contrasts 5 and 6; 16:50 P = 50 from the agreement of draws,
CLT dev pilot; its losses read; 17:10 contrasts 7 and 8; 23 Dec: PLT dev run read, rule on parts, 9 and 10, two critical reviews, 11 and the present
form of the rules. All dev verdicts come from 5 prompts and only show that the code runs.

```json
{"settings": {"more_draws": 8, "more_at": "on50", "nominate": 30, "densities": [0.01, 0.1, 0.5], "draws": 2, "greedy": 0, "baselines": ["zero", "resample"], "sample": 200,
 "max_nodes": null, "per_family": 100}, "analysis": {"primary": "resample", "where": "on50", "boot": 10000},
 "shards": {"gemma2_clt": 12, "gemma2_plt": 12},
 "revisions": {"gemma2_clt": {"mntss/clt-gemma-2-2b-426k": "b1e9ab376d07c90d780bf20b5fb1a0c89bd0f5e7", "unsloth/gemma-2-2b": "25319945f7fd83b8b903e12081777b7eef2ba993"}, "gemma2_plt": {"mwhanna/gemma-scope-transcoders": "3412e19be8f72d47f8683cb92028a46513222b2b", "unsloth/gemma-2-2b": "25319945f7fd83b8b903e12081777b7eef2ba993"}},
 "libs": {"torch": "2.9.1+cpu", "circuit-tracer": "0.5.5", "transformer-lens": "3.9.0", "transformers": "5.27.1", "numpy": "2.5.5"}}
```

## D11b. After the lock

**26 December 2026, other machines.** The two rented servers were stopped on 26 December, 00:09 UTC, to save money: 53 of 93 prompts of the CLT run and
47 of 93 of the PLT run were done. No loss of the test split had been read, by a person or by the analysis. The missing prompts run on free compute (Kaggle
CPU notebooks, or Modal within its free monthly credit), with the same sweep code, settings, seeds, model revisions and library versions. The prompt that was
running at the stop is computed again from the start. A new kind of machine is used only after it has computed one finished prompt of each dictionary again
and every score and loss equals the saved one within 1e-4 of the column's largest value (at least 1); that comparison prints gaps only, and the saved
result is the one that stays. Prompts run alone or in other shards than the twelve; this changes no number, because each prompt has its own seeds.

**1 January 2027, the machine check and K = 100.** Written after the check of 26 December and before any missing prompt is computed on another machine.
Kaggle computed one finished PLT prompt again (sva-28). Scores and sample passed the rule above. Of its 1036 circuit rows, 21 did not, by up to 1.24 in m,
1.05 in dld and .37 in kl, and the top token changed in 2; so the check failed as it was written. All 21 rows are K = 100. The pools of this prompt have 137 and
143 features, and around rank 100 scores are equal or nearly equal, so rounding differences of about 2e-5 in the scores change which features are
in the circuit. Every other row, all 888 with K <= 50 included, is within 7e-5 in m, dld and kl and has the same top token. Only gaps were looked at, no loss of the test split.
From here on a machine is judged on the scores, the sample and the circuits with K <= 50, with the same tolerance, and both
runs must hold the same rows (running times are not compared); the gaps at K = 100 are printed and
reported in the paper, with the fact that this rule was changed after the gaps were seen. By this rule Kaggle passes for PLT, and the 46 missing PLT
prompts run there. CLT did not fit in Kaggle's memory (stopped before any computation), so no CLT prompt runs there; each dictionary needs its own check on the
machine that runs it. The contrasts use K = 10, 20 and 30 and do not change. K = 100 enters only the view of each K alone, where PLT now mixes two
kinds of machine, and the paper says so. One prompt was compared, so ties at a smaller K on another prompt are not excluded. Nothing else of D11 changes.

**2 January 2027, CLT on Modal, and PLT is opened first.** Written before any loss of the test split was read. Modal computed one finished CLT prompt
again (sva-28) on 1 January, before the missing ones: scores, sample and every circuit row, the 148 with K = 100 included, are within the tolerance. By the rule
above Modal passes for CLT, and the 40 missing CLT prompts run there. 36 of them are done; four (indices 81, 83, 90 and 91) wait for the free credit of
February, for cost only: none of them was started, so this is no failed attempt. They will run with the sweep code of commit 69b27cc, like the others.
The PLT run is opened when its 93 prompts are there, as D11 says for each dictionary, so before the last four CLT prompts are computed. Nothing in D11, the sweep
or the analysis is changed after that because of what PLT shows, and CLT is not opened before it is complete.
