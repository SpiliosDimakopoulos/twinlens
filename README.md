# TwinLens

[![ci](https://github.com/SpiliosDimakopoulos/twinlens/actions/workflows/ci.yml/badge.svg)](https://github.com/SpiliosDimakopoulos/twinlens/actions/workflows/ci.yml) [![live demo](https://img.shields.io/badge/live%20demo-open-2a78d6)](https://spiliosdimakopoulos.github.io/twinlens/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23437556.svg)](https://doi.org/10.5281/zenodo.23437556) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SpiliosDimakopoulos/twinlens/blob/main/notebooks/audit_your_prompt.ipynb)

**Does your attribution graph tell the truth under intervention, and at what edit size does it
stop?** An attribution graph explains a prediction with arrows: "this internal feature pushes the
answer up by this much". TwinLens tests what the graph predicts for each feature's effect on the
output with real interventions: it switches the feature off (or amplifies it) in the real model
and compares the predicted change in the answer with the measured one.

Three results, from 8,064 edits (ablate or amplify ×2) on GPT-2 small, and 17,472 (per-layer
transcoders) and 17,466 (cross-layer transcoder) on Gemma-2-2B:

1. **A plain gradient through the real model beats every graph we tested.** Attribution
   patching (one backward pass per prompt and answer) ranks the edits at Spearman ρ 0.95 on GPT-2, 0.96 on Gemma-2-2B with per-layer
   transcoders and 0.94 with the cross-layer transcoder circuit-tracer uses. Today's graphs reach
   0.20–0.27, and the best linear graph we could build 0.36–0.53.
2. **Better predictions of single-feature effects did not give better circuits.** In a
   pre-registered test through circuit-tracer (Gemma-2-2B, 60 held-out prompts), circuits ranked
   by influence in the more accurate graph kept slightly *less* of the model's behaviour
   (keep-area −0.033 [−0.053, −0.012]). Per-feature accuracy and circuit faithfulness are
   different questions; each needs its own check.
3. **The transcoder is a bottleneck too.** Hold LayerNorm and attention fixed but keep the real
   MLPs, and the gradient falls to ρ 0.52–0.53 on every model: still far above today's graphs,
   which also swap the MLPs for transcoders. Frozen derivatives and the transcoder replacement
   both cost a large share of the accuracy (how much each depends on which is removed first),
   so a graph cannot be validated by looking at the graph alone.

So the useful question is not "is this graph right?" but "which of its claims survive a real
intervention?". TwinLens answers it for GPT-2 prompts (`twinlens audit`) and for
[circuit-tracer](https://github.com/decoderesearch/circuit-tracer) graphs (`twinlens audit-graph`).

![IOI: the attribution graph predicts the edit lowers log p(Mary) by 8.1; GPT-2 actually raises it by 0.23; the graph with the fix predicts +0.32](https://raw.githubusercontent.com/SpiliosDimakopoulos/twinlens/main/docs/screenshots/hero.png)

*In the IOI prompt above, today's attribution graph predicts that switching off one feature
lowers log p("Mary") by 8.1 nats. GPT-2 actually raises it by 0.23. The same linear
graph with the two frozen derivatives restored (the diagnosis below) predicts +0.32.*

## Try it

**In the browser:** the [live demo](https://spiliosdimakopoulos.github.io/twinlens/) runs on
precomputed GPT-2 runs. Click a dot in the graph and compare each prediction with what GPT-2 did.

**On your own prompt, in Colab:** [`notebooks/audit_your_prompt.ipynb`](https://colab.research.google.com/github/SpiliosDimakopoulos/twinlens/blob/main/notebooks/audit_your_prompt.ipynb)
(free CPU runtime, about five minutes including downloads).

**From a terminal:**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB
pip install "twinlens @ git+https://github.com/SpiliosDimakopoulos/twinlens"
twinlens audit "When Mary and John went to the store, John gave a drink to"
```

The first run downloads GPT-2 small (0.5 GB) and its 12 transcoders (1.8 GB) from the Hugging
Face Hub into `~/.cache/twinlens` (set `TWINLENS_CACHE` to move it). `twinlens audit` checks the
strongest arrows of the graph and prints one row per arrow:

```
layer word         feature    graph    fixed    GPT-2  graph verdict   fixed verdict   trust
    0  Mary           5545   -8.117   +0.318   +0.228  WRONG SIGN      ok                 7%
   10  to            13585   +0.014   +0.031   +0.032  understated     ok                98%
    7  Mary          12771   -0.186   +0.032   +0.034  WRONG SIGN      ok                81%
  ...
Today's graph is off on 3 of 8 edges; with the fix, 0 of 8.
```

- **graph**: today's attribution graph (LayerNorm and attention frozen);
- **fixed**: the same linear graph with the LayerNorm and attention derivatives kept;
- **GPT-2**: the real model with the edit applied;
- numbers are the change in log-probability of GPT-2's answer (−1 ≈ 2.7× less likely);
- **trust** estimates, from the unedited run only, how likely the graph's number is to be close.
  It was fitted on ablations and ×2 edits of this study's prompts; treat it as a warning light,
  not a probability you can bank on.

Add `--json` for machine-readable output and `--top 20` for more arrows.

**On a circuit-tracer graph:**

```bash
pip install "twinlens[ct] @ git+https://github.com/SpiliosDimakopoulos/twinlens"
twinlens audit-graph "The Colosseum is located in the city of"
```

It builds the graph with circuit-tracer (by default Gemma-2-2B and its cross-layer transcoder, a
large download that needs far more memory than GPT-2), compares every feature's predicted effect
with attribution patching, then ablates the top features for real and marks the ones whose sign the
graph gets wrong. `--model` and `--transcoders` choose another pair.

## Results

From 8,064 edits on GPT-2 small (56 prompts, 8 task families), with replications on Qwen3-0.6B
and Gemma-2-2B. Full write-up: [report](https://spiliosdimakopoulos.github.io/twinlens/report/)
([PDF](https://github.com/SpiliosDimakopoulos/twinlens/blob/main/docs/TwinLens_report.pdf)).

| GPT-2 small | today's graph | diagnosis graph (Fix B) | gradient through real GPT-2 |
|---|---|---|---|
| rank agreement with the real effect (Spearman ρ) | 0.20 | 0.53 | **0.95** |
| right direction, on edits that move the answer | 67% | 86% | 96% |
| badly wrong (off by more than 1 nat) | 2.2% | 0.05% | 0.0% |

> **Correction (24 Nov 2026):** earlier versions gave 0.38 for the gradient through the real
> model, from a script that cut every path through later MLPs. The corrected gradient predicts
> far better than any graph. See the note at the top of the report.

- **Attribution patching on three configurations.** ρ 0.95 (GPT-2), 0.96 (Gemma-2-2B, Gemma
  Scope transcoders), 0.94 (Gemma-2-2B, the cross-layer transcoder circuit-tracer uses), against
  0.20–0.27 for today's graph. On average it names 82–85% of a prompt's ten most important
  edited features, against 40–57% for the graph. Report §4.8–4.10, §4.12.
- **Circuits (pre-registered, DECISIONS.md D10).** On Gemma-2-2B with 60 held-out prompts,
  circuits pruned from graphs that keep the two derivatives are slightly *less* faithful than
  today's, and larger: keep-area R3 − R1 is −0.033 [−0.053, −0.012] with the cross-layer
  transcoder and −0.049 [−0.086, −0.015] with the per-layer transcoders. Report §4.13.
- **Where it breaks: large edits.** Every predictor here (graph, Fix B, attribution patching)
  is linear in the edit size, and the
  real effects are not. On the cross-layer transcoder, attribution patching falls from ρ 0.83
  at twice a feature's clean activation to 0.35 at ten times it, and today's graph ranks
  steering edits (×2 and up) in the wrong direction (report §4.13, dose). Large edits are where
  steering happens, and no cheap predictor we tested stays above ρ 0.35 at ×10.
- **Small effects.** Most GPT-2 edits move the answer very little (9% by more than
  0.05 nats), so rank and sign are the robust results.

### Diagnosis: why the graph fails

- **Two frozen derivatives.** Frozen LayerNorm causes most of the graph's error (88% of the
  clipped mean error when LayerNorm is unfrozen first; 70–96% depending on the clip) and nearly
  all large misses, almost all of them for edits in the first three layers. Frozen attention
  causes most of the remaining ranking error (ρ 0.31 → 0.52 once LayerNorm is live).
- **Fix B.** Keeping the LayerNorm and attention-softmax Jacobians gives a graph that is still
  linear and matches the nonlinear twin (ρ 0.20 → 0.53 on GPT-2; Δρ +0.12 [0.05, 0.20] on
  Qwen3-0.6B; 0.21 → 0.36 on Gemma-2-2B, Δρ +0.15 [0.12, 0.18]). It removes only the frozen
  derivatives; the transcoder error stays, which is why the real-model gradient still wins.
- **Spotting bad predictions.** The size of the graph's own prediction flags failures with
  AUROC 0.87 on edits that move the answer; disagreement between today's graph and Fix B,
  0.95. A nine-signal logistic "trust model" reaches 0.84.
- **Upstream.** Fix B was proposed to the open-source
  [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) library as opt-in flags
  ([PR #123](https://github.com/decoderesearch/circuit-tracer/pull/123)). After the negative
  D10 result the PR was closed without merging on 2 Dec 2026.

<p>
  <img src="https://raw.githubusercontent.com/SpiliosDimakopoulos/twinlens/main/experiments/figures/F5_fix.png" width="100%" alt="Keeping two derivatives makes the linear graph as faithful as the nonlinear twin">
</p>

## Limitations

- Three small models (GPT-2 small; Qwen3-0.6B, upper 18 layers only; Gemma-2-2B) and per-layer
  transcoders.
  Cross-layer transcoders (used by the current circuit-tracing work) are tested on Gemma-2-2B
  only, without the nonlinear replacement twin.
- 56 short prompts written by the author; one prediction target per prompt.
- Feature-to-feature edges are tested for single edits only, and pruned circuits only on
  Gemma-2-2B with 60 prompts (report §4.11, §4.13).
- Most edits change the answer very little; the rank and sign results are the robust ones.

Details and the remaining caveats are in §5 of the [report](https://spiliosdimakopoulos.github.io/twinlens/report/).

## How it works

GPT-2 runs on a ~250-line PyTorch implementation with hook points
([`twinlens/core/gpt2.py`](https://github.com/SpiliosDimakopoulos/twinlens/blob/main/twinlens/core/gpt2.py)); its logits match Hugging Face to 7×10⁻⁵.
Before measuring anything new it reproduces known GPT-2 circuits (induction heads, the IOI name
movers, the sites of factual recall), each pinned as a test. MLPs are replaced by the
transcoders of Dunefsky, Chlenski & Nanda (2024) plus a fixed error term, and five twin levels
switch one part of the real model back on at a time, so every gap is attributed to its source.

Weights and transcoders are memory-mapped, so the whole system runs in 0.82 GB of RAM on a
laptop CPU ([`DECISIONS.md`](https://github.com/SpiliosDimakopoulos/twinlens/blob/main/DECISIONS.md)):

| CPU latency (Ryzen 7 5700U, 15 tokens) | |
|---|---|
| forward pass | 194 ms |
| twin trace (12 transcoders) | 1.0 s |
| what-if, graph twin / nonlinear twin | 0.17 s / 0.45 s |

## Run the dashboard locally

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
cd web && npm ci && cd ..
make serve                                           # http://localhost:8000
```

Locally the dashboard accepts any prompt. `docker compose up` does the same in a container.

## Reproduce the paper

The sweep's raw results are committed, so `make analyze` re-derives every number in the report
in a few minutes without a model. They are also on the Hugging Face Hub as the dataset
[`SpiliosDmk/twinlens-fidelity`](https://huggingface.co/datasets/SpiliosDmk/twinlens-fidelity). Re-running the sweeps themselves is described in §7 of the
report. `make test`, `make web-test` and `make e2e` run the test suites.

```
twinlens/      model, twin levels, interventions, fidelity metrics, trust model, CLI
server/        FastAPI (REST + WebSocket)
web/           React + TypeScript dashboard
experiments/   sweeps, analysis, figures, committed results
paper/         the technical report
```

## Cite

```bibtex
@techreport{dimakopoulos2026twinlens,
  title       = {How far can you trust an attribution graph?},
  author      = {Dimakopoulos, Spilios},
  year        = {2026},
  institution = {TwinLens project},
  doi         = {10.5281/zenodo.23437556},
  url         = {https://github.com/SpiliosDimakopoulos/twinlens}
}
```

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/SpiliosDimakopoulos/twinlens/blob/main/CONTRIBUTING.md). MIT licence.
