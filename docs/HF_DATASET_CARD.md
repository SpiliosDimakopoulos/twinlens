---
license: mit
pretty_name: TwinLens fidelity sweeps
task_categories:
  - other
tags:
  - interpretability
  - mechanistic-interpretability
  - attribution-graphs
  - transcoders
  - gpt2
  - qwen3
  - gemma2
size_categories:
  - 10K<n<100K
configs:
  - config_name: gpt2
    data_files: fidelity.parquet
    default: true
  - config_name: qwen3
    data_files: fidelity_qwen3.parquet
  - config_name: gemma2
    data_files: fidelity_gemma2.parquet
  - config_name: atp_gpt2
    data_files: fidelity_atp.parquet
  - config_name: atp_gemma2
    data_files: fidelity_atp_gemma2.parquet
---

# TwinLens fidelity sweeps

Per-intervention results from TwinLens, a digital twin of a language model built from transcoders. Each row is one feature edit. It holds the effect predicted by each twin level next to the effect measured in the real model.

- `fidelity.parquet`: GPT-2 small, 8,064 edits on 56 prompts, 12 layers.
- `fidelity_qwen3.parquet`: Qwen3-0.6B, 2,304 edits on 16 prompts, layers 10 to 27.
- `fidelity_gemma2.parquet`: Gemma-2-2B with Gemma Scope transcoders, 17,472 edits on 56 prompts, all 26 layers.
- `fidelity_atp.parquet`, `fidelity_atp_gemma2.parquet`: the attribution-patching baseline (a gradient through the real model, column `atp_dlogp`) on the same edits as the GPT-2 and Gemma files.

Headline result (GPT-2): the linear graph twin has Spearman ρ = 0.20 with the real effect. Restoring the LayerNorm and attention Jacobians gives ρ = 0.53 while staying linear. On Gemma-2-2B the same fix lifts ρ from 0.21 to 0.36. Attribution patching through the real model (`atp_dlogp`) predicts the same edits far better than any graph: ρ = 0.95 on GPT-2 and 0.96 on Gemma-2-2B.

**Correction, 24 November 2026.** Versions of this dataset up to 1.2.0 computed `atp_dlogp` with a gradient that cut every path through later MLPs (ρ 0.38 on GPT-2), and claimed that the fixed graph beats attribution patching. That claim is withdrawn; the attribution-patching files are recomputed with the correct gradient.

**Circuits (D10).** A pre-registered test on Gemma-2-2B (60 held-out prompts) finds that circuits pruned from graphs with the two derivatives kept are slightly *less* faithful than today's: keep-area difference −0.033 [−0.053, −0.012] with the cross-layer transcoder, −0.049 [−0.086, −0.015] with the per-layer transcoders. See the [report](https://spiliosdimakopoulos.github.io/twinlens/report/) (§4.8, §4.13).

## Columns

Metadata (both files):

| column | meaning |
|---|---|
| `prompt_id`, `category`, `prompt` | prompt index, task family, prompt text |
| `feature`, `pos`, `layer`, `kind`, `selection` | edited transcoder feature, token position, layer, edit kind (e.g. ablate), and how the edit was chosen (top attribution edge or random) |
| `layers_after`, `pos_from_end` | layers between the edit and the output; distance of the position from the last token |
| `activation`, `delta_act`, `rel_edit_size` | feature activation, size of the change, change relative to activation |
| `direct_effect`, `abs_direct_effect` | direct-edge effect on the target logit |
| `downstream_err_frac`, `attn_to_pos`, `n_active_downstream`, `clean_top1_prob` | clean-run signals used by the trust model |

Outcome columns come in groups per twin level, with suffixes `_dlogp` (change in target log-probability), `_kl`, `_flip` (top-1 changed) and `_cos` (cosine with the real change; absent for `real_`):

| prefix | level |
|---|---|
| `real_` | the real model (ground truth) |
| `direct_` | direct edges only |
| `linear_` | linear graph twin (attribution graph as published) |
| `linear_lnjac_` | graph + LayerNorm Jacobian (Fix A) |
| `linear_fulljac_` | graph + LayerNorm and attention Jacobians (Fix B) |
| `replacement_`, `replacement_ln_`, `replacement_full_` | nonlinear replacement twins (frozen, live LayerNorm, live LayerNorm and attention); GPT-2 and Gemma files |

`fidelity_qwen3.parquet` has the same columns minus the three `replacement_*` groups.

## Usage

```python
from datasets import load_dataset
from scipy.stats import spearmanr

gpt2 = load_dataset("SpiliosDmk/twinlens-fidelity", "gpt2", split="train").to_pandas()
print(spearmanr(gpt2.real_dlogp, gpt2.linear_fulljac_dlogp).statistic)
```

## Caveats

Prompts were written by the author. Interventions move the feature's decoder direction in the real model. See the report's limitations section.

## Citation

Dimakopoulos, S. (2026). *How far can you trust an attribution graph?* TwinLens technical report. https://doi.org/10.5281/zenodo.23437556
