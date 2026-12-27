# Changelog

## 1.3.0 (2026-12-28)

- `pip install twinlens` works again: tokenizers is held below 1.0, which removed calls the GPT-2 twin uses.
- New `twinlens audit-graph` command: checks a circuit-tracer graph against attribution patching and real ablations.

- **Correction (24 Nov 2026).** The attribution-patching baseline of 1.1.0 and 1.2.0 cut every path through later MLPs. With the correct gradient, attribution patching predicts the edits far better than any graph: ρ 0.95 on GPT-2 (Fix B: 0.53), 0.96 and 0.94 on Gemma-2-2B (PLT and CLT). See the correction at the top of the report.
- Fixes: induction score off by one, patch metrics at non-last positions (#2), per-cell attribution, strict JSON in the CLI and experiments, stable trust sigmoid, checked downloads, WebSocket input validation, loopback-only compose ports.
- Cross-layer transcoders (report §4.10): parity with circuit-tracer's graph (r > 0.9999999), 17,466 edits with the 426K Gemma-2-2B CLT, ρ 0.27 → 0.40 with the fix.
- Feature → feature edges (report §4.11, figure F9): 750k (edit, target) pairs on three models; the fix raises ρ from 0.45 to 0.68 (GPT-2), 0.49 to 0.57 (Gemma PLT) and 0.61 to 0.65 (Gemma CLT).
- External held-out prompt sets and a contrast target (DECISIONS.md D9; results pending).
- Re-analysis of the existing sweeps (report §4.12, DECISIONS.md D10-0): graph − Fix B disagreement as a warning light, normalisation-only fix against circuit-tracer's own intervention, top-10 recall, depth CLT vs PLT, and a Holm correction (22 of 28 paired tests survive; §4.7, §4.9, §4.10 reworded).
- `requirements.lock.txt`: exact versions behind the results, used by CI (#4).
- Pruned circuits from unfrozen graphs (report §4.13, DECISIONS.md D10; report v1.4). The test runs on Gemma-2-2B with 60 held-out prompts, through circuit-tracer itself. Primary keep-area R3 − R1 on the CLT is −0.033 [−0.053, −0.012], **negative**, and −0.049 [−0.086, −0.015] on the PLTs. Unfreezing does not give better circuits, and its pruned graphs are larger. The dose sweep shows attribution patching degrading on large edits (ρ 0.83 → 0.35 on the CLT).

## 1.2.0 (2026-11-13)

- Gemma-2-2B replication with Gemma Scope transcoders (report §4.9): 17,472 edits on all 26 layers, ρ 0.21 → 0.36, and the fix beats attribution patching on Gemma (Δρ +0.05 [0.03, 0.08]).
- README, dashboard text, PDF report and Hugging Face dataset card now cover all three models.
- The dataset publish script uploads the Gemma and attribution-patching files.
- *Withdrawn 24 Nov 2026: the comparison with attribution patching above used a truncated gradient; see the report correction.*

## 1.1.0 (2026-11-11)

- Hardened API input validation and WebSocket handling.
- Accessibility improvements and a plain-language dashboard UI.
- New `twinlens audit` CLI command.
- Reproducible `make analyze`, with robustness checks.
- Attribution-patching baseline (`experiments/atp_baseline.py`, report §4.8): the fixed graph beats a gradient through the real model, Δρ +0.15 [0.11, 0.19].
- *Withdrawn 24 Nov 2026: the comparison with attribution patching above used a truncated gradient; see the report correction.*
