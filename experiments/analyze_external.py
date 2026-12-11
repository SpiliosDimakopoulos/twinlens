"""Held-out external prompts (plan 2.1-2.2; pre-registered in DECISIONS.md D9 before the sweep).

    python experiments/analyze_external.py --tag gpt2|gemma2|gemma2_clt

Needs results/fidelity[_<model>]_ext.parquet (fidelity_sweep.py --prompts external). Adds
``external_<tag>`` to results/summary.json: the metrics of analyze_clt.py per level, the paired
Fix B - linear differences, the same for the contrast target (change of logit(answer) -
logit(contrast)), and all of it per family. Intervals are 95% cluster bootstraps over prompts.

With results/fidelity_atp[_<model>]_ext.parquet (atp_baseline.py --prompts external) it also adds
attribution patching on the same edits (D9 addition of 2026-11-24): its metrics and the paired
differences AtP - graph today and AtP - Fix B. AtP predicts only Δ log p, so it has no ``dld``.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from common import RESULTS, check_edit_keys, update_summary
from scipy.stats import spearmanr

from twinlens.fidelity.metrics import add_derived, cluster_bootstrap, level_metrics

METRICS = ["spearman", "sign_agree", "within_tol_big", "catastrophic", "mean_err_clipped"]
FIX = ("linear_fulljac", "linear")
MOVES = 0.1  # nat: an edit "moves" the logit difference when |real Δ| exceeds this
SEED, BOOT = 0, 1000
FILES = {
    "gpt2": "fidelity_ext.parquet",
    "gemma2": "fidelity_gemma2_ext.parquet",
    "gemma2_clt": "fidelity_gemma2_clt_ext.parquet",
}
ATP_FILES = {
    "gpt2": "fidelity_atp_ext.parquet",
    "gemma2": "fidelity_atp_gemma2_ext.parquet",
    "gemma2_clt": "fidelity_atp_gemma2_clt_ext.parquet",
}


def _levels(df: pd.DataFrame) -> list[str]:
    order = [
        "direct",
        "linear",
        "linear_lnjac",
        "linear_fulljac",
        "replacement",
        "replacement_ln",
        "replacement_full",
    ]
    return [lv for lv in order if f"{lv}_dlogp" in df]


def _dld(d: pd.DataFrame, lv: str) -> dict[str, float]:
    moves = d.real_dld.abs() > MOVES
    rho = spearmanr(d[f"{lv}_dld"], d.real_dld).statistic if len(d) > 2 else np.nan
    sign = ((d.loc[moves, f"{lv}_dld"] > 0) == (d.loc[moves, "real_dld"] > 0)).mean()
    return {"dld_spearman": float(rho), "dld_sign_agree": float(sign)}


def _all(d: pd.DataFrame, lv: str) -> dict[str, float]:
    return level_metrics(d, lv, METRICS) | _dld(d, lv)


def _block(d: pd.DataFrame, levels: list[str], rng: np.random.Generator) -> dict:
    out = {
        "levels": {
            lv: cluster_bootstrap(d, lambda x, lv=lv: _all(x, lv), BOOT, rng) for lv in levels
        }
    }

    def paired(x: pd.DataFrame) -> dict[str, float]:
        a, b = _all(x, FIX[0]), _all(x, FIX[1])
        return {m: a[m] - b[m] for m in a}

    out["fix_minus_linear"] = cluster_bootstrap(d, paired, BOOT, rng)
    if "atp_dlogp" in d:  # drawn after the blocks above, so their resamples do not depend on AtP
        atp = lambda x: level_metrics(x, "atp", METRICS)  # noqa: E731
        out["atp"] = cluster_bootstrap(d, atp, BOOT, rng)
        for name, ref in (("atp_minus_linear", FIX[1]), ("atp_minus_fix", FIX[0])):

            def diff(x: pd.DataFrame, ref: str = ref) -> dict[str, float]:
                a, b = level_metrics(x, "atp", METRICS), level_metrics(x, ref, METRICS)
                return {m: a[m] - b[m] for m in a}

            out[name] = cluster_bootstrap(d, diff, BOOT, rng)
    out["n_edits"], out["n_prompts"] = len(d), int(d.prompt_id.nunique())
    return out


def load(tag: str, results=RESULTS) -> tuple[pd.DataFrame, list[str]]:
    """The external sweep of ``tag`` with derived columns, plus ``atp_dlogp`` when the AtP file
    exists (checked to list the same edits in the same order)."""
    df = pd.read_parquet(results / FILES[tag])
    levels = _levels(df)
    if missing := [lv for lv in FIX if lv not in levels]:
        raise SystemExit(f"{FILES[tag]} lacks the levels {missing} that D9 compares")
    atp = results / ATP_FILES[tag]
    if atp.exists():
        a = pd.read_parquet(atp)
        check_edit_keys(df, a, f"{atp.name} vs {FILES[tag]}")
        df["atp_dlogp"] = a.atp_dlogp.to_numpy()
        add_derived(df, ["atp"])
    return add_derived(df, levels), levels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=list(FILES), required=True)
    args = ap.parse_args()
    d, levels = load(args.tag)
    rng = np.random.default_rng(SEED)
    res = {"all": _block(d, levels, rng)}
    res["by_family"] = {fam: _block(g, levels, rng) for fam, g in d.groupby("category")}
    key = f"external_{args.tag}"
    update_summary(
        {key: res},
        meta={
            key: {
                "seed": SEED,
                "n_boot": BOOT,
                "unit": "prompt",
                "decisions": "D9 (+ AtP, 2026-11-24)",
            }
        },
    )
    a = res["all"]
    print(
        f"{key}: {a['n_prompts']} prompts, {a['n_edits']} edits; rho linear "
        f"{a['levels']['linear']['spearman']}, fix {a['levels']['linear_fulljac']['spearman']}, "
        f"fix - linear {a['fix_minus_linear']['spearman']}"
    )
    if "atp" in a:
        print(
            f"  rho atp {a['atp']['spearman']}, atp - linear {a['atp_minus_linear']['spearman']}, "
            f"atp - fix {a['atp_minus_fix']['spearman']}"
        )
    else:
        print(f"  no {ATP_FILES[args.tag]}: attribution patching not compared")


if __name__ == "__main__":
    main()
