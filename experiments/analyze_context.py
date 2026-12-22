"""Read a context sweep: which score selects faithful circuits, and is each score reliable?

    python experiments/analyze_context.py experiments/results/context/<run folder>

Loss of a circuit S of size K, both 0 at best and 1 for the empty circuit:
  keep    |m(S on, rest off) - m(clean)| / |m(clean) - m(none)|
  remove  |m(S off, rest on) - m(none)|  / |m(clean) - m(none)|
Prompts with |m(clean) - m(none)| < 0.5 are left out, as in D10.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from common import RESULTS
from scipy.stats import spearmanr

MIN_GAP = 0.5
KEY = ["pid", "family", "baseline"]


def read(folder: Path, kind: str) -> pd.DataFrame:
    return pd.concat(map(pd.read_parquet, sorted(folder.glob(f"*_{kind}.parquet"))))


def losses(c: pd.DataFrame) -> pd.DataFrame:
    """``c`` with ``loss``, prompts whose candidates move the metric by under MIN_GAP dropped."""
    gap = (c.full_m - c.none_m).abs()
    end = np.where(c.kind == "keep", c.full_m, c.none_m)
    return c.assign(loss=(c.m - end).abs() / gap)[gap >= MIN_GAP]


def paired(c: pd.DataFrame, a: str, b: str, sign: str = "signed") -> pd.DataFrame:
    """Per prompt, loss of score ``a`` minus loss of ``b`` (above 0: ``b`` is better)."""
    ix = [*KEY, "kind", "k"]
    t = c[(c.sign == sign) & c.score.isin([a, b])].pivot(index=ix, columns="score", values="loss")
    return (t[a] - t[b]).rename("diff").reset_index()


def reliability(s: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Agreement of two halves of the contexts, each with every context size once."""
    n = sum(c.startswith(prefix) and c[len(prefix) :].isdigit() for c in s.columns)
    rows = []
    for (pid, base), d in s.groupby(["pid", "baseline"]):
        a = d[[f"{prefix}{i}" for i in range(n // 2)]].mean(axis=1).to_numpy()
        b = d[[f"{prefix}{i}" for i in range(n // 2, n)]].mean(axis=1).to_numpy()
        rho = spearmanr(a, b).statistic
        row = {"pid": pid, "baseline": base, "rho_half": rho, "rho_full": 2 * rho / (1 + rho)}
        for k in (5, 10, 30):
            row[f"top{k}"] = len({*np.argsort(-a)[:k]} & {*np.argsort(-b)[:k]}) / k
        rows.append(row)
    return pd.DataFrame(rows)


def ends(s: pd.DataFrame) -> pd.DataFrame:
    """Rank agreement of the context-averaged effects with the effects at the two ends. Near 1, the
    contexts add nothing to noising (one off, all on) and denoising (one on, all off)."""
    pairs = {
        "ctx~restore": ("exact_ctx", "exact_restore"),
        "dense~clean": ("exact_dense", "exact_clean"),
        "restore~clean": ("exact_restore", "exact_clean"),
        "ctx~atp_base": ("exact_ctx", "atp_base"),
        "ctx~path20": ("exact_ctx", "path20"),
        "clean~atp_clean": ("exact_clean", "atp_clean"),
    }
    rows = [
        {"pid": pid, "baseline": b}
        | {k: spearmanr(d[x], d[y]).statistic for k, (x, y) in pairs.items()}
        for (pid, b), d in s.groupby(["pid", "baseline"])
    ]
    return pd.DataFrame(rows)


def d10_gap(s: pd.DataFrame, d10: Path) -> pd.DataFrame:
    """exact_clean against D10's stored zero ablations (T1, s = 0; exact = -real_dm)."""
    ix, rows = ["layer", "pos", "feature"], []
    for pid, d in s[s.baseline == "zero"].groupby("pid"):
        t = pd.read_parquet(d10 / f"{pid}_dose.parquet")
        j = d.merge(t[(t.truth == "T1") & (t.s == 0)].drop_duplicates(ix), on=ix)
        gap = (j.exact_clean + j.real_dm).abs().max()
        rows.append({"pid": pid, "shared": len(j), "max_gap": gap})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
    raw, s = read(a.folder, "circuits"), read(a.folder, "scores")
    c = losses(raw)
    one = raw.drop_duplicates(KEY)
    times = [x for x in one if x.startswith("t_")]
    print(one[[*KEY, "n_cand", "n_pool", "full_m", "none_m", *times]].round(2).to_string())
    print(f"\nprompts kept per baseline: {c.groupby('baseline').pid.nunique().to_dict()}")
    for (base, kind), d in c.groupby(["baseline", "kind"]):
        t = d.pivot_table(index=["score", "sign"], columns="k", values="loss", aggfunc="median")
        print(f"\nmedian loss, {base}, {kind}\n{t.sort_values(10).round(2)}")
    pairs = [
        ("exact_clean", "exact_ctx"),
        ("atp_clean", "exact_clean"),
        ("path20", "exact_ctx"),
        ("exact_clean", "exact_dense"),
        ("exact_restore", "exact_ctx"),
        ("atp_base", "exact_ctx"),
    ]
    for x, y in pairs:
        t = paired(c, x, y)
        g = t.groupby(["baseline", "kind", "k"])["diff"].agg(["median", lambda v: (v > 0).mean()])
        print(f"\nloss({x}) - loss({y}): median, share of prompts above 0")
        print(g.set_axis(["median", "share"], axis=1).unstack("k").round(2))
    print(f"\nrank agreement with the two ends\n{ends(s).round(2)}")
    for prefix in ("ctx", "dense"):
        print(f"\nsplit-half reliability of exact_{prefix}\n{reliability(s, prefix).round(2)}")
    if "_dev_" in a.folder.name:
        d10 = RESULTS / ("raw_d10_clt" if "clt" in a.folder.name else "raw_d10_plt")
        print(f"\nexact_clean against D10\n{d10_gap(s, d10)}")


if __name__ == "__main__":
    main()
