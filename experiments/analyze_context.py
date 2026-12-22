"""Read a context sweep: which score selects faithful circuits, and is each score reliable?

    python experiments/analyze_context.py experiments/results/context/<run folder>

Loss of a circuit S of size K, both 0 at best and 1 for the empty circuit:
  keep    |m(S on, rest off) - m(clean)| / |m(clean) - m(none)|
  remove  |m(S off, rest on) - m(none)|  / |m(clean) - m(none)|
Prompts with |m(clean) - m(none)| < 0.5 are left out, as in D10.

D11's contrasts, with every choice D11 fixes given on the command line:

    python experiments/analyze_context.py FOLDER --baseline resample --where on50 --best exact_ends
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from common import RESULTS, ROOT
from scipy.stats import spearmanr

MIN_GAP = 0.5
KEY = ["pid", "family", "baseline"]
MAIN_KS = (10, 20, 30)  # D11: up to ``nominate``
MARGIN, ALPHA = 0.05, 0.05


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


def prompt_loss(c: pd.DataFrame, baseline: str, arms: list[tuple[str, str]]) -> pd.DataFrame:
    """L of D11: per prompt (index pid, family) and (score, sign), the mean over keep / remove and
    MAIN_KS of the loss capped at 1. A prompt that lacks any cell of any arm is NaN in all arms,
    so every contrast is read on the same prompts."""
    c = c[(c.baseline == baseline) & c.k.isin(MAIN_KS)]
    t = c.assign(loss=c.loss.clip(upper=1)).pivot(
        index=["pid", "family"], columns=["score", "sign", "kind", "k"], values="loss"
    )
    cells = [(*a, kind, k) for a in arms for kind in ("keep", "remove") for k in MAIN_KS]
    if absent := [x for x in cells if x not in t]:
        raise SystemExit(f"no circuits for {absent}")
    t = t[cells].where(t[cells].notna().all(axis=1))
    mean = {
        a: t[[(*a, *x[2:]) for x in cells if x[:2] == a]].mean(axis=1, skipna=False) for a in arms
    }
    return pd.DataFrame(mean)


def contrasts(where: str, best: str) -> dict[str, tuple[tuple[str, str], tuple[str, str]]]:
    """D11's differences L(first) - L(second); the first one is primary, the rest one family."""
    clean = ("exact_clean", "signed")
    return {
        "context": (("exact_ends", "signed"), (f"exact_{where}", "signed")),
        "context, one end": (clean, ("exact_ends", "signed")),
        "approximation": (("atp_clean", "signed"), clean),
        "sign": (("exact_clean", "abs"), clean),
        "cheap": ((best, "signed"), ("path20", "signed")),
    }


def boot_means(d: pd.DataFrame, cluster: pd.Series, n: int, seed: int = 0) -> np.ndarray:
    """[n, columns] means of ``d`` over resampled clusters, drawn within each family with one set
    of draws for all columns. One cluster per prompt = the plain bootstrap of prompts."""
    rng = np.random.default_rng(seed)
    total, count = np.zeros((n, d.shape[1])), np.zeros((n, 1))
    for _, g in d.groupby("family"):
        parts = g.groupby(cluster.loc[g.index].to_numpy())
        sums, sizes = parts.sum().to_numpy(), parts.size().to_numpy()
        ix = rng.integers(len(sizes), size=(n, len(sizes)))
        total += sums[ix].sum(1)
        count += sizes[ix].sum(1, keepdims=True)
    return total / count


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    steps = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(steps, 1)[np.argsort(order)]


def verdict(mean: float, p_zero: float, p_same: float) -> str:
    """The three cases exclude each other: a real but small difference is never a finding."""
    if p_same < ALPHA:
        return "no difference worth having"
    if p_zero < ALPHA and abs(mean) >= MARGIN:
        return "matters" if mean > 0 else "opposite"
    return "undecided"


def decide(d: pd.DataFrame, cluster: pd.Series, n: int = 10_000) -> pd.DataFrame:
    """One row per contrast (columns of ``d``, per-prompt differences without NaN).

    ``p_zero`` two-sided against 0 and ``p_same`` the larger of the two one-sided p against
    -/+ MARGIN, both from the bootstrap; Holm over all but the first column, for each of the two
    apart. The intervals are not corrected. ``general``: the same sign in every family."""
    b = boot_means(d, cluster, n)

    def tail(hits):
        return (hits.sum(0) + 1) / (n + 1)

    out = pd.DataFrame({"mean": d.mean(), "sd": d.std(), "prompts": len(d)})
    for name, level in (("95", 2.5), ("90", 5)):
        out[f"lo{name}"], out[f"hi{name}"] = np.percentile(b, [level, 100 - level], axis=0)
    out["p_zero"] = np.minimum(2 * np.minimum(tail(b <= 0), tail(b >= 0)), 1)
    out["p_same"] = np.maximum(tail(b <= -MARGIN), tail(b >= MARGIN))
    for p in ("p_zero", "p_same"):
        out[p] = np.r_[out[p].iloc[:1], holm(out[p].iloc[1:].to_numpy())]
    fam = d.groupby("family").mean()
    out["general"] = (np.sign(fam) == np.sign(d.mean())).all()
    out["verdict"] = [verdict(*x) for x in out[["mean", "p_zero", "p_same"]].to_numpy()]
    return out.join(fam.T)


def sources() -> dict[str, str]:
    """Template of each prompt: its BLiMP paradigm or relation. IOI has one source for all
    prompts, so there each prompt stands for itself."""
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    rows = [
        (f"{f}-{i:02d}", f, p)
        for f, b in data["families"].items()
        for i, p in enumerate(b["prompts"])
    ]
    return {pid: pid if f == "ioi" else p["source"] for pid, f, p in rows}


def pick_density(s: pd.DataFrame, baseline: str, least: float = 0.5) -> str | None:
    """D11's rule for the context score, on dev: 50% on if two draws agree there, else the
    density where they agree most, else None (unreadable)."""
    d = s[s.baseline == baseline]
    agree = {w: reliability(d, w).agree.mean() for w in densities(s)}
    best = "on50" if agree.get("on50", 0) >= least else max(agree, key=agree.get)
    return best if agree[best] >= least else None


def report_d11(c: pd.DataFrame, raw: pd.DataFrame, a: argparse.Namespace) -> None:
    todo = contrasts(a.where, a.best)
    arms = list(dict.fromkeys(x for pair in todo.values() for x in pair))
    every = prompt_loss(c, a.baseline, arms)
    loss = every.dropna()
    seen = raw[raw.baseline == a.baseline].pid.nunique()
    print(
        f"\nD11, {a.baseline}: {seen} prompts, {seen - len(every)} under the gap of {MIN_GAP}, "
        f"left out for a missing circuit: {sorted(set(every.index) - set(loss.index))}"
    )
    print(loss.mean().round(3).to_string())
    d = pd.DataFrame({k: loss[x] - loss[y] for k, (x, y) in todo.items()})
    pid = d.index.get_level_values("pid")
    own, template = pd.Series(pid, d.index), pd.Series(pid.map(sources()), d.index)
    print(f"\nprompts resampled\n{decide(d, own, a.boot).round(3).to_string()}")
    print(f"\ntemplates resampled (robustness)\n{decide(d, template, a.boot).round(3).to_string()}")


def densities(s: pd.DataFrame) -> list[str]:
    """``on<percent>`` of every context density in the run, sparse first."""
    found = {m.group(1) for c in s if (m := re.fullmatch(r"exact_(on[\d.]+)", c))}
    return sorted(found, key=lambda w: float(w[2:]))


def draws(s: pd.DataFrame, where: str) -> list[str]:
    return [c for c in s if re.fullmatch(rf"{re.escape(where)}_\d+", c)]


def top(x: np.ndarray, k: int) -> set[int]:
    """The k features a circuit takes, ties broken as in the sweep."""
    return {*np.argsort(-x, kind="stable")[:k].tolist()}


def reliability(s: pd.DataFrame, where: str) -> pd.DataFrame:
    """Agreement of two independent draws at one density, mean over all pairs: Spearman
    (``agree``) and overlap of their top k (no value when the pool is smaller than k)."""
    rows = []
    for (pid, base), d in s.groupby(["pid", "baseline"]):
        pairs = list(combinations(d[draws(s, where)].to_numpy().T, 2))
        row = {"pid": pid, "baseline": base}
        row["agree"] = np.mean([spearmanr(a, b).statistic for a, b in pairs])
        for k in (5, 10, 30):
            both = [len(top(a, k) & top(b, k)) / k for a, b in pairs]
            row[f"top{k}"] = np.mean(both) if k <= len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ends(s: pd.DataFrame) -> pd.DataFrame:
    """Do effects at a density go beyond the two ends? Rank agreement with a SINGLE draw, mean over
    draws, of noising (one off, all on: ``clean``), denoising (one on, all off: ``restore``),
    their linear blend fitted on another draw (``fit``) and two cheap scores."""
    rows = []
    for where in densities(s):
        agree = reliability(s, where).set_index(["pid", "baseline"]).agree
        for (pid, b), d in s.groupby(["pid", "baseline"]):
            ys = d[draws(s, where)].to_numpy().T
            row = {"pid": pid, "baseline": b, "where": where}
            for k in ("exact_clean", "exact_restore", "path20", "atp_base"):
                row[k.removeprefix("exact_")] = np.mean([spearmanr(y, d[k]).statistic for y in ys])
            X = np.column_stack([d.exact_clean, d.exact_restore, np.ones(len(d))])
            fits = [X @ np.linalg.lstsq(X, y, rcond=None)[0] for y in ys]
            row["fit"] = np.mean(
                [spearmanr(ys[j], fits[i]).statistic for i, j in permutations(range(len(ys)), 2)]
            )
            rows.append(row | {"agree": agree[pid, b]})
    return pd.DataFrame(rows)


def ceiling(e: pd.DataFrame) -> pd.DataFrame:
    """``ends`` averaged over prompts, with ``ceiling`` = sqrt(mean ``agree``): no predictor that
    does not see the draw can have a higher expected agreement with it (Cauchy-Schwarz on the rank
    vectors, whatever errors the features share). No value when the draws do not agree at all."""
    t = e.groupby(["baseline", "where"], sort=False).mean(numeric_only=True)
    n = e.groupby(["baseline", "where"], sort=False).pid.nunique()
    return t.assign(ceiling=np.sqrt(t.agree.where(t.agree > 0)), prompts=n)


def midpoint(s: pd.DataFrame) -> pd.DataFrame:
    """Share of a feature's effect that is lost when its gate goes from 1 to 0.5 with all others on,
    for pool features with a sizeable effect: 0.5 = linear, below 0 or above 1 = not monotone.
    The pool is selected by the scores, so this describes what circuits are made of, not all."""
    big = s[s.exact_clean.abs() >= 0.1]
    x = (big.half / big.exact_clean).groupby([big.pid, big.baseline])
    out = x.describe()[["count", "25%", "50%", "75%"]]
    out["below0"], out["above1"] = x.agg(lambda v: (v < 0).mean()), x.agg(lambda v: (v > 1).mean())
    return out.reset_index()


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
    ap.add_argument("--baseline", help="run D11's contrasts on this baseline")
    ap.add_argument("--where", default="on50", help="D11's context, on<percent>")
    ap.add_argument("--best", default="exact_ends", help="D11's best exact score on dev")
    ap.add_argument("--boot", type=int, default=10_000)
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
    raw, s = read(a.folder, "circuits"), read(a.folder, "scores")
    c = losses(raw)
    kept = s.merge(c[["pid", "baseline"]].drop_duplicates(), on=["pid", "baseline"])
    one = raw.drop_duplicates(KEY)
    times = [x for x in one if x.startswith("t_")]
    print(
        one[[*KEY, "n_cand", "n_background", "n_pool", "full_m", "none_m", "reach_m", *times]]
        .round(2)
        .to_string()
    )
    print(f"\nprompts kept per baseline: {c.groupby('baseline').pid.nunique().to_dict()}")
    for (base, kind), d in c.groupby(["baseline", "kind"]):
        t = d.pivot_table(index=["score", "sign"], columns="k", values="loss", aggfunc="median")
        print(f"\nmedian loss, {base}, {kind}\n{t.sort_values(10).round(2)}")
    pairs = [
        ("atp_clean", "exact_clean"),
        ("atp_base", "exact_restore"),
        ("exact_clean", "exact_restore"),
        *(("exact_clean", f"exact_{w}") for w in densities(s)),
        *(("exact_restore", f"exact_{w}") for w in densities(s)),
        *(("exact_ends", f"exact_{w}") for w in densities(s)),
        *(("path20", f"exact_{w}") for w in densities(s)),
    ]
    for x, y in pairs:
        t = paired(c, x, y)
        g = t.groupby(["baseline", "kind", "k"])["diff"].agg(["median", lambda v: (v > 0).mean()])
        print(f"\nloss({x}) - loss({y}): median, share of prompts above 0")
        print(g.set_axis(["median", "share"], axis=1).unstack("k").round(2))
    e = ends(kept)
    print(f"\nrank agreement with one draw\n{e.round(2)}\n\nmean\n{ceiling(e).round(2)}")
    print(f"\neffect of the half gate over the full effect, pool\n{midpoint(kept).round(2)}")
    for where in densities(s):
        print(f"\nagreement of two draws at {where}\n{reliability(kept, where).round(2)}")
    if a.baseline:
        report_d11(c, raw, a)
    if "_dev_" in a.folder.name:
        print(f"\ncontext D11 would take: { {b: pick_density(kept, b) for b in set(s.baseline)} }")
        d10 = RESULTS / ("raw_d10_clt" if "clt" in a.folder.name else "raw_d10_plt")
        print(f"\nexact_clean against D10\n{d10_gap(s, d10)}")


if __name__ == "__main__":
    main()
