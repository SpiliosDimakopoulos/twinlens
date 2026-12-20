"""Summaries of verify rows, every number with a bootstrap interval (plan rule 5).

Scores are design-weighted with ``w = 1/π`` (SEMANTICS §6), so they estimate the population
of active features, not the sample. Within one graph the bootstrap resamples intervened nodes
inside their stratum (the design is stratified; fully sampled strata are held fixed, and
strata with one sampled node are pooled into one block, the collapsed-strata approximation,
since a single draw carries no within-stratum variance); across graphs, ``cluster`` names the column
to resample by (prompt or template). One resample per replicate is shared by every size, so
the intervals of different sizes are paired.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from twinlens.verify.sampling import horvitz_thompson

MOVE = 0.1  # nats: an edit "moves" the output (secondary, filtered results)


def _wranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mid-ranks: the estimated population rank of each value (ties share one)."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    _, start, counts = np.unique(xs, return_index=True, return_counts=True)
    tie_w = np.add.reduceat(ws, start)
    before = np.concatenate([[0.0], np.cumsum(tie_w)[:-1]])
    out = np.empty(len(x))
    out[order] = np.repeat(before + tie_w / 2, counts)
    return out


def _rho(x, y, w=None) -> float:
    """Design-weighted Spearman ρ: weighted Pearson correlation of weighted mid-ranks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    x, y, w = x[ok], y[ok], w[ok]
    rx, ry = _wranks(x, w), _wranks(y, w)
    rx, ry = rx - np.average(rx, weights=w), ry - np.average(ry, weights=w)
    return float(np.sum(w * rx * ry) / np.sqrt(np.sum(w * rx**2) * np.sum(w * ry**2)))


def _sign(p, r, w=None) -> float:
    """Design-weighted share of moving edits (|real| > MOVE) whose predicted sign is right."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    ok = np.isfinite(p) & (np.abs(r) > MOVE)
    if not ok.any():
        return float("nan")
    return float(np.average(np.sign(p[ok]) == np.sign(r[ok]), weights=w[ok]))


def _missed(df) -> float:
    """Horvitz–Thompson share of Σ|real| carried by active features the graph left out; NaN
    ("not available") when a non-empty stratum went unsampled, i.e. positivity fails."""
    if "frame_complete" in df and not df["frame_complete"].all():
        return float("nan")
    w = np.abs(df["real"].to_numpy())
    pi = df["pi"].to_numpy()
    total = horvitz_thompson(w, pi)
    out = ~df["in_graph"].to_numpy()
    return horvitz_thompson(w[out], pi[out]) / total if total > 0 else float("nan")


def metrics(df: pd.DataFrame) -> dict:
    """Population scores; NaN when positivity fails (an unsampled non-empty stratum), since the
    sample then cannot represent the population (SEMANTICS §6)."""
    if "frame_complete" in df and not df["frame_complete"].all():
        df = df.assign(real=np.nan)
    w = 1.0 / df.pi.to_numpy()
    on = df.in_graph.to_numpy()
    g = df[on]
    return {
        "rho_graph": _rho(g.pred_graph, g.real, w[on]),
        "rho_atp_on_graph_nodes": _rho(g.pred_atp, g.real, w[on]),
        "rho_atp_all": _rho(df.pred_atp, df.real, w),
        "sign_graph": _sign(g.pred_graph, g.real, w[on]),
        "sign_atp": _sign(df.pred_atp, df.real, w),
        "missed_share": _missed(df),
        "n": len(df),
        "n_move": int((df.real.abs() > MOVE).sum()),
    }


def _units(rows: pd.DataFrame, cluster: str | None) -> tuple[pd.Series, list[tuple]]:
    """The resampling unit of each row, and the units grouped into the blocks resampled
    independently: for clusters one block; for nodes one block per stratum with 1 < n_h < N_h,
    one pooled block for the strata with n_h = 1, none for fully sampled strata (π = 1)."""
    if cluster is not None:
        unit = rows[cluster].astype(str)
        return unit, [("draw", sorted(unit.unique()))]
    unit = rows[["layer", "pos", "feature"]].astype(str).agg("/".join, axis=1)
    if "stratum" not in rows:
        return unit, [("draw", sorted(unit.unique()))]
    blocks, single = [], []
    for _, d in rows.assign(_u=unit).groupby("stratum"):
        u = sorted(d["_u"].unique())
        if "pi" in d and (d["pi"] >= 1).all():
            blocks.append(("fixed", u))
        elif len(u) == 1:
            single += u
        else:
            blocks.append(("draw", u))
    if single:
        blocks.append(("fixed" if len(single) == 1 else "draw", single))
    return unit, blocks


def summarise(
    rows: pd.DataFrame, cluster: str | None = None, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """One row per size: each metric with a 95% percentile bootstrap interval; the interval is
    NaN when the point estimate is.

    Unit of resampling: ``cluster`` if given, else the node (layer, pos, feature) within its
    stratum."""
    if rows.empty:
        return pd.DataFrame()
    unit, blocks = _units(rows, cluster)
    by_unit = {u: d for u, d in rows.groupby(unit.to_numpy())}
    sizes = sorted(rows["size"].unique())
    rng = np.random.default_rng(seed)
    boots = {s: [] for s in sizes}
    for _ in range(n_boot):
        pick = [
            x
            for how, b in blocks
            for x in (b if how == "fixed" else rng.choice(b, size=len(b), replace=True))
        ]
        sample = pd.concat([by_unit[u] for u in pick])
        for s, d in sample.groupby("size"):
            boots[s].append(metrics(d))
    out = []
    for s in sizes:
        point = metrics(rows[rows["size"] == s])
        rec = {"size": s}
        for k, v in point.items():
            rec[k] = v
            if k.startswith("n"):
                continue
            b = np.array([x[k] for x in boots[s]], dtype=float)
            b = b[np.isfinite(b)]
            lo, hi = (
                np.percentile(b, [2.5, 97.5]) if len(b) and np.isfinite(v) else (np.nan, np.nan)
            )
            rec[f"{k}_lo"], rec[f"{k}_hi"] = float(lo), float(hi)
        out.append(rec)
    return pd.DataFrame(out)
