"""Summaries of verify rows, every number with a bootstrap interval (plan rule 5).

Within one graph the resampling unit is the intervened node (all sizes of a node move
together); across graphs, ``cluster`` names the column to resample by (prompt or template).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from twinlens.verify.sampling import horvitz_thompson

MOVE = 0.1  # nats: an edit "moves" the output (secondary, filtered results)


def _rho(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def _sign(p, r) -> float:
    ok = np.isfinite(p) & (np.abs(r) > MOVE)
    return float(np.mean(np.sign(p[ok]) == np.sign(r[ok]))) if ok.any() else float("nan")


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
    g = df[df.in_graph]
    return {
        "rho_graph": _rho(g.pred_graph.to_numpy(), g.real.to_numpy()),
        "rho_atp_on_graph_nodes": _rho(g.pred_atp.to_numpy(), g.real.to_numpy()),
        "rho_atp_all": _rho(df.pred_atp.to_numpy(), df.real.to_numpy()),
        "sign_graph": _sign(g.pred_graph.to_numpy(), g.real.to_numpy()),
        "sign_atp": _sign(df.pred_atp.to_numpy(), df.real.to_numpy()),
        "missed_share": _missed(df),
        "n": len(df),
        "n_move": int((df.real.abs() > MOVE).sum()),
    }


def summarise(
    rows: pd.DataFrame, cluster: str | None = None, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """One row per size: each metric with a 95% percentile bootstrap interval.

    Unit of resampling: ``cluster`` if given, else the node (layer, pos, feature)."""
    rows = rows.copy()
    unit = cluster or "_node"
    if cluster is None:
        rows["_node"] = rows[["layer", "pos", "feature"]].astype(str).agg("/".join, axis=1)
    rng = np.random.default_rng(seed)
    out = []
    for s, d in rows.groupby("size", sort=True):
        point = metrics(d)
        groups = {k: v for k, v in d.groupby(unit)}
        keys = list(groups)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            boots.append(metrics(pd.concat([groups[keys[i]] for i in pick])))
        rec = {"size": s}
        for k, v in point.items():
            rec[k] = v
            if k.startswith("n"):
                continue
            b = np.array([x[k] for x in boots], dtype=float)
            b = b[np.isfinite(b)]
            lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
            rec[f"{k}_lo"], rec[f"{k}_hi"] = float(lo), float(hi)
        out.append(rec)
    return pd.DataFrame(out)
