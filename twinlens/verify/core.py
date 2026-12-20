"""Estimand (α), node → output (docs/SEMANTICS.md §4): for a stratified sample of *all* active
features of a graph's prompt, set each one to ``s × its clean activation`` in the real model
and compare the measured effect with the graph's prediction and with attribution patching.

    from twinlens.verify.core import verify_nodes
    rows, info = verify_nodes(model, graph, budget=64, sizes=(0.0, 2.0, 10.0))

``rows`` has one row per (node, size); ``info`` holds the frame, timings and the set-up.
Summaries (with intervals) are in ``twinlens.verify.stats``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from twinlens.ct import graph_math as gm
from twinlens.ct.audit import atp_per_unit, real_gradient
from twinlens.ct.fast import Intervener
from twinlens.verify.sampling import stratified

SEMANTICS_VERSION = 1
DEFAULT_SIZES = (0.0, 2.0, 5.0, 10.0)


def population(model, graph):
    """All active features of the graph's prompt outside the special positions:
    ``(feats [N, 3] long, acts [N] float64, in_graph [N] bool, graph_row [N] long)``;
    ``graph_row[i]`` is node i's row in the adjacency matrix, −1 if the graph left it out."""
    feats = graph.active_features.long()
    acts = graph.activation_values.double()
    sel = graph.selected_features.long()
    graph_row = torch.full((len(feats),), -1, dtype=torch.long)
    graph_row[sel] = torch.arange(len(sel))
    zp = getattr(model, "zero_positions", None)  # circuit-tracer 0.5.5: a slice, e.g. slice(0, 1)
    if isinstance(zp, slice):
        zp = range(*zp.indices(int(graph.n_pos)))
    zero = torch.as_tensor(list(zp or []), dtype=torch.long)
    keep = (acts != 0) & ~torch.isin(feats[:, 1], zero)
    return feats[keep], acts[keep].numpy(), (graph_row[keep] >= 0).numpy(), graph_row[keep]


def graph_per_unit(graph, graph_row: torch.Tensor, target: int = 0) -> np.ndarray:
    """The graph's per-unit total effect on logit ``target`` (path sums); NaN off the graph."""
    te = gm.total_effects(graph, target).double()
    out = np.full(len(graph_row), np.nan)
    on = graph_row >= 0
    out[on.numpy()] = te[graph_row[on]].numpy()
    return out


def verify_nodes(
    model,
    graph,
    budget: int = 64,
    sizes=DEFAULT_SIZES,
    freeze_attention: bool = False,
    target: int = 0,
    seed: int = 0,
    chunk: int = 16,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    feats, acts, in_graph, graph_row = population(model, graph)
    sample = stratified(feats[:, 0].numpy(), acts, in_graph, budget, seed)
    idx = sample.index
    # positivity (SEMANTICS §6): population estimates need n_h >= 1 in every non-empty stratum
    complete = all(v[4] > 0 for v in sample.strata.values())
    token = int(graph.logit_targets[target].vocab_idx)
    tokens = graph.input_tokens
    t_frame = time.perf_counter()

    g_unit = graph_per_unit(graph, graph_row, target)[idx]
    t_graph = time.perf_counter()

    chosen = [tuple(int(x) for x in feats[i].tolist()) for i in idx]
    grads = real_gradient(model, tokens, token)
    a_unit = atp_per_unit(model, grads, chosen)
    t_atp = time.perf_counter()

    n, sizes = len(idx), tuple(float(s) for s in sizes)
    a = acts[idx]
    values = torch.full((1 + n * len(sizes), n), float("nan"))
    for j, s in enumerate(sizes):
        for r in range(n):
            values[1 + j * n + r, r] = s * a[r]
    eng = Intervener(model, tokens, chosen, freeze_attention)
    logits = eng.run(values, chunk=chunk)
    m = (logits[:, token] - logits.mean(-1)).double().numpy()
    real = m[1:] - m[0]
    t_real = time.perf_counter()

    rows = []
    for j, s in enumerate(sizes):
        for r in range(n):
            d = (s - 1.0) * a[r]
            rows.append(
                {
                    "layer": chosen[r][0],
                    "pos": chosen[r][1],
                    "feature": chosen[r][2],
                    "act": a[r],
                    "in_graph": bool(in_graph[idx[r]]),
                    "stratum": int(sample.stratum[r]),
                    "pi": float(sample.pi[r]),
                    "frame_complete": complete,
                    "size": s,
                    "delta": d,
                    "pred_graph": d * g_unit[r],
                    "pred_atp": d * a_unit[r],
                    "real": real[j * n + r],
                }
            )
    info = {
        "semantics": SEMANTICS_VERSION,
        "estimand": "alpha: node -> output, demeaned target logit",
        "truth": "T2 frozen attention" if freeze_attention else "T1 live attention",
        "prompt": graph.input_string,
        "target": graph.logit_targets[target].token_str,
        "target_id": token,
        "m_clean": float(m[0]),
        "n_active": len(feats),
        "n_in_graph": int(in_graph.sum()),
        "budget": int(budget),
        "seed": int(seed),
        "sizes": list(sizes),
        "strata": {int(k): list(v) for k, v in sample.strata.items()},
        "positivity": complete,
        "n_edits": int(n * len(sizes)),
        "seconds": {
            "frame": t_frame - t0,
            "graph": t_graph - t_frame,
            "atp": t_atp - t_graph,
            "real": t_real - t_atp,
        },
    }
    return pd.DataFrame(rows), info
