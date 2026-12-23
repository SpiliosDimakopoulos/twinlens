"""Estimand (α), node → output (docs/SEMANTICS.md §4): for a stratified sample of *all* active
features of a graph's prompt, set each one to ``s × its clean activation`` in the real model
and compare the measured effect with the graph's prediction and with attribution patching.

    from twinlens.verify.core import verify_nodes
    rows, info = verify_nodes(model, graph, sizes=(0.0, 2.0, 10.0))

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


def population(model, graph) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """All active features of the graph's prompt outside the special positions: (layer, pos,
    feature), activation, and row in the adjacency matrix (−1 if the graph left it out)."""
    feats = graph.active_features.long()
    acts = graph.activation_values.double()
    row = torch.full((len(feats),), -1, dtype=torch.long)
    row[graph.selected_features.long()] = torch.arange(len(graph.selected_features))
    special = torch.zeros(int(graph.n_pos), dtype=torch.bool)
    special[model.zero_positions] = True
    keep = (acts != 0) & ~special[feats[:, 1]]
    return feats[keep], acts[keep].numpy(), row[keep].numpy()


def verify_nodes(
    model,
    graph,
    budget: int = 160,  # Gemma-2-2B has up to 26 layers x 3 x 2 strata; each needs a node
    sizes=DEFAULT_SIZES,
    freeze_attention: bool = False,
    target: int = 0,
    seed: int = 0,
    chunk: int = 16,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    feats, acts, graph_row = population(model, graph)
    in_graph = graph_row >= 0
    sample = stratified(feats[:, 0].numpy(), acts, in_graph, budget, seed)
    idx = sample.index
    token = int(graph.logit_targets[target].vocab_idx)
    tokens = graph.input_tokens
    t_frame = time.perf_counter()

    per_unit = gm.total_effects(graph, target).double().numpy()
    g_unit = np.where(in_graph, per_unit[graph_row], np.nan)[idx]
    t_graph = time.perf_counter()

    chosen = [tuple(int(x) for x in feats[i].tolist()) for i in idx]
    grads = real_gradient(model, tokens, token)
    a_unit = atp_per_unit(model, grads, chosen)
    t_atp = time.perf_counter()

    n = len(idx)
    size, node = np.repeat(np.array(sizes, float), n), np.tile(np.arange(n), len(sizes))
    values = torch.full((1 + len(size), n), float("nan"))
    values[np.arange(len(size)) + 1, node] = torch.as_tensor(size * acts[idx][node]).float()
    eng = Intervener(model, tokens, chosen, freeze_attention)
    logits = eng.run(values, chunk=chunk)
    m = (logits[:, token] - logits.mean(-1)).double().numpy()
    real = m[1:] - m[0]
    t_real = time.perf_counter()

    delta = (size - 1.0) * acts[idx][node]
    layer, pos, feature = np.array(chosen)[node].T
    rows = pd.DataFrame(
        {
            "layer": layer,
            "pos": pos,
            "feature": feature,
            "act": acts[idx][node],
            "in_graph": in_graph[idx][node],
            "stratum": sample.stratum[node],
            "pi": sample.pi[node],
            "frame_complete": sample.complete,
            "size": size,
            "delta": delta,
            "pred_graph": delta * g_unit[node],
            "pred_atp": delta * np.asarray(a_unit)[node],
            "real": real,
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
        "sizes": [float(s) for s in sizes],
        "strata": {int(k): list(v) for k, v in sample.strata.items()},
        "positivity": sample.complete,
        "n_edits": len(real),
        "seconds": {
            "frame": t_frame - t0,
            "graph": t_graph - t_frame,
            "atp": t_atp - t_graph,
            "real": t_real - t_atp,
        },
    }
    return rows, info
