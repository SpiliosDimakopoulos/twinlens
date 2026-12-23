"""The sampling frame of docs/SEMANTICS.md §6: which nodes get a real intervention.

Selection sees only clean activations and graph membership, never a predictor, so predictor
scores computed on the sample are unbiased for the population of active features. Every row
carries its inclusion probability, for Horvitz–Thompson totals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sample:
    index: np.ndarray  # indices into the population, sorted
    stratum: np.ndarray  # stratum id of each sampled node
    pi: np.ndarray  # inclusion probability of each sampled node
    strata: dict  # stratum id -> (layer, tercile, in_graph, N_h, n_h)

    @property
    def complete(self) -> bool:
        """Positivity (SEMANTICS §6): every non-empty stratum has at least one sampled node."""
        return all(v[4] > 0 for v in self.strata.values())


def terciles(values: np.ndarray) -> np.ndarray:
    """0, 1, 2 by rank within ``values`` (ties broken by order); all 0 if fewer than 3."""
    n = len(values)
    if n < 3:
        return np.zeros(n, dtype=int)
    ranks = np.empty(n, dtype=int)
    ranks[np.argsort(values, kind="stable")] = np.arange(n)
    return ranks * 3 // n


def stratified(
    layers: np.ndarray, acts: np.ndarray, in_graph: np.ndarray, budget: int, seed: int = 0
) -> Sample:
    """Draw ``budget`` nodes without replacement, stratified by layer × graph membership ×
    activation tercile (within layer × membership).

    Allocation: when the budget covers every non-empty stratum, each first gets one node
    (positivity); the rest of the budget is split evenly between in-graph and out-of-graph
    nodes (when both exist), then evenly over the strata of each half, capped by what each
    stratum has left; what a capped stratum cannot use goes to the others. ``π = n_h / N_h``.
    """
    n = len(layers)
    budget = min(budget, n)
    terc = np.zeros(n, dtype=int)
    for g in (False, True):
        for layer in np.unique(layers):
            m = (layers == layer) & (in_graph == g)
            terc[m] = terciles(acts[m])
    keys = sorted({(int(layers[i]), int(terc[i]), bool(in_graph[i])) for i in range(n)})
    members = {
        k: np.flatnonzero((layers == k[0]) & (terc == k[1]) & (in_graph == k[2])) for k in keys
    }
    halves = [[k for k in keys if k[2] == g] for g in (True, False)]
    halves = [h for h in halves if h]
    base = 1 if budget >= len(keys) else 0  # one per stratum first, when the budget allows
    alloc = dict.fromkeys(keys, base)
    room = {k: len(members[k]) - base for k in keys}
    share = _split(budget - base * len(keys), [sum(room[k] for k in h) for h in halves])
    for h, b in zip(halves, share, strict=True):
        for k, a in zip(h, _split(b, [room[k] for k in h]), strict=True):
            alloc[k] += a
    rng = np.random.default_rng(seed)
    idx, sid, pi, strata = [], [], [], {}
    for s, k in enumerate(keys):
        N, a = len(members[k]), alloc[k]
        strata[s] = (k[0], k[1], k[2], N, a)
        if a == 0:
            continue
        pick = rng.choice(members[k], size=a, replace=False)
        idx += pick.tolist()
        sid += [s] * a
        pi += [a / N] * a
    order = np.argsort(idx)
    return Sample(
        index=np.asarray(idx, dtype=int)[order],
        stratum=np.asarray(sid, dtype=int)[order],
        pi=np.asarray(pi, dtype=float)[order],
        strata=strata,
    )


def _split(total: int, caps: list[int]) -> list[int]:
    """Split ``total <= sum(caps)`` as evenly as possible over bins with capacities ``caps``.
    Leftovers go to the lowest-index bins with room, so the result is deterministic."""
    out = [0] * len(caps)
    while total:
        room = [i for i, c in enumerate(caps) if out[i] < c]
        each = max(total // len(room), 1)
        for i in room[:total]:
            give = min(each, caps[i] - out[i])
            out[i] += give
            total -= give
    return out


def horvitz_thompson(values: np.ndarray, pi: np.ndarray) -> float:
    """Unbiased estimate of the population total of ``values`` from a sample with inclusion
    probabilities ``pi``."""
    return float(np.sum(np.asarray(values, float) / np.asarray(pi, float)))
