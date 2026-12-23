"""The sampling frame (SEMANTICS §6): allocation, inclusion probabilities, unbiasedness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twinlens.verify.sampling import _split, horvitz_thompson, stratified, terciles
from twinlens.verify.stats import _missed, _rho, _sign, metrics, summarise


def population(n=600, seed=1):
    rng = np.random.default_rng(seed)
    layers = rng.integers(0, 6, n)
    acts = rng.exponential(1.0, n)
    in_graph = rng.random(n) < 0.15
    return layers, acts, in_graph


def test_split_is_even_capped_and_exact():
    assert _split(10, [3, 100, 100]) == [3, 4, 3]
    assert _split(3, [1, 1, 1]) == [1, 1, 1]
    assert _split(0, [5, 5]) == [0, 0]
    assert _split(9, [0, 5, 5]) == [0, 5, 4]


def test_terciles():
    t = terciles(np.array([5.0, 1.0, 3.0, 2.0, 4.0, 6.0]))
    assert t.tolist() == [2, 0, 1, 0, 1, 2]
    assert terciles(np.array([1.0, 2.0])).tolist() == [0, 0]


def test_budget_respected_and_both_halves_covered():
    layers, acts, g = population()
    s = stratified(layers, acts, g, budget=64, seed=3)
    assert len(s.index) == 64 and len(set(s.index.tolist())) == 64
    assert 25 <= g[s.index].sum() <= 39  # about half from the graph
    assert np.all((s.pi > 0) & (s.pi <= 1))
    for sid, (_, _, _, N, n) in s.strata.items():
        assert (s.stratum == sid).sum() == n and n <= N


def test_deterministic_given_seed():
    layers, acts, g = population()
    a = stratified(layers, acts, g, 40, seed=7).index
    b = stratified(layers, acts, g, 40, seed=7).index
    c = stratified(layers, acts, g, 40, seed=8).index
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_budget_larger_than_population_takes_everything():
    layers, acts, g = population(n=30)
    s = stratified(layers, acts, g, 1000)
    assert sorted(s.index.tolist()) == list(range(30)) and np.allclose(s.pi, 1)


def test_horvitz_thompson_is_unbiased():
    layers, acts, g = population(n=400)
    y = acts * (1 + 3 * g)  # graph nodes matter more, as the design anticipates
    est = [
        horvitz_thompson(y[s.index], s.pi)
        for s in (stratified(layers, acts, g, 48, seed=k) for k in range(400))
    ]
    assert np.mean(est) == pytest.approx(y.sum(), rel=0.03)


def test_missed_share():
    df = pd.DataFrame(
        {"real": [1.0, 2.0, 3.0], "pi": [0.5, 0.5, 1.0], "in_graph": [True, False, True]}
    )
    assert _missed(df) == pytest.approx(4.0 / (2.0 + 4.0 + 3.0))


def test_positivity_follows_the_budget():
    layers, acts, g = population()
    small = stratified(layers, acts, g, budget=5, seed=0)
    n_strata = len(small.strata)
    assert n_strata > 5 and not small.complete
    big = stratified(layers, acts, g, budget=n_strata, seed=0)
    assert big.complete and all(v[4] == 1 for v in big.strata.values())


def test_weighted_scores_estimate_the_population():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, 4.0, 3.0])
    assert _rho(x, y, np.ones(4)) == pytest.approx(0.8)
    # integer weights equal repeating the rows
    w = np.array([1, 3, 1, 2])
    repeated = _rho(np.repeat(x, w), np.repeat(y, w), np.ones(w.sum()))
    assert _rho(x, y, w) == pytest.approx(repeated, abs=1e-12)
    p, r = np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, 1.0])
    assert _sign(p, r, np.array([1.0, 3.0, 1.0])) == pytest.approx(2 / 5)


def test_summarise_pairs_sizes_and_blanks_intervals_of_missing_points():
    rng = np.random.default_rng(0)
    n = 24
    base = pd.DataFrame(
        {
            "layer": np.arange(n) % 3,
            "pos": 1,
            "feature": np.arange(n),
            "stratum": np.arange(n) % 4,
            "pi": 0.5,
            "in_graph": np.arange(n) % 2 == 0,
            "frame_complete": True,
        }
    )
    rows = []
    for s in (0.0, 2.0):
        real = rng.normal(0, 1, n)
        rows.append(
            base.assign(size=s, real=real, pred_atp=real + rng.normal(0, 0.3, n), pred_graph=np.nan)
        )
    out = summarise(pd.concat(rows), n_boot=50)
    assert list(out["size"]) == [0.0, 2.0]
    assert out.rho_atp_all.between(out.rho_atp_all_lo, out.rho_atp_all_hi).all()
    assert out.rho_graph.isna().all() and out.rho_graph_lo.isna().all()


def test_scores_need_positivity_and_bootstrap_follows_the_design():
    df = pd.DataFrame(
        {
            "layer": [0, 0, 1, 1, 2],
            "pos": 1,
            "feature": [0, 1, 2, 3, 4],
            "stratum": [0, 0, 1, 2, 3],
            "pi": [1.0, 1.0, 0.5, 0.2, 0.25],
            "in_graph": True,
            "real": [1.0, -2.0, 3.0, 0.5, -1.5],
            "pred_atp": [1.0, -1.0, 2.0, 1.0, -1.0],
            "pred_graph": [1.0, -1.0, 2.0, 1.0, -1.0],
            "size": 0.0,
            "frame_complete": True,
        }
    )
    full = summarise(df.assign(pi=1.0), n_boot=50).iloc[0]
    assert full.rho_atp_all_lo == full.rho_atp_all_hi  # fully sampled: no variance
    single = summarise(df.assign(stratum=range(5), pi=0.5), n_boot=200).iloc[0]
    assert single.rho_atp_all_lo < single.rho_atp_all_hi  # one node per stratum: pooled
    assert np.isfinite(metrics(df)["rho_atp_all"])
    m = metrics(df.assign(frame_complete=False))
    assert np.isnan([m["rho_atp_all"], m["sign_atp"], m["missed_share"]]).all()
    assert m["n_move"] == 5  # a count of edits, not an estimate
