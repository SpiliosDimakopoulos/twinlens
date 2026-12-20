"""The sampling frame (SEMANTICS §6): allocation, inclusion probabilities, unbiasedness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twinlens.verify.sampling import _split, horvitz_thompson, stratified, terciles


def population(n=600, seed=1):
    rng = np.random.default_rng(seed)
    layers = rng.integers(0, 6, n)
    acts = rng.exponential(1.0, n)
    in_graph = rng.random(n) < 0.15
    return layers, acts, in_graph


def test_split_is_even_capped_and_exact():
    assert _split(10, [3, 100, 100]) == [3, 4, 3]
    assert sum(_split(7, [1, 1, 1])) == 3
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


def test_missed_share_is_not_available_without_positivity():

    from twinlens.verify.stats import _missed

    df = pd.DataFrame(
        {"real": [1.0, 2.0, 3.0], "pi": [0.5, 0.5, 1.0], "in_graph": [True, False, True]}
    )
    q = _missed(df.assign(frame_complete=True))
    assert q == pytest.approx(4.0 / (2.0 + 4.0 + 3.0))
    assert np.isnan(_missed(df.assign(frame_complete=False)))


def test_positivity_follows_the_budget():
    from twinlens.verify.stats import _missed

    layers, acts, g = population()
    small = stratified(layers, acts, g, budget=5, seed=0)
    n_strata = len(small.strata)
    assert n_strata > 5 and not small.complete
    big = stratified(layers, acts, g, budget=n_strata, seed=0)
    assert big.complete and all(v[4] == 1 for v in big.strata.values())
    for s, ok in ((small, False), (big, True)):
        df = pd.DataFrame(
            {"real": acts[s.index], "pi": s.pi, "in_graph": g[s.index], "frame_complete": ok}
        )
        assert np.isnan(_missed(df)) != ok


def test_weighted_scores_estimate_the_population():
    from twinlens.verify.stats import _rho, _sign

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, 4.0, 3.0])
    assert _rho(x, y, np.ones(4)) == pytest.approx(0.8)
    # integer weights equal repeating the rows
    w = np.array([1, 3, 1, 2])
    assert _rho(x, y, w) == pytest.approx(_rho(np.repeat(x, w), np.repeat(y, w)), abs=1e-12)
    p, r = np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, 1.0])
    assert _sign(p, r, np.array([1.0, 3.0, 1.0])) == pytest.approx(2 / 5)


def test_summarise_pairs_sizes_and_blanks_intervals_of_missing_points():
    from twinlens.verify.stats import summarise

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
    from twinlens.verify.stats import _units, metrics, summarise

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
        }
    )
    _, blocks = _units(df, None)
    assert ("fixed", ["0/1/0", "0/1/1"]) in blocks  # fully sampled stratum: no variance
    assert ("draw", ["1/1/2", "1/1/3", "2/1/4"]) in blocks  # singletons pooled
    assert np.isfinite(metrics(df.assign(frame_complete=True))["rho_atp_all"])
    m = metrics(df.assign(frame_complete=False))
    assert np.isnan(m["rho_atp_all"]) and np.isnan(m["sign_atp"])
    assert summarise(df.iloc[:0]).empty
