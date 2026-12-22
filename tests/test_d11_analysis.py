"""D11's contrasts on planted data."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import analyze_context as ac  # noqa: E402


def frame(values, fams=("ioi", "sva", "factual")):
    values = (
        pd.DataFrame(values).to_numpy() if not isinstance(values, dict) else pd.DataFrame(values)
    )
    ix = pd.MultiIndex.from_tuples(
        [(f"{fams[i % len(fams)]}-{i:02d}", fams[i % len(fams)]) for i in range(len(values))],
        names=["pid", "family"],
    )
    return pd.DataFrame(values).set_axis(ix)


def own(d):
    return pd.Series(d.index.get_level_values("pid"), d.index)


def circuits(arms, level, n=30):
    rows = [
        {
            "pid": f"{f}-{20 + i:02d}",
            "family": f,
            "baseline": "resample",
            "score": s,
            "sign": g,
            "kind": kind,
            "k": k,
            "full_m": 2.0,
            "none_m": 0.0,
            "m": 2 - 2 * level[s, g] if kind == "keep" else 2 * level[s, g],
        }
        for i in range(n // 3)
        for f in ("ioi", "sva", "factual")
        for s, g in arms
        for kind in ("keep", "remove")
        for k in (5, 10, 20, 30)
    ]
    return pd.DataFrame(rows)


def arms_of(where="on50", best="exact_ends"):
    return list(dict.fromkeys(x for p in ac.contrasts(where, best).values() for x in p))


def test_loss_is_capped_and_incomplete_prompts_leave_every_arm():
    arms = arms_of()
    level = dict.fromkeys(arms, 0.2) | {("atp_clean", "signed"): 7.0}
    c = ac.losses(circuits(arms, level))
    L = ac.prompt_loss(c, "resample", arms)
    np.testing.assert_allclose(L["atp_clean", "signed"], 1)
    np.testing.assert_allclose(L["path20", "signed"], 0.2)
    cut = c[~((c.pid == "sva-20") & (c.score == "path20") & (c.k == 30))]
    L = ac.prompt_loss(cut, "resample", arms)
    assert L.loc["sva-20"].isna().all(axis=None) and len(L.dropna()) == len(L) - 1
    five = c[~((c.pid == "sva-20") & (c.k == 5))]  # K = 5 is not part of L
    assert ac.prompt_loss(five, "resample", arms).notna().all(axis=None)
    with pytest.raises(SystemExit):
        ac.prompt_loss(c[c.score != "path20"], "resample", arms)


@pytest.mark.parametrize(
    ("mean", "sd", "word"),
    [
        (0.12, 0.15, "matters"),
        (-0.12, 0.15, "opposite"),
        (0.0, 0.05, "no difference worth having"),
        (-0.0175, 0.05, "no difference worth having"),  # interval below 0 AND inside the margin
        (0.045, 0.1, "undecided"),  # above 0, too small to matter, too close to call the same
        (0.0, 0.6, "undecided"),
    ],
)
def test_verdicts(mean, sd, word):
    x = np.random.default_rng(1).normal(size=93)
    d = frame({"c": mean + sd * (x - x.mean()) / x.std(ddof=1)})
    r = ac.decide(d, own(d), 4000).iloc[0]
    assert r.verdict == word, r
    if mean == -0.0175:
        assert r.hi95 < 0 and r.lo90 > -0.05
    # the bootstrap agrees with the normal interval
    assert abs((r.hi95 - r.lo95) / (2 * 1.96 * sd / np.sqrt(93)) - 1) < 0.08


def test_holm():
    np.testing.assert_allclose(ac.holm(np.array([0.04, 0.01, 0.03, 0.5])), [0.09, 0.04, 0.09, 0.5])


def test_primary_is_not_corrected_and_columns_share_draws():
    x = np.random.default_rng(2).normal(0.05, 0.2, 93)
    d = frame(dict.fromkeys("abcde", x))
    r = ac.decide(d, own(d), 2000)
    assert r.lo95.nunique() == 1
    np.testing.assert_allclose(r.p_zero.iloc[1:], np.minimum(4 * r.p_zero.iloc[0], 1))


def test_false_positives_stay_near_the_level():
    rng = np.random.default_rng(3)
    d = frame(rng.normal(0, 0.17, (93, 400)))
    b = ac.boot_means(d, own(d), 1000)
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    assert 0.02 < ((lo > 0) | (hi < 0)).mean() < 0.09


def test_clusters_widen_the_interval_when_prompts_repeat():
    x = np.repeat(np.random.default_rng(4).normal(size=(10, 1)), 9, axis=0)
    ix = pd.MultiIndex.from_tuples(
        [(f"sva-{i:02d}", "sva") for i in range(90)], names=["pid", "family"]
    )
    d = pd.DataFrame(x, ix)
    plain = ac.boot_means(d, own(d), 2000).std()
    clustered = ac.boot_means(d, pd.Series(np.arange(90) // 9, ix), 2000).std()
    assert 2.4 < clustered / plain < 3.6  # sqrt(9) = 3


def test_general_needs_every_family():
    d = frame({"c": np.tile([0.3, 0.3, -0.02], 31)})
    assert not ac.decide(d, own(d), 200).general.iloc[0]
    assert ac.decide(d.abs(), own(d), 200).general.iloc[0]


def test_density_rule():
    x = np.arange(12.0)
    s = pd.DataFrame(
        {
            "pid": "a",
            "baseline": "zero",
            "on10_0": x,
            "on10_1": x,
            "on50_0": x,
            "on50_1": x,
            "exact_on10": x,
            "exact_on50": x,
        }
    )
    assert ac.pick_density(s, "zero") == "on50"
    assert ac.pick_density(s.assign(on50_1=-x), "zero") == "on10"
    assert ac.pick_density(s.assign(on50_1=-x, on10_1=-x), "zero") is None


def test_report_runs_and_templates_exist(capsys):
    arms = arms_of()
    raw = circuits(arms, dict.fromkeys(arms, 0.2) | {("exact_on50", "signed"): 0.1})
    raw.loc[raw.pid == "ioi-21", "full_m"] = 0.1
    ac.report_d11(
        ac.losses(raw),
        raw,
        SimpleNamespace(where="on50", best="exact_ends", baseline="resample", boot=300),
    )
    out = capsys.readouterr().out
    assert "30 prompts, 1 under the gap" in out and "matters" in out
    src = ac.sources()
    assert src["ioi-20"] == "ioi-20" and "blimp" in src["sva-20"] and len(src) == 153
