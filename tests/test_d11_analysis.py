"""D11's contrasts on planted data."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("circuit_tracer")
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


own = ac.own


def circuits(arms, level, n=30, **ends):
    """Every circuit of an arm loses ``level[arm]``, on prompts of the test split."""
    ends = {"full_m": 2.0, "none_m": 0.0, "reach_m": 1.5, "none_kl": 1.0} | ends
    rows = [
        {
            "pid": f"{f}-{20 + i:02d}",
            "family": f,
            "baseline": "resample",
            "score": s,
            "sign": g,
            "kind": kind,
            "k": k,
            "m": 2 - 2 * level[s, g] if kind == "keep" else 2 * level[s, g],
            "n_pos": 9,
            "donor_n_pos": 9 - i % 2,
            "donor": str(i % 3),
        }
        | ends
        for i in range(n // 3)
        for f in ("ioi", "sva", "factual")
        for s, g in arms
        for kind in ("keep", "remove")
        for k in (5, 10, 20, 30)
    ]
    other = {"full_dld": 2.0, "none_dld": 0.0, "full_kl": 0.0}
    return pd.DataFrame(rows).assign(dld=lambda c: c.m, kl=lambda c: 2 - c.m, **other)


def arms_of(where="on50", more=False):
    pairs = [*ac.contrasts(where, more).values(), ac.MATCHED.values()]
    return list(dict.fromkeys(x for p in pairs for x in p))


ARMS = arms_of()
FLAT = dict.fromkeys(ARMS, 0.2) | {("random", "abs"): 0.8}


def run_of(raw, *more):
    return pd.Series({pid: pid.split("-")[0] for pid in [*sorted(set(raw.pid)), *more]})


def report(raw, capsys, where="on50", final=False, run=None, more=False):
    ac.report_d11(raw, run_of(raw) if run is None else run, "resample", where, 500, final, more)
    return capsys.readouterr().out


def line(out, name):
    """The row of one contrast in the first verdict table."""
    return next(x for x in out.split("prompts resampled")[1].splitlines() if x.startswith(name))


def test_loss_is_capped_and_raw_is_kept():
    raw = circuits(ARMS, FLAT | {("atp_clean", "signed"): 7.0})
    c = ac.losses(raw)
    L = ac.per_arm(ac.wide(c, ARMS))
    np.testing.assert_allclose(L["atp_clean", "signed"], 1)
    np.testing.assert_allclose(L["path20", "signed"], 0.2)
    np.testing.assert_allclose(ac.per_arm(ac.wide(c, ARMS, "raw"))["atp_clean", "signed"], 7)
    t = ac.paired(c[~((c.pid == "sva-20") & (c.score == "path20"))], "atp_clean", "path20")
    assert "sva-20" not in set(t.pid) and (t["diff"] > 0).all()  # a missing pair is not a loss


def test_every_prompt_of_the_run_has_a_reason():
    raw = circuits(ARMS, FLAT)
    run = run_of(raw, "ioi-59")  # the last one left no file at all
    raw.loc[raw.pid == "ioi-20", "none_m"] = 5.0
    raw.loc[raw.pid == "ioi-21", "none_m"] = 1.9
    raw.loc[raw.pid == "ioi-22", "none_m"] = 2.1
    raw.loc[raw.pid == "ioi-23", "full_m"] = np.nan
    raw.loc[(raw.pid == "ioi-24") & (raw.k == 20), "m"] = np.inf
    raw.loc[(raw.pid == "ioi-25") & (raw.k == 5), "m"] = np.inf  # not a cell of L
    raw = raw[~((raw.pid == "sva-20") & (raw.k > 5))]  # only small circuits
    raw = raw[~((raw.pid == "sva-21") & (raw.score == "path20") & (raw.k == 30))]
    raw = raw[~((raw.pid == "sva-22") & (raw.k == 5))]
    raw.loc[raw.index[raw.pid == "sva-23"][0], "none_m"] = 0.1
    why = ac.status(raw, run, ARMS)
    out = why[why != "included"].to_dict()
    assert out == {
        "ioi-20": "reversed gap",
        "ioi-21": "small gap",
        "ioi-22": "small gap",
        "ioi-23": "not finite",
        "ioi-24": "not finite",
        "ioi-59": "missing output",
        "sva-20": "missing circuit",
        "sva-21": "missing circuit",
        "sva-23": "endpoints disagree",
    }
    with pytest.raises(SystemExit, match="not in this run"):
        ac.status(raw, run.iloc[1:], ARMS)
    raw.loc[(raw.pid == "ioi-26") & (raw.k == 10), "family"] = "sva"  # would count twice
    with pytest.raises(SystemExit, match="ioi-26"):
        ac.status(raw, run, ARMS)


def test_an_included_prompt_with_a_hole_is_an_error():
    c = ac.losses(circuits(ARMS, FLAT))
    with pytest.raises(ValueError, match="every cell"):
        ac.wide(c[~((c.pid == "sva-20") & (c.score == "path20") & (c.k == 30))], ARMS)
    assert ac.losses(circuits(ARMS, FLAT).assign(m=np.inf)).loss.isna().all()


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
    r = ac.decide(d, own(d), 2000, alone=("a",))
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


def test_general_needs_a_family_that_is_not_there():
    d = frame({"c": np.full(60, 0.3)}, fams=("ioi", "factual"))
    r = ac.decide(d, own(d), 200).iloc[0]
    assert r.verdict == "matters" and not r.general


def test_bad_clusters_and_values_stop_the_bootstrap():
    d = frame({"c": np.linspace(0, 1, 30)})
    with pytest.raises(ValueError, match="cluster"):
        ac.decide(d, own(d).mask(np.arange(30) == 3), 100)
    with pytest.raises(ValueError, match="cluster"):
        ac.decide(d, own(d).iloc[::-1], 100)
    with pytest.raises(ValueError, match="finite"):
        ac.decide(d.mask(d == 1, np.inf), own(d), 100)


def test_families_keep_their_share_when_templates_differ_in_size():
    """Families are constant inside, so with fixed shares no resample can move the mean."""
    fam = ["ioi"] * 40 + ["sva"] * 13 + ["factual"] * 40
    ix = pd.MultiIndex.from_tuples(
        [(f"{f}-{i:02d}", f) for i, f in enumerate(fam)], names=["pid", "family"]
    )
    d = pd.DataFrame({"c": [{"ioi": 0.0, "sva": 1.0, "factual": 0.5}[f] for f in fam]}, ix)
    size = np.r_[np.arange(40), np.repeat([50, 51, 52], [9, 3, 1]), np.repeat([60, 61], [30, 10])]
    b = ac.boot_means(d, pd.Series(size, ix), 500)
    np.testing.assert_allclose(b, d.c.mean())


@pytest.mark.parametrize("edge", [0.05, -0.05])
def test_equivalence_at_the_margin_is_rarely_claimed(edge):
    """Bounded, skewed differences with a true mean ON the margin, families of 40, 13 and 40."""
    x = (0.8 * np.random.default_rng(5).beta(1, 3, (93, 400)) - 0.15) * np.sign(edge)  # mean .05
    fam = np.repeat(["ioi", "sva", "factual"], [40, 13, 40])
    ix = pd.MultiIndex.from_arrays([np.arange(93).astype(str), fam], names=["pid", "family"])
    d = pd.DataFrame(x, ix)
    r = ac.decide(d, own(d), 1000, alone=tuple(d))
    assert 0.02 < (r.p_same < 0.05).mean() < 0.1


def test_holm_also_corrects_equivalence():
    x = np.random.default_rng(6).normal(size=93)
    x = 0.021 + 0.14 * (x - x.mean()) / x.std()
    d = frame(dict.fromkeys("abcde", x))
    r = ac.decide(d, own(d), 4000, alone=("a",))
    assert r.verdict["a"] == "no difference worth having" and r.verdict["b"] != r.verdict["a"]


def density_scores(n=12, **cols):
    x = np.arange(float(n))
    d = {f"{w}_{r}": x for w in ("on1", "on10", "on50", "on90", "on99") for r in (0, 1)}
    d |= {f"exact_{w}": x for w in ("on1", "on10", "on50", "on90", "on99")}
    return pd.DataFrame(d | cols | {"pid": "a", "baseline": "resample"})


def pool_scores(**cols):
    """A pool of 40, all scores alike, and a sample: 10 pool features and 20 others, too weak."""
    x = np.arange(40.0)
    same = ("clean", "restore", "ends")
    d = {f"exact_{k}": x for k in same} | dict.fromkeys(("path20", "atp_base", "half"), x)
    d |= {"atp_clean": x, "graph_total": x, "layer": 0, "pos": 1, "feature": np.arange(40)}
    s = density_scores(40, **d | cols)
    far = s[:20].assign(feature=np.arange(100, 120), exact_clean=-1.0)
    return s, pd.concat([s[:10], far]).rename(columns={"exact_clean": "exact"})


def land_scores(folder, pid, **cols):
    for kind, d in zip(("scores", "sample"), pool_scores(**cols), strict=True):
        d.assign(pid=pid).to_parquet(folder / f"{pid}_{kind}.parquet")


def with_more(at="on50", **cols):
    """Eight draws at ``at``: the two of C and six named apart, and their mean."""
    x = np.arange(40.0)
    d = {f"{at}_0": x, f"{at}_1": x[::-1]} | {f"{at}x8_{r}": x * r for r in range(2, 8)}
    d |= {f"exact_{at}": (x + x[::-1]) / 2, f"exact_{at}x8": np.mean(list(d.values()), 0)}
    return d | cols


def test_density_rule():
    x, flat = np.arange(12.0), np.zeros(12)
    some = np.r_[x[:6], x[:5:-1]]
    pick = lambda **c: ac.pick_density(density_scores(**c), "resample")  # noqa: E731
    assert pick() == "on50"
    assert pick(on50_1=-x) == "on10"  # a tie goes to on10
    assert pick(on50_1=-x, on10_1=some) == "on90"
    assert pick(on50_1=-x, on10_1=-x, on90_1=-x) is None  # on1 and on99 agree and do not count
    with np.errstate(all="ignore"):
        assert pick(on50_1=flat, on10_1=flat) == "on90"  # undefined first, readable later
        two = [density_scores(), density_scores(on50_1=flat).assign(pid="b")]
        assert ac.pick_density(pd.concat(two), "resample") == "on50"  # (1 + 0) / 2
        two.append(density_scores(on50_1=flat).assign(pid="c"))
        assert ac.pick_density(pd.concat(two), "resample") == "on10"  # not the mean of one


def test_report_reads_the_planted_effects(capsys):
    level = FLAT | {("exact_on50", "signed"): 0.1, ("path20", "signed"): 0.4}
    raw = circuits(ARMS, level)
    raw.loc[raw.pid == "ioi-21", "full_m"] = 0.1
    out = report(raw, capsys)
    assert "small gap: 1 ['ioi-21']" in out and "included: 29" in out
    for name in ("context ", "cheap", "random"):  # above 0: the second score is better
        assert line(out, name).split()[-2] == "matters", line(out, name)
    assert "no difference worth having" in line(out, "sign")
    assert "no difference worth having" in line(out, "context, one end")
    src = ac.sources()
    assert src["ioi-20"] == "ioi-20" and "blimp" in src["sva-20"] and len(src) == 153


def test_graph_and_more_draws_are_secondary_contrasts(capsys):
    arms = arms_of(more=True)
    level = FLAT | {("graph_total", "signed"): 0.1, ("exact_on50x8", "signed"): 0.3}
    out = report(circuits(arms, level), capsys, more=True)
    assert "Holm over 11 secondary" in out
    assert line(out, "graph").split()[-2:-1] == ["matters"]  # above 0: the graph is better
    assert float(line(out, "graph").split()[1]) == pytest.approx(0.1)
    assert line(out, "more draws").split()[-2] == "opposite"  # 8 draws lose more than the ends
    short = report(circuits(arms, level), capsys)  # the zero baseline and the first pilot
    assert "Holm over 10 secondary" in short and "more draws" not in short
    assert "more draws" not in ac.contrasts(None, True) and len(ac.contrasts(None, True)) == 6
    gone = circuits(ARMS, FLAT)
    with pytest.raises(SystemExit, match="no prompt left"):  # promised and not there
        report(gone, capsys, more=True)
    half = pd.concat([gone[gone.pid != "ioi-20"], circuits(arms, level).query("pid == 'ioi-20'")])
    assert "missing circuit: 29" in report(half, capsys, more=True)


def test_unsigned_graph_is_beside_the_contrasts_and_not_in_holm(capsys):
    arms = [*ARMS, ("graph_influence", "abs")]
    raw = circuits(arms, FLAT | {("graph_influence", "abs"): 0.05})
    raw = raw[~((raw.pid == "ioi-20") & (raw.score == "graph_influence"))]
    out = report(raw, capsys)
    assert "included: 30" in out and "Holm over 10" in out
    row = out.split("not tested")[1].splitlines()[2].split()
    assert [float(v) for v in row[-4:]] == pytest.approx([29, 0.15, 0.15, 0.15])


def test_a_sixth_contrast_can_change_a_verdict():
    """The Holm family has the size it is said to have: one more null weakens the first p."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=60)
    d = {"a": 0.06 + 0.17 * (z - z.mean()) / z.std()}
    d |= {f"n{i}": rng.normal(0, 0.5, 60) for i in range(5)}
    five, six = (frame(dict(list(d.items())[:n])) for n in (5, 6))
    p = [ac.decide(x, own(x), 2000).p_zero["a"] for x in (five, six)]
    assert p[1] == pytest.approx(p[0] * 6 / 5)


def test_more_draws_are_checked_and_stay_out_of_the_density_rule():
    s = pool_scores(**with_more())[0]
    ac.check_more(s, "on50")
    assert ac.draws(s, "on50") == ["on50_0", "on50_1"] and "on50x8" not in ac.densities(s)
    old = s[[k for k in s if "x8" not in k]]
    assert ac.reliability(s, "on50").equals(ac.reliability(old, "on50"))
    assert ac.ceiling(ac.ends(s)).equals(ac.ceiling(ac.ends(old)))
    assert ac.pick_density(s, "resample") == ac.pick_density(old, "resample") == "on10"
    for bad in (
        {"exact_on50x8": np.zeros(40)},
        {"on50x8_7": np.ones(40)},
        {"on50x8_7": np.nan},
        {"on50_1": -s.on50_1},
    ):
        with pytest.raises(SystemExit, match="is not the mean"):
            ac.check_more(s.assign(**bad), "on50")
    with pytest.raises(SystemExit, match="on50x8_7"):
        ac.check_more(s.drop(columns="on50x8_7"), "on50")


def test_diagnostics_read_planted_sets():
    x = np.arange(40.0)
    ends = np.where(x < 10, x + 100, x)  # its top 10 is the other scores' last 10
    s, sample = pool_scores(exact_ends=ends, graph_total=-x, on50_1=np.roll(x, 5))
    s = s.assign(family="ioi")
    o = ac.overlaps(s, "on50", False)["all"]
    assert [o["ends, on50", k] for k in (10, 20, 30)] == pytest.approx([0, 0.5, 2 / 3])
    assert [o["two single draws", k] for k in (10, 20)] == pytest.approx([0.5, 0.75])
    assert o["chance", 10] == 0.25
    more = pool_scores(**with_more())[0].assign(family="ioi")
    assert ("ends, on50x8", 10) in ac.overlaps(more, "on50", True).index
    g = ac.graph_agreement(s, sample)["ioi"]
    assert g["atp_clean", "pool"] == pytest.approx(1) and g["graph_total", "pool"] == -1
    # pool effects 0..39: the 10th is 30, the 20th 20, the 30th 10; the 10 pool rows never count
    exact = np.r_[np.full(10, 99.0), 35, 30, 25, 15, np.zeros(16)]
    sizes = pd.DataFrame({"n_cand": {"a": 300}})
    v = ac.coverage(s, sample.assign(exact=exact), sizes).loc["ioi"]
    assert v.above.tolist() == [1, 3, 4] and (v.outside == 20).all()
    assert v["missed per prompt"].tolist() == [10, 30, 40]
    assert v.share.tolist() == pytest.approx([0.05, 0.15, 0.2])
    with pytest.raises(SystemExit, match="no finite"):
        ac.graph_agreement(s.assign(graph_total=np.nan), sample)
    with pytest.raises(SystemExit, match="no finite"):
        ac.coverage(s, sample.assign(exact=np.nan), sizes)


def moved(raw, arm, by):
    """``raw`` with the loss of ``arm`` changed by ``by(family, kind)`` and a little noise."""
    raw, rng = raw.copy(), np.random.default_rng(1)
    noise = dict(zip(sorted(set(raw.pid)), rng.normal(0, 0.02, raw.pid.nunique()), strict=True))
    for i in raw.index[(raw.score == arm[0]) & (raw.sign == arm[1])]:
        f, kind, pid = raw.loc[i, ["family", "kind", "pid"]]
        raw.loc[i, "m"] += 2 * (by(f, kind) + noise[pid]) * (-1 if kind == "keep" else 1)
    return raw


@pytest.mark.parametrize(
    ("by", "word"),
    [
        (lambda f, kind: 0.1 if kind == "keep" else -0.1, ac.AVERAGE),
        (lambda f, kind: {"ioi": 0.12, "factual": -0.12}.get(f, 0), ac.AVERAGE),
        (lambda f, kind: {"ioi": 0.1, "factual": -0.04, "sva": -0.04}[f], ac.AVERAGE),
        (lambda f, kind: 0.0, "no difference worth having"),
        (lambda f, kind: 0.1, "opposite"),
    ],
    ids=["halves cancel", "families cancel", "one family", "honest null", "a difference stays"],
)
def test_a_null_whose_parts_differ_is_only_an_average(capsys, by, word):
    level = dict.fromkeys(ARMS, 0.4) | {("random", "abs"): 0.9}
    out = report(moved(circuits(ARMS, level), ("exact_on50", "signed"), by), capsys)
    assert word in line(out, "context ")
    template = out.split("templates (robustness) resampled")[1].splitlines()
    assert word in next(x for x in template if x.startswith("context "))
    assert ac.AVERAGE not in line(out, "sign")  # another contrast is judged on its own parts


def test_context_on_each_half_is_tested(capsys):
    level = dict.fromkeys(ARMS, 0.4) | {("random", "abs"): 0.9}
    half = moved(
        circuits(ARMS, level),
        ("exact_on50", "signed"),
        lambda f, kind: -0.1 if kind == "keep" else 0.1,
    )
    out = report(half, capsys)
    assert "matters" in line(out, "context, keep")
    assert "opposite" in line(out, "context, remove")
    split = out.split("parts of each contrast")[1].split("by family")[0]
    assert split.count("keep") == split.count("context, keep") + 8 + 1  # its own row, families only
    # every remove loss at the cap: lost for the remove contrast, half for the whole, none for keep
    raw = circuits(ARMS, level)
    raw.loc[(raw.kind == "remove") & raw.score.isin(["exact_ends", "exact_on50"]), "m"] = 9
    out = report(raw, capsys)
    lost = [float(line(out, f"context{x}").split()[-1]) for x in (" ", ", keep", ", remove")]
    assert lost == [0.5, 0, 1] and ac.WITHHELD in line(out, "context, remove")


def test_matched_end_takes_each_half_from_its_own_end(capsys):
    level = dict.fromkeys(ARMS, 0.4) | {("random", "abs"): 0.9}
    raw = circuits(ARMS, level)
    raw = moved(raw, ("exact_restore", "signed"), lambda f, k: -0.2 if k == "keep" else 0.5)
    raw = moved(raw, ("exact_clean", "signed"), lambda f, k: -0.1 if k == "remove" else 0.5)
    out = report(raw, capsys)
    for k, want in (("keep", -0.2), ("remove", -0.1)):
        row = line(out, f"matched end, {k}")
        assert "opposite" in row and abs(float(row.split()[3]) - want) < 0.02
    gone = raw[~((raw.score == "exact_restore") & (raw.pid == "ioi-20"))]
    assert "missing circuit: 1 ['ioi-20']" in report(gone, capsys)


def every_k(c):
    """``c`` at every size the sweep stores."""
    more = [c[c.k == 30].assign(k=k) for k in ac.KS if k not in set(c.k)]
    return pd.concat([c, *more], ignore_index=True)


def test_matching_is_the_two_ends_swapped(capsys):
    """Ends that are equally good on both uses: no matching, though both beat the interior."""
    level = dict.fromkeys(ARMS, 0.2) | {("exact_on50", "signed"): 0.4, ("random", "abs"): 0.9}
    raw = circuits(ARMS, level)
    out = report(raw, capsys)
    assert "opposite" in line(out, "matched end, keep") and "no diff" in line(out, "matching")
    raw = moved(raw, ("exact_clean", "signed"), lambda f, k: 0.2 if k == "keep" else 0.0)
    out = report(raw, capsys)
    row = line(out, "matching ")
    assert "matters" in row and abs(float(row.split()[1]) - 0.1) < 0.02
    for k, want in (("keep", 0.2), ("remove", 0.0)):  # each half with its own interval
        mean, lo, hi = map(float, line(out, f"matching, {k}").split()[2:5])
        assert abs(mean - want) < 0.02 and lo <= mean <= hi


def test_views_change_one_thing_at_a_time():
    level = dict.fromkeys(ARMS, 0.4) | {("exact_ends", "signed"): 0.5}
    c = every_k(circuits(ARMS, level).assign(none_kl=2.0))
    c.loc[(c.k == 5) & (c.score == "exact_ends"), "m"] = 1.0
    c.loc[c.pid == "ioi-20", "none_kl"] = 0.05  # no gap in KL on one prompt
    c.loc[c.pid == "sva-20", ["full_dld", "none_dld"]] = [0.0, 2.0]  # reversed for dld
    other = c.score == "exact_ends"
    c.loc[other, "dld"] = np.where(c.kind[other] == "keep", 1.6, 0.4)  # loss .2, below .4
    out = ac.views(ac.losses(c), "on50", 50)
    row = {}
    for x in out.splitlines()[1:]:
        if "context" in x:
            name = x.split("context")[0].strip()
            row[name] = [float(v) for v in x.split("context")[1].split()]
    assert row["as in D11"][0] == row["kl"][0] == 0.1 and row["dld"][0] == -0.2
    assert [row[k][3] for k in ("as in D11", "kl", "dld", "m, prompts of dld")] == [30, 29, 29, 29]
    assert "measure flag, dld: YES" in out and "measure flag, kl: no" in out
    assert "on90: NOT AVAILABLE" in out and set(row) >= {f"K = {k}" for k in ac.KS}


def test_failed_prompts_are_read_from_d11b():
    text = '## D11. x\n```json\n{"failed": {"clt": {"a": "no"}}}\n```\n'
    w = pd.Series({"a": "ioi", "b": "sva"})
    assert ac.failures(text, "clt", w) == {}
    text += '## D11b. y\n```json\n{"failed": {"clt": {"b": "out of memory, 3 tries"}}}\n```\n'
    assert ac.failures(text, "clt", w) == {"b": "out of memory, 3 tries"}
    assert ac.failures(text, "plt", w) == {}
    with pytest.raises(SystemExit, match="not in this run"):
        ac.failures(text, "clt", w[:1])


def test_a_note_after_the_lock_does_not_touch_d11():
    import context_sweep as cs

    d11 = "## D11. x\ntext\n"
    assert cs.d11_section(d11 + "\n## D11b. later\nmore\n") == cs.d11_section(d11)


def test_parts_are_corrected_and_need_the_margin():
    fams = np.repeat(["ioi", "sva", "factual"], 20)
    ix = pd.MultiIndex.from_arrays([[f"{f}-{i}" for i, f in enumerate(fams)], fams])
    x = pd.DataFrame({"c": np.random.default_rng(0).normal(0, 0.01, 60)}, ix)
    x = x.rename_axis(["pid", "family"])
    small = x + 0.03  # far from 0, but under the margin
    r = ac.parts(small, {"keep": small}, 500)
    assert (r.p_holm < 0.05).all() and not r.differs.any()
    assert list(r.loc["c"].index) == ["ioi", "sva", "factual", "keep"]
    assert np.isclose(r.p_holm.min(), 4 * 2 / 501)  # Holm over the four parts
    big = (x + 0.2).drop([k for k in x.index if k[1] == "sva" and k[0] != "sva-20"])
    r = ac.parts(big.drop([k for k in big.index if k[1] == "ioi"]), {}, 500).loc["c"]
    assert list(r.differs) == [False, False, True]  # no ioi, one sva: not tested, but counted
    assert np.isclose(r.p_holm["factual"], 3 * 2 / 501)


def test_an_insensitive_loss_is_said_before_a_part_that_differs():
    r = pd.DataFrame({"verdict": ["no difference worth having", "matters"]}, ["a", "b"])
    flag = pd.DataFrame(
        {"differs": [True, False, True]},
        pd.MultiIndex.from_tuples(
            [("a", "ioi"), ("a", "sva"), ("b", "ioi")], names=["contrast", "part"]
        ),
    )
    assert list(ac.average_only(r, flag).verdict) == [ac.AVERAGE, "matters"]
    deaf = ac.withhold(r, pd.Series({"a": 0.6, "b": 0.6}), "matters")
    assert list(ac.average_only(deaf, flag).verdict) == [ac.WITHHELD, "matters"]


def test_unreadable_context_gets_no_verdict(capsys):
    out = report(circuits(ARMS, FLAT), capsys, where=None)
    assert "UNREADABLE" in out and "under other losses" not in out
    assert "context, keep" not in out and "Holm over 6" in out
    assert not any(x.startswith("context ") and "one end" not in x for x in out.splitlines())
    assert "no difference worth having" in line(out, "sign")


def test_no_equivalence_from_an_insensitive_loss(capsys):
    deaf = report(circuits(ARMS, dict.fromkeys(ARMS, 0.2)), capsys)  # random is as good
    assert ac.WITHHELD in line(deaf, "context ") and "no difference" not in deaf
    capped = FLAT | {("exact_ends", "signed"): 0.2, ("exact_clean", "abs"): 1.5}
    capped |= {("exact_clean", "signed"): 1.1}  # other raw losses, the same capped ones
    out = report(circuits(ARMS, capped), capsys)
    assert ac.WITHHELD in line(out, "sign") and "no difference" in line(out, "context ")
    lost = pd.Series({"c": 0.5})
    r = pd.DataFrame({"verdict": ["no difference worth having"]}, index=["c"])
    assert ac.withhold(r, lost, "matters").verdict["c"] == "no difference worth having"
    assert ac.withhold(r, lost + 0.01, "matters").verdict["c"] == ac.WITHHELD
    assert ac.withhold(r.assign(verdict="matters"), lost + 1, "opposite").verdict["c"] == "matters"


def test_unfinished_run_stops_only_the_test_split(capsys):
    raw = circuits(ARMS, FLAT)
    run = run_of(raw, "ioi-59")
    assert "missing output: 1 ['ioi-59']" in report(raw, capsys, run=run)
    with pytest.raises(SystemExit, match="not finished"):
        report(raw, capsys, run=run, final=True)


def test_endpoints_and_other_losses():
    raw = circuits(ARMS, FLAT | {("exact_on50", "signed"): 0.1})
    raw.loc[raw.family == "sva", "reach_m"] = 0.2  # too close to the empty circuit for ``reach``
    c = ac.losses(raw)
    e = ac.endpoints(c)
    assert e.prompts["ioi"].to_dict() == {"any length": 10, "other length": 5, "same length": 5}
    np.testing.assert_allclose(e.R["ioi"], 0.25)
    np.testing.assert_allclose(e.R["sva"], 0.9)
    assert (e.donors == 3).all() and e["most used"]["ioi", "any length"] == 4
    s = ac.sensitivity(c, {"context": ac.contrasts("on50")["context"]}, ARMS, 200)
    np.testing.assert_allclose(s["mean"][["as in D11", "keep", "remove", "uncapped"]], 0.1)
    assert s.prompts["keep against reach"] == s.prompts["keep, reach prompts"] == 20
    # keep values 1.6 and 1.8 against reach 1.5: losses .1 / 1.5 and .3 / 1.5
    np.testing.assert_allclose(s["mean"]["keep against reach"], (0.1 - 0.3) / 1.5)


def test_saturation_is_shown_by_family_kind_and_k(capsys):
    raw = circuits(ARMS, FLAT)
    bad = (raw.family == "sva") & (raw.score == "exact_ends") & (raw.kind == "keep") & (raw.k == 10)
    raw.loc[bad, "m"] = -1.0
    part = report(raw, capsys).split("raw losses >= 1")[1].split("prompts resampled")[0]
    rows = [x.split() for x in part.splitlines() if "exact_ends" in x]
    rows = [[float(v) for v in r[-6:]] for r in rows]
    assert [r for r in rows if any(r)] == [[0.33, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]  # all, sva


def test_constant_draws_lower_the_ceiling():
    e = pd.DataFrame({"pid": ["a", "b"], "baseline": "zero", "where": "on50"})
    assert ac.ceiling(e.assign(agree=[1, np.nan])).ceiling.iloc[0] == pytest.approx(0.5**0.5)


def settings(**new):
    import context_sweep as cs

    run = {"dict": "gemma2_clt", "split": "dev", "per_family": 2, "revisions": {}, "libs": {}}
    return dict.fromkeys(cs.SETTINGS) | run | new


def test_manifest_comes_from_the_settings(tmp_path):
    (tmp_path / "run_0of2.json").write_text(json.dumps(settings()))
    (tmp_path / "run_1of2.json").write_text(json.dumps(settings(chunk=4)))
    run, wanted = ac.manifest(tmp_path)
    assert run["split"] == "dev" and wanted["sva-01"] == "sva" and len(wanted) == 6
    old = {k: v for k, v in settings().items() if k != "greedy"}  # older than one of the settings
    for i in (0, 1):
        (tmp_path / f"run_{i}of2.json").write_text(json.dumps(old))
    assert "greedy" not in ac.manifest(tmp_path)[0]
    for other in ({"draws": 3}, {"revisions": {"gpt2": "a"}}, {"libs": {"torch": "2.8"}}):
        (tmp_path / "run_1of2.json").write_text(json.dumps(settings(**other)))
        with pytest.raises(SystemExit, match="one run"):
            ac.manifest(tmp_path)


def test_test_split_analysis_is_gated_by_the_split_not_the_name(monkeypatch, tmp_path):
    import context_sweep as cs

    def main(*args):
        monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), *args])
        with pytest.raises(SystemExit) as e:
            ac.main()
        return str(e.value)

    (tmp_path / "run_0of1.json").write_text(json.dumps(settings(split="test")))
    assert main("--where", "on10") == main("--boot", "500") == "2"

    def refuse():
        raise SystemExit("no stamp")

    monkeypatch.setattr(cs, "check_frozen", refuse)
    assert main() == "no stamp"
    monkeypatch.setattr(cs, "check_frozen", dict)  # frozen, but not the 93 prompts D11 approves
    ok = dict.fromkeys(cs.SETTINGS) | {"per_family": 100}
    revs, libs = {"m": "abc"}, {"torch": "2.9"}
    block = {"settings": ok, "revisions": {"gemma2_clt": revs}, "libs": libs}
    block["analysis"] = {"primary": "zero"}
    monkeypatch.setattr(cs, "d11_config", lambda text: block)
    monkeypatch.setattr(cs, "d11_section", lambda text: text)
    assert "not the run D11 approves" in main()
    run = settings(split="test", per_family=100, revisions=revs, libs=libs)
    block["shards"] = {"gemma2_clt": 12}
    ps = cs.prompts("test", 100)
    every = pd.Series({p["pid"]: p["family"] for p in ps})
    how, wanted = ac.approved(run, every)
    assert how == {"primary": "zero"} and wanted.equals(every) and len(every) == 93
    for bad in ({"revisions": {"m": "other"}}, {"libs": {"torch": "2.8"}}):
        with pytest.raises(SystemExit, match="not the ones D11 names"):
            ac.approved(run | bad, every)
    block["shards"] = {"gemma2_clt": 5}  # exactly what context_sweep.py runs with --shard i 12
    _, wanted = ac.approved(run, every)
    assert set(wanted.index) == {p["pid"] for i in range(5) for p in ps[i::12]}
    assert set(wanted) == {"ioi", "sva", "factual"} and len(wanted) == 40
    for bad in ({}, {"gemma2_plt": 5}, *({"gemma2_clt": m} for m in (0, 13, 5.0, None, "5"))):
        block["shards"] = bad
        with pytest.raises(SystemExit, match="must name the shards"):
            ac.approved(run, every)


def test_a_subsample_is_judged_on_its_own_prompts(monkeypatch, tmp_path, capsys):
    """main() on a test folder with m = 1 of 12: complete without the other shards; a missing prompt
    of shard 0 or one of another shard stops it."""
    import context_sweep as cs

    env = {"revisions": {}, "libs": {}}
    run = settings(split="test", per_family=100, dict="gemma2_plt", more_draws=8, more_at="on50")
    (tmp_path / "run_0of12.json").write_text(json.dumps(run))
    block = env | {"revisions": {"gemma2_plt": {}}, "shards": {"gemma2_plt": 1}}
    block["settings"] = {k: run[k] for k in (*cs.SETTINGS, "per_family")}
    block["analysis"] = {"primary": "resample", "where": "on50", "boot": 200}
    monkeypatch.setattr(cs, "check_frozen", dict)
    monkeypatch.setattr(cs, "d11_config", lambda text: block)
    monkeypatch.setattr(cs, "d11_section", lambda text: text)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path)])
    failed = {}
    monkeypatch.setattr(ac, "failures", lambda *a: failed)
    level = FLAT | {("exact_restore", "signed"): 0.3, ("atp_base", "signed"): 0.3}
    level |= {(f"exact_{w}", "signed"): 0.2 for w in ("on1", "on10", "on50", "on90", "on99")}
    level["exact_on50x8", "signed"] = 0.2
    one = circuits(list(level), level, 3).assign(n_cand=90, n_background=1, n_pool=40, t_x=0.0)

    one = every_k(one.assign(n_cand=30))
    one = one[one.k <= 40]  # a pool of 40 has no larger circuits
    one = pd.concat([one, one.assign(baseline="zero")])

    def land(p):
        c = one[one.family == p["family"]].assign(pid=p["pid"])
        c.to_parquet(tmp_path / f"{p['pid']}_circuits.parquet")
        land_scores(tmp_path, p["pid"], **with_more())
        for kind in ("scores", "sample"):
            f = tmp_path / f"{p['pid']}_{kind}.parquet"
            d = pd.read_parquet(f)
            pd.concat([d.assign(baseline=b) for b in ("resample", "zero")]).to_parquet(f)

    ps = cs.prompts("test", 100)
    for p in ps[1::12] + ps[::12]:
        land(p)
    with pytest.raises(SystemExit, match="not of it"):
        ac.main()
    for p in ps[1::12]:  # also when only its circuits are there
        (tmp_path / f"{p['pid']}_scores.parquet").unlink()
    with pytest.raises(SystemExit, match="not of it"):
        ac.main()
    for p in ps[1::12]:
        for f in tmp_path.glob(f"{p['pid']}_*"):
            f.unlink()
    capsys.readouterr()
    ac.main()
    out = capsys.readouterr().out
    assert "Holm over 11" in out  # and a test run without the eight draws never gets five
    (tmp_path / "run_0of12.json").write_text(json.dumps(run | {"more_draws": None}))
    with pytest.raises(SystemExit, match="not the run D11 approves"):
        ac.main()
    (tmp_path / "run_0of12.json").write_text(json.dumps(run))
    assert "8 of 93 prompts" in out and "included: 8" in out and "missing output" not in out
    failed[ps[12]["pid"]] = "x"
    with pytest.raises(SystemExit, match="that have output"):
        ac.main()
    failed.clear()
    f = tmp_path / f"{ps[12]['pid']}_circuits.parquet"
    whole = pd.read_parquet(f)
    whole[whole.baseline != "zero"].to_parquet(f)  # the other baseline is not whole
    capsys.readouterr()
    with pytest.raises(SystemExit, match="not finished: 1"):
        ac.main()
    whole.iloc[1:].to_parquet(f)
    with pytest.raises(SystemExit, match="damaged"):
        ac.main()
    assert "loss" not in capsys.readouterr().out
    whole.to_parquet(f)
    failed.clear()
    for f in tmp_path.glob(f"{ps[12]['pid']}_*"):
        f.unlink()
    capsys.readouterr()
    with pytest.raises(SystemExit, match="not finished: 2"):
        ac.main()
    assert "loss" not in capsys.readouterr().out  # no look at a part of the run
    failed[ps[12]["pid"]] = "x"
    ac.main()
    assert "failed, see D11b: 1" in capsys.readouterr().out
    monkeypatch.setattr(ac, "MAX_FAILED", 0)
    with pytest.raises(SystemExit, match="no verdict for this dictionary"):
        ac.main()
    failed.clear()
    sha = {"D11": "a", "experiments/context_sweep.py": "b", "experiments/analyze_context.py": "c"}
    at = {"d11": {"sha256": sha}}
    monkeypatch.setattr(cs, "check_frozen", lambda: {"sha256": sha | {"D11": "changed"}})
    with pytest.raises(SystemExit, match="another D11"):
        ac.approved(run | at, pd.Series(dtype=object))
    monkeypatch.setattr(
        cs, "check_frozen", lambda: {"sha256": sha | {"experiments/analyze_context.py": "new"}}
    )
    ac.approved(run | at, pd.Series({p["pid"]: p["family"] for p in ps}))
    assert "analysis file changed" in capsys.readouterr().out


def test_whole_analysis_on_a_dev_folder(monkeypatch, tmp_path, capsys):
    """main() end to end: P by the rule on the finished pilot, refused on an unfinished one."""
    pids = ["ioi-00", "ioi-01", "sva-00", "sva-01", "factual-00", "factual-01"]
    level = FLAT | {("exact_restore", "signed"): 0.3, ("atp_base", "signed"): 0.3}
    level |= {(f"exact_{w}", "signed"): 0.2 for w in ("on1", "on10", "on50", "on90", "on99")}
    c = circuits(list(level), level, 6)
    c["pid"] = c.pid.str.replace("-2", "-0")
    c = c.assign(n_cand=90, n_background=1, n_pool=40, t_x=0.0)
    for pid in pids:
        c[c.pid == pid].to_parquet(tmp_path / f"{pid}_circuits.parquet")
        land_scores(tmp_path, pid, on50_1=-np.arange(40.0))
    (tmp_path / "run_0of1.json").write_text(json.dumps(settings()))
    monkeypatch.setattr(ac, "d10_gap", lambda s, d: None)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--boot", "200"])
    ac.main()
    out = capsys.readouterr().out
    assert "D11, resample, context on10" in out and "included: 6" in out
    (tmp_path / "sva-01_scores.parquet").unlink()
    with pytest.raises(SystemExit, match="finished pilot"):
        ac.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--boot", "200", "--where", "on50"])
    ac.main()
    assert "missing output: 1 ['sva-01']" in capsys.readouterr().out


def test_density_rule_refuses_a_missing_draw():
    with pytest.raises(SystemExit, match="on90"):
        ac.pick_density(density_scores().drop(columns="on90_1"), "resample")
    with pytest.raises(SystemExit, match="on10"):
        ac.pick_density(density_scores(on10_1=np.full(12, np.nan)), "resample")


def test_whole_analysis_with_more_draws(monkeypatch, tmp_path, capsys):
    """The settings promise the eight draws: read on the donor baseline, absent on zero, refused at
    another density or when the scores do not have them."""
    pids = ["ioi-00", "sva-00", "factual-00"]
    level = FLAT | {("exact_on50x8", "signed"): 0.2, ("atp_base", "signed"): 0.3}
    level |= {(f"exact_{w}", "signed"): 0.2 for w in ("restore", "on1", "on10", "on90", "on99")}
    c = circuits(list(level), level, 3).assign(n_cand=90, n_background=1, n_pool=40, t_x=0.0)
    c["pid"] = c.pid.str.replace("-2", "-0")
    c = pd.concat([c, c[c.score != "exact_on50x8"].assign(baseline="zero")])
    s, sample = pool_scores(**with_more())
    blank = {k: np.nan for k in s if "x8" in k}
    s = pd.concat([s, s.assign(baseline="zero", **blank)])
    sample = pd.concat([sample, sample.assign(baseline="zero")])
    for pid in pids:
        for kind, d in (("scores", s), ("sample", sample), ("circuits", c[c.pid == pid])):
            d.assign(pid=pid).to_parquet(tmp_path / f"{pid}_{kind}.parquet")
    monkeypatch.setattr(ac, "d10_gap", lambda s, d: None)

    def main(*args, **new):
        run = settings(per_family=1, more_draws=8, more_at="on50") | new
        (tmp_path / "run_0of1.json").write_text(json.dumps(run))
        monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--boot", "200", *args])
        ac.main()
        return capsys.readouterr().out

    out = main("--where", "on50")
    assert "Holm over 11" in out and "ends, on50x8" in out and "included: 3" in out
    out = main("--where", "on50", "--baseline", "zero")
    assert "Holm over 10" in out and "ends, on50x8" not in out and "included: 3" in out
    for args, new in ((("--where", "on10"), {}), (("--where", "on50"), {"more_draws": 4})):
        with pytest.raises(SystemExit, match="not 8 at"):
            main(*args, **new)
    s[s.baseline == "zero"].assign(pid="ioi-00").to_parquet(tmp_path / "ioi-00_scores.parquet")
    assert "missing output: 1 ['ioi-00']" in main("--where", "on50")  # its donor scores are gone
    s.drop(columns="on50x8_3").assign(pid="ioi-00").to_parquet(tmp_path / "ioi-00_scores.parquet")
    with pytest.raises(SystemExit, match="is not the mean"):
        main("--where", "on50")
