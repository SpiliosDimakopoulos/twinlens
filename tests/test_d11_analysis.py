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
    return pd.DataFrame(rows)


def arms_of(where="on50"):
    return list(dict.fromkeys(x for p in ac.contrasts(where).values() for x in p))


ARMS = arms_of()
FLAT = dict.fromkeys(ARMS, 0.2) | {("random", "abs"): 0.8}


def run_of(raw, *more):
    return pd.Series({pid: pid.split("-")[0] for pid in [*sorted(set(raw.pid)), *more]})


def report(raw, capsys, where="on50", final=False, run=None):
    ac.report_d11(raw, run_of(raw) if run is None else run, "resample", where, 300, final)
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


def density_scores(**cols):
    x = np.arange(12.0)
    d = {f"{w}_{r}": x for w in ("on1", "on10", "on50", "on90", "on99") for r in (0, 1)}
    d |= {f"exact_{w}": x for w in ("on1", "on10", "on50", "on90", "on99")}
    return pd.DataFrame(d | cols | {"pid": "a", "baseline": "resample"})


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


def test_unreadable_context_gets_no_verdict(capsys):
    out = report(circuits(ARMS, FLAT), capsys, where=None)
    assert "UNREADABLE" in out and "under other losses" not in out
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
    run = settings(split="test", per_family=100, dict="gemma2_plt")
    (tmp_path / "run_0of12.json").write_text(json.dumps(run))
    block = env | {"revisions": {"gemma2_plt": {}}, "shards": {"gemma2_plt": 1}}
    block["settings"] = dict.fromkeys(cs.SETTINGS) | {"per_family": 100}
    block["analysis"] = {"primary": "resample", "where": "on50", "boot": 200}
    monkeypatch.setattr(cs, "check_frozen", dict)
    monkeypatch.setattr(cs, "d11_config", lambda text: block)
    monkeypatch.setattr(cs, "d11_section", lambda text: text)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path)])
    x = np.arange(12.0)
    level = FLAT | {("exact_restore", "signed"): 0.3, ("atp_base", "signed"): 0.3}
    level |= {(f"exact_{w}", "signed"): 0.2 for w in ("on1", "on10", "on50", "on90", "on99")}
    one = circuits(list(level), level, 3).assign(n_cand=9, n_background=1, n_pool=12, t_x=0.0)
    more = dict.fromkeys(("exact_clean", "exact_restore", "path20", "atp_base", "half"), x)

    def land(p):
        c = one[one.family == p["family"]].assign(pid=p["pid"])
        c.to_parquet(tmp_path / f"{p['pid']}_circuits.parquet")
        density_scores(**more).assign(pid=p["pid"]).to_parquet(
            tmp_path / f"{p['pid']}_scores.parquet"
        )

    ps = cs.prompts("test", 100)
    for p in ps[1::12] + ps[::12]:
        land(p)
    with pytest.raises(SystemExit, match="not in this run"):
        ac.main()
    for p in ps[1::12]:  # also when only its circuits are there
        (tmp_path / f"{p['pid']}_scores.parquet").unlink()
    with pytest.raises(SystemExit, match="not in this run"):
        ac.main()
    for p in ps[1::12]:
        for f in tmp_path.glob(f"{p['pid']}_*"):
            f.unlink()
    capsys.readouterr()
    ac.main()
    out = capsys.readouterr().out
    assert "8 of 93 prompts" in out and "included: 8" in out and "missing output" not in out
    for f in tmp_path.glob(f"{ps[12]['pid']}_*"):
        f.unlink()
    with pytest.raises(SystemExit, match="not finished"):
        ac.main()


def test_whole_analysis_on_a_dev_folder(monkeypatch, tmp_path, capsys):
    """main() end to end: P by the rule on the finished pilot, refused on an unfinished one."""
    pids = ["ioi-00", "ioi-01", "sva-00", "sva-01", "factual-00", "factual-01"]
    x = np.arange(12.0)
    level = FLAT | {("exact_restore", "signed"): 0.3, ("atp_base", "signed"): 0.3}
    level |= {(f"exact_{w}", "signed"): 0.2 for w in ("on1", "on10", "on50", "on90", "on99")}
    c = circuits(list(level), level, 6)
    c["pid"] = c.pid.str.replace("-2", "-0")
    c = c.assign(n_cand=9, n_background=1, n_pool=12, t_x=0.0)
    more = dict.fromkeys(("exact_clean", "exact_restore", "path20", "atp_base", "half"), x)
    for pid in pids:
        c[c.pid == pid].to_parquet(tmp_path / f"{pid}_circuits.parquet")
        s = density_scores(on50_1=-x, **more).assign(pid=pid)
        s.to_parquet(tmp_path / f"{pid}_scores.parquet")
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
