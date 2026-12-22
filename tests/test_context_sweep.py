"""The context sweep end to end on the tiny PLT and CLT, and the guard on the test split."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("circuit_tracer")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import analyze_context as ac  # noqa: E402
import context_sweep as cs  # noqa: E402
from test_ct import PROMPT, TARGET, special_ids, tiny_clt, tiny_llama  # noqa: E402

from twinlens.ct.audit import real_model  # noqa: E402
from twinlens.ct.fast import Intervener  # noqa: E402
from twinlens.ct.gates import Gates, activations_at, path_gradient  # noqa: E402

DONORS = [torch.tensor([0, 7, 4, 1, 2, 5, 6, 8]), torch.tensor([0, 7, 1])]
ARGS = {
    "max_nodes": None,
    "batch_size": 64,
    "nominate": 3,
    "densities": [0.1, 0.5],
    "draws": 2,
    "sample": 5,
    "chunk": 16,
}
ARGS |= {"more_draws": 4, "more_at": "on90"}
ARGS |= {"greedy": 5, "baselines": ["zero", "resample"], "check": True, "d10": None}


def metric(lg):
    return lg[:, TARGET] - lg.mean(-1)


@pytest.fixture(scope="module", params=["plt", "clt"])
def model(request):
    m = tiny_llama() if request.param == "plt" else tiny_clt()
    with special_ids(m, [0]):
        yield m


def feats_of(model):
    _, acts = model.get_activations(PROMPT)
    return [tuple(f) for f in acts.nonzero().tolist() if f[1] > 0]


def test_run_prompt(model):
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    res = cs.run_prompt(model, p | {"donors": DONORS}, SimpleNamespace(**ARGS))
    s, c = res["scores"], res["circuits"]
    assert set(s.baseline) == set(c.baseline) == {"zero", "resample"}
    num = s[[k for k in s if "x4" not in k]].select_dtypes("number")  # x4: donor baseline only
    assert np.isfinite(num.to_numpy()).all()
    assert np.isfinite(c[["m", "dld", "kl"]].to_numpy()).all()
    assert (s[s.baseline == "zero"].base == 0).all() and (
        s[s.baseline == "resample"].base != 0
    ).any()
    for w in ("on10", "on50", "on90"):
        both = s[[f"{w}_0", f"{w}_1"]].mean(axis=1)
        np.testing.assert_allclose(s[f"exact_{w}"], both, rtol=1e-5)
        assert f"exact_{w}" in set(c.score)
    assert {"greedy", "layer_ig5", "eapig_inputs"} <= set(c.score)
    assert "half" in s and "half" not in set(c.score)  # a measurement, not a ranking
    # the analysis reads what the sweep writes
    e = ac.ends(s)
    assert ac.densities(s) == ["on10", "on50", "on90"] and len(e) == 6
    assert np.isfinite(e.fit).all()
    assert {"pid", "baseline", "50%"} <= set(ac.midpoint(s))
    assert len(ac.paired(c.assign(loss=c.m), "exact_clean", "exact_on10"))
    assert (c.donor_n_pos == len(PROMPT)).all()  # the equal-length donor wins
    assert not s.nominated_by.str.contains("random|exact").any()


def test_donor_only_features_are_background(model):
    """Off = the whole donor run; its own features are never ranked, sampled or put in a circuit."""
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    args = SimpleNamespace(**ARGS | {"greedy": 0, "nominate": 1000, "sample": 1000})
    res = cs.run_prompt(model, p | {"donors": DONORS[:1]}, args)
    feats = feats_of(model)
    _, emb = activations_at(model, DONORS[0], feats[:0])
    run = cs.active_under(model, PROMPT, emb)
    extra = sorted(set(run) - set(feats))
    assert extra  # else this test says nothing
    assert set(run) == set(cs.active_under(model, DONORS[0], emb))
    for kind in ("scores", "sample"):
        got = res[kind].query("baseline == 'resample'")[["layer", "pos", "feature"]]
        assert set(map(tuple, got.to_numpy().tolist())) == set(feats)
    c = res["circuits"].set_index("baseline")
    assert (c.n_background["resample"] == len(extra)).all() and (c.n_background["zero"] == 0).all()
    np.testing.assert_allclose(c.reach_m["zero"], c.full_m["zero"], atol=1e-5)
    # the empty circuit against the reference engine, every feature of either run at donor values
    both = feats + extra
    values = torch.tensor([[run.get(f, 0.0) for f in both]])
    some = values.clone()
    some[0, : len(feats)] = torch.nan
    ref = metric(Intervener(model, PROMPT, both).run(torch.cat([values, some])))
    assert c.none_m["resample"].iloc[0] == pytest.approx(float(ref[0]), abs=1e-3)
    assert c.reach_m["resample"].iloc[0] == pytest.approx(float(ref[1]), abs=1e-3)
    assert abs(float(ref[1] - c.full_m["resample"].iloc[0])) > 1e-4


def test_circuits_and_path_scores_with_background(model):
    """Nonempty keep and remove against the reference engine, and the path score against finite
    differences on the path that moves the donor-only features too."""
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    args = SimpleNamespace(**ARGS | {"greedy": 0, "nominate": 1000})
    res = cs.run_prompt(model, p | {"donors": DONORS[:1]}, args)
    s, c = (res[k].query("baseline == 'resample'") for k in ("scores", "circuits"))
    feats = feats_of(model)
    n = len(feats)
    assert [tuple(f) for f in s[["layer", "pos", "feature"]].to_numpy().tolist()] == feats
    run = cs.active_under(model, PROMPT, activations_at(model, DONORS[0], feats[:0])[1])
    both = feats + sorted(set(run) - set(feats))
    base = torch.tensor([run.get(f, 0.0) for f in both])
    c = c[(c.score == "exact_clean") & (c.sign == "signed")].set_index(["kind", "k"]).m
    order = np.argsort(-s.exact_clean.to_numpy(), kind="stable")
    rows, want = [], []
    for k in (3, 5):
        top = torch.tensor(order[:k].copy())
        keep, remove = base.clone(), torch.full((len(both),), torch.nan)
        keep[top], remove[top] = torch.nan, base[top]
        rows += [keep, remove]
        want += [c["keep", k], c["remove", k]]
    got = metric(Intervener(model, PROMPT, both).run(torch.stack(rows)))
    np.testing.assert_allclose(got, want, atol=1e-3)
    assert np.ptp(want) > 1e-2

    eps, top = 1e-3, np.argsort(-s.path20.abs().to_numpy())[:3].tolist()
    ts = (torch.arange(20) + 0.5) / 20
    with real_model(model):
        gates = Gates(model, PROMPT, both, base)
        whole = path_gradient(gates, metric, 20)
        alone = path_gradient(Gates(model, PROMPT, feats, base[:n]), metric, 20)
        up = ts[:, None, None].repeat(1, 3, gates.n)
        up[:, range(3), top] += eps
        down = up.clone()
        down[:, range(3), top] -= 2 * eps
        v = [gates.values(x.reshape(-1, gates.n), metric).reshape(20, 3) for x in (up, down)]
    slope = ((v[0] - v[1]) / (2 * eps)).mean(0)
    np.testing.assert_allclose(s.path20, whole[:n], atol=1e-5)
    np.testing.assert_allclose(s.path20.to_numpy()[top], slope, rtol=0.1, atol=2e-2)
    assert whole[n:].abs().max() > 1e-4 and (whole[:n] - alone).abs().max() > 1e-4


def _scores(**cols):
    d = pd.DataFrame(cols).assign(pid="x-00", baseline="zero")
    return d.assign(path20=d.exact_clean, atp_base=d.exact_clean)


def test_reliability_of_known_draws():
    x = np.arange(12.0)
    s = _scores(exact_clean=x, on1_0=x, on1_1=x, on5_0=x, on5_1=-x, on9_0=x, on9_1=0 * x)
    same, reverse = ac.reliability(s, "on1").iloc[0], ac.reliability(s, "on5").iloc[0]
    assert same.agree == same.top5 == same.top10 == 1 and np.isnan(same.top30)  # pool of 12
    assert reverse.agree == -1 and reverse.top5 == 0
    with np.errstate(all="ignore"):
        assert np.isnan(ac.reliability(s, "on9").iloc[0].agree)  # a constant draw has no ranking
    assert ac.top(np.zeros(9), 3) == {0, 1, 2}  # ties as in the sweep's stable sort


def test_blend_of_the_ends_is_judged_on_another_draw():
    rng = np.random.default_rng(0)
    a, b, noise = rng.normal(size=(3, 40)), rng.normal(size=40), rng.normal(size=(2, 40))
    s = _scores(exact_clean=a[0], exact_restore=b, on1_0=a[0] + b, on1_1=a[0] + b)
    s = s.assign(exact_on1=a[0] + b, exact_on5=noise.mean(0), on5_0=noise[0], on5_1=noise[1])
    e = ac.ends(s).set_index("where")
    assert e.fit["on1"] > 0.999 > e.clean["on1"]  # the two ends explain it, one alone does not
    assert abs(e.fit["on5"]) < 0.35  # nothing to explain
    c = ac.ceiling(ac.ends(s.assign(on5_1=-noise[0]))).ceiling
    assert c["zero", "on1"] == 1 and np.isnan(c["zero", "on5"])


def test_midpoint_shares():
    s = _scores(exact_clean=np.array([1, -1, 1, 1, 0.01]), half=np.array([0.5, -0.5, 1.5, -1, 9]))
    m = ac.midpoint(s).iloc[0]
    assert (m["count"], m["50%"], m.below0, m.above1) == (4, 0.5, 0.25, 0.25)


def test_greedy_approaches_the_clean_value():
    """On an additive game with a harmful overshoot, the closest value wins, not the largest."""
    w = torch.tensor([5.0, 2.0, -1.0, 0.5])
    game = SimpleNamespace(n=4, values=lambda rows, metric, chunk: rows @ w)
    assert cs.greedy(game, [0, 1, 2, 3], None, 2.5, 2, 16) == [1, 3]


def test_run_prompt_with_a_shorter_donor(model):
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    res = cs.run_prompt(model, p | {"donors": DONORS[1:]}, SimpleNamespace(**ARGS | {"greedy": 0}))
    assert "greedy" not in set(res["circuits"].score)
    s = res["scores"].query("baseline == 'resample'")
    assert np.isfinite(s.select_dtypes("number").to_numpy()).all()
    # positions with no donor counterpart, and nothing changed before them, keep their activation
    gap = s[(s.pos > 0) & (s.pos <= len(PROMPT) - len(DONORS[1])) & (s.layer == 0)]
    if DONORS[1][0] == PROMPT[0]:
        np.testing.assert_allclose(gap.act, gap.base, rtol=1e-4, atol=1e-5)
    assert (s.act != s.base).any()


def test_contexts_are_paired_and_stable():
    a = cs.draw_contexts(400, [0.01, 0.1, 0.5], 4, 1)
    assert list(a) == ["on1", "on10", "on50", "on90", "on99"]
    assert [int(x[0].sum()) for x in a.values()] == [4, 40, 200, 360, 396]
    b = cs.draw_contexts(400, [0.1], 2, 1)
    assert torch.equal(a["on10"][:2], b["on10"])  # more draws or densities move none
    assert torch.equal(a["on90"], 1 - a["on10"])
    assert (a["on1"] <= a["on10"]).all() and (a["on10"] <= a["on50"]).all()  # nested
    assert not torch.equal(a["on50"][0], 1 - a["on50"][1])
    tiny = cs.draw_contexts(8, [0.01, 0.1, 0.5], 1, 1)  # never one of the two ends
    assert all(0 < int(x.sum()) < 8 for x in tiny.values())


@pytest.mark.parametrize("at", ["on50", "on90"])
def test_more_draws_add_one_score_and_move_nothing(model, at, monkeypatch):
    """The larger score is the mean over the first ``more_draws`` contexts of the same stream, on
    the donor baseline only; every older score, draw and circuit stays as it was."""
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    p |= {"donors": DONORS}
    seen, real = [], cs.marginals

    def spy(gates, pool, metric, contexts, chunk):
        x = real(gates, pool, metric, contexts, chunk)
        seen.append((gates.n, contexts.clone(), x))
        return x

    old = cs.run_prompt(model, p, SimpleNamespace(**ARGS | {"more_draws": 0}))
    monkeypatch.setattr(cs, "marginals", spy)
    new = cs.run_prompt(model, p, SimpleNamespace(**ARGS | {"more_draws": 4, "more_at": at}))
    s, c = new["scores"], new["circuits"]
    extra = [f"exact_{at}x4", f"{at}x4_2", f"{at}x4_3"]
    assert set(s) - set(old["scores"]) == set(extra)
    zero = s.baseline == "zero"
    assert s.loc[zero, extra].isna().all(axis=None) and s.loc[~zero, extra].notna().all(axis=None)
    pd.testing.assert_frame_equal(s[list(old["scores"])], old["scores"], check_exact=True)
    pd.testing.assert_frame_equal(new["sample"], old["sample"], check_exact=True)
    mine = c.score == f"exact_{at}x4"
    assert set(c[mine].baseline) == {"resample"} and set(c[mine].sign) == {"signed", "abs"}
    keep = [k for k in old["circuits"] if not k.startswith("t_")]
    pd.testing.assert_frame_equal(
        c.loc[~mine, keep].reset_index(drop=True), old["circuits"][keep], check_exact=True
    )
    # the contexts that were really measured are the first four orders of the stream
    n, S, x = seen[-1]
    want = cs.draw_contexts(n, ARGS["densities"], 4, cs.stream("x-00", "contexts"))[at]
    assert torch.equal(S, want[2:]) and len(seen) == 2 * 3 + 1
    d = s[~zero]
    np.testing.assert_allclose(d[[f"{at}x4_2", f"{at}x4_3"]].to_numpy().T, x)
    cols = [f"{at}_0", f"{at}_1", f"{at}x4_2", f"{at}x4_3"]
    np.testing.assert_allclose(d[f"exact_{at}x4"], d[cols].mean(axis=1), atol=1e-6)


def test_marginals_match_brute_force(model):
    feats = feats_of(model)
    pool, T = list(range(6)), [1, 4]
    with real_model(model):
        gates = Gates(model, PROMPT, feats)

        def v(on):
            g = torch.zeros(1, len(feats))
            g[0, list(on)] = 1
            return float(gates.values(g, metric)[0])

        S = torch.zeros(len(feats))
        S[T] = 1
        sparse, dense = cs.marginals(gates, pool, metric, torch.stack([S, 1 - S]), 16)
        off = set(range(len(feats))) - set(T)
        for i in pool:
            rest = set(T) - {i}
            assert sparse[i] == pytest.approx(v(rest | {i}) - v(rest), abs=1e-4)
            assert dense[i] == pytest.approx(v(off | {i}) - v(off - {i}), abs=1e-4)


def test_resume_refuses_another_environment(tmp_path):
    run = {"revisions": {"a/b": "1"}, "libs": {"torch": "2"}}
    cs.same_environment(tmp_path, run)
    (tmp_path / "run_0of1.json").write_text(json.dumps(run))
    cs.same_environment(tmp_path, run)
    with pytest.raises(SystemExit, match="other checkpoints"):
        cs.same_environment(tmp_path, run | {"libs": {"torch": "3"}})


def test_fingerprint_and_approved_run():
    args = {k: ARGS.get(k) for k in cs.SETTINGS} | {"per_family": 100, "dict": "a", "chunk": 16}
    a = SimpleNamespace(**args)
    same, other = (
        SimpleNamespace(**args | {"chunk": 4, "per_family": 2}),
        SimpleNamespace(**args | {"nominate": 99}),
    )
    assert cs.fingerprint(a) == cs.fingerprint(same)
    knobs = {"nominate": 99, "densities": [0.1], "draws": 3, "greedy": 1, "baselines": ["zero"]}
    knobs |= {"sample": 6, "max_nodes": 7, "more_draws": 9, "more_at": "on10"}
    assert set(knobs) == set(cs.SETTINGS)
    for k, v in knobs.items():
        assert cs.fingerprint(SimpleNamespace(**args | {k: v})) != cs.fingerprint(a), k
    doc = json.dumps(
        {"settings": {k: args[k] for k in (*cs.SETTINGS, "per_family")}, "revisions": {"a": {}}}
    )
    config = cs.d11_config(f"## D11. x\n```json\n{doc}\n```\n")
    cs.check_config(a, config)
    for bad in (same, other):
        with pytest.raises(SystemExit, match="not the run"):
            cs.check_config(bad, config)


def test_resample_gate_sets_the_donor_value(model):
    feats = feats_of(model)
    _, emb = activations_at(model, DONORS[0], feats[:0])
    base, _ = activations_at(model, PROMPT, feats, embed=emb)
    torch.testing.assert_close(base, activations_at(model, DONORS[0], feats)[0])  # same endpoint
    assert (base != 0).any()
    ref = cs.engine_reference(model, base, feats, PROMPT, 0)
    with real_model(model):
        cs.check_engine(Gates(model, PROMPT, feats, base), ref, tol=1e-3)
        with pytest.raises(RuntimeError, match="differ"):
            cs.check_engine(Gates(model, PROMPT, feats), ref)  # the wrong baseline is caught


def test_unit_gradient_matches_gate_gradient_and_drop(model):
    feats = feats_of(model)
    with real_model(model):
        acts, emb = activations_at(model, PROMPT, feats)
        gates = Gates(model, PROMPT, feats)
        g = gates.gradient(torch.ones(len(feats)), metric)
        clean = gates.unit_gradient(metric)[0]
        same = gates.unit_gradient(metric, embed=emb[None])[0]
        drops = gates.unit_gradient(metric, drop=torch.tensor([-1, 0, 1, 2]))
    torch.testing.assert_close(clean * acts, g, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(same, clean, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(drops[0], clean, rtol=1e-3, atol=1e-5)
    at = torch.tensor([f[0] for f in feats])
    # nothing is downstream of a feature in the layers before it, so dropping them is a no-op
    torch.testing.assert_close(drops[1][at >= 1], clean[at >= 1], rtol=1e-3, atol=1e-5)
    assert (drops[3][at == 0] - clean[at == 0]).abs().max() > 1e-4


def test_soft_cap(model):
    feats = feats_of(model)
    old = model.cfg.output_logits_soft_cap
    try:
        model.cfg.output_logits_soft_cap = 3.0
        with real_model(model):
            gates = Gates(model, PROMPT, feats)
            got = gates.values(torch.ones(1, len(feats)), lambda x: x)[0]
            ref = model(PROMPT.reshape(1, -1))[0, -1]
        torch.testing.assert_close(got, ref.detach().float(), rtol=1e-4, atol=1e-4)
        assert got.abs().max() <= 3
    finally:
        model.cfg.output_logits_soft_cap = old


def test_align():
    assert [cs.align(i, 5, 5) for i in range(5)] == [0, 1, 2, 3, 4]
    assert [cs.align(i, 5, 3) for i in range(5)] == [0, -1, -1, 1, 2]
    assert [cs.align(i, 3, 5) for i in range(3)] == [0, 3, 4]


def test_splits_do_not_share_donors():
    dev, test = cs.prompts("dev", 100), cs.prompts("test", 100)
    assert len(dev) == 60 and not {p["pid"] for p in dev} & {p["pid"] for p in test}
    assert not {d for p in dev for d in p["donors"]} & {p["prompt"] for p in test}
    assert all(p["donors"] for p in dev + test)


def test_test_split_is_refused_until_frozen(tmp_path):
    for f in (*cs.FROZEN, *cs.ANALYSIS):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("code")
    doc, stamp = tmp_path / "DECISIONS.md", tmp_path / "experiments" / "d11_stamp.json"
    doc.write_text("## D10. x\nmentions ## D11. inline\n")
    with pytest.raises(SystemExit, match="no d11_stamp"):
        cs.check_frozen(tmp_path)
    stamp.write_text("{}")
    with pytest.raises(SystemExit, match="no '## D11"):
        cs.check_frozen(tmp_path)
    doc.write_text("## D10. x\n## D11. rule\nK = 10\n## D12. later\n")
    with pytest.raises(SystemExit, match="changed"):
        cs.check_frozen(tmp_path)
    stamp.write_text(json.dumps({"sha256": cs.frozen_hashes(tmp_path)}))
    doc.write_text("## D10. x\n## D11. rule\nK = 10\n## D12. edited later\n")
    assert cs.check_frozen(tmp_path)
    doc.write_text("## D10. x\n## D11. rule\nK = 30\n")
    with pytest.raises(SystemExit, match="changed"):
        cs.check_frozen(tmp_path)
