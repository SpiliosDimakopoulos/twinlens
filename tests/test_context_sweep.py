"""The context sweep end to end on the tiny PLT and CLT, and the guard on the test split."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("circuit_tracer")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import context_sweep as cs  # noqa: E402
from test_ct import PROMPT, TARGET, special_ids, tiny_clt, tiny_llama  # noqa: E402

from twinlens.ct.audit import real_model  # noqa: E402
from twinlens.ct.gates import Gates, activations_at  # noqa: E402

DONORS = [torch.tensor([0, 7, 4, 1, 2, 5, 6, 8]), torch.tensor([0, 7, 1])]
ARGS = {
    "max_nodes": None,
    "batch_size": 64,
    "nominate": 3,
    "contexts": 2,
    "sample": 5,
    "chunk": 16,
}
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
    num = s.select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert np.isfinite(c[["m", "dld", "kl"]].to_numpy()).all()
    assert (s[s.baseline == "zero"].base == 0).all() and (
        s[s.baseline == "resample"].base != 0
    ).any()
    np.testing.assert_allclose(s.exact_ctx, s[["ctx0", "ctx1"]].mean(axis=1), rtol=1e-5)
    assert {"greedy", "exact_ctx", "exact_dense", "layer_ig5", "eapig_inputs"} <= set(c.score)
    assert (c.donor_n_pos == len(PROMPT)).all()  # the equal-length donor wins
    assert not s.nominated_by.str.contains("random|exact").any()


def test_run_prompt_with_a_shorter_donor(model):
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    res = cs.run_prompt(model, p | {"donors": DONORS[1:]}, SimpleNamespace(**ARGS))
    s = res["scores"].query("baseline == 'resample'")
    assert np.isfinite(s.select_dtypes("number").to_numpy()).all()
    # positions with no donor counterpart, and nothing changed before them, keep their activation
    gap = s[(s.pos > 0) & (s.pos <= len(PROMPT) - len(DONORS[1])) & (s.layer == 0)]
    if DONORS[1][0] == PROMPT[0]:
        np.testing.assert_allclose(gap.act, gap.base, rtol=1e-4, atol=1e-5)
    assert (s.act != s.base).any()


def test_contexts_are_paired_and_stable():
    a = cs.draw_contexts(range(0, 400, 2), 400, 8, 1)
    assert [len(x) for x in a] == [3, 10, 30, 100] * 2
    assert a[:4] == cs.draw_contexts(range(0, 400, 2), 400, 4, 1)  # more draws move none
    assert max(len(x) for x in cs.draw_contexts(range(20), 400, 4, 1)) == 10
    small = cs.draw_contexts(range(0, 200, 2), 400, 1, 1)[0]
    assert [i for i in a[0] if i < 200] == [i for i in small if i in a[0]]  # one order, two pools


def test_marginals_match_brute_force(model):
    feats = feats_of(model)
    pool, T = list(range(6)), [1, 4]
    with real_model(model):
        gates = Gates(model, PROMPT, feats)

        def v(on):
            g = torch.zeros(1, len(feats))
            g[0, list(on)] = 1
            return float(gates.values(g, metric)[0])

        sparse = cs.marginals(gates, pool, metric, [T], 16, dense=False)[0]
        dense = cs.marginals(gates, pool, metric, [T], 16, dense=True)[0]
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
    assert cs.fingerprint(a) == cs.fingerprint(same) != cs.fingerprint(other)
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
    for f in cs.FROZEN:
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
