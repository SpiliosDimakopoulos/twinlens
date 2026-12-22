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
    "dense": 2,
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


def test_resample_gate_sets_the_donor_value(model):
    feats = feats_of(model)
    base, _ = activations_at(model, DONORS[0], feats)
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
