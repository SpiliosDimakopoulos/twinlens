"""Invariants of docs/SEMANTICS.md (v1) on tiny circuit-tracer models (skipped without it).

I1 zero-edit identity, I2 a known effect computed by hand without the intervention code,
I3 finite differences against attribution patching, I6 circuit endpoints. I4 (parity with
``feature_intervention``) lives in test_ct.py; I5 comes with the direct-edge estimand.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

ct = pytest.importorskip("circuit_tracer")

from test_ct import PROMPT, TARGET, special_ids, tiny_clt, tiny_llama  # noqa: E402
from twinlens.ct.audit import atp_per_unit, real_gradient  # noqa: E402
from twinlens.ct.fast import Intervener  # noqa: E402

NAN = float("nan")


def m_of(logits: torch.Tensor) -> torch.Tensor:
    """SEMANTICS §3: demeaned target logit, per row."""
    return logits[..., TARGET] - logits.mean(-1)


@pytest.fixture(scope="module", params=["plt", "clt"])
def model(request):
    return tiny_llama() if request.param == "plt" else tiny_clt()


def active(model):
    with special_ids(model, [0]):
        _, acts = model.get_activations(PROMPT)
    feats = [tuple(x) for x in acts.nonzero().tolist() if x[1] > 0]
    return feats, {f: float(acts[f]) for f in feats}


def test_i1_zero_edit_identity(model):
    feats, a0 = active(model)
    feats = feats[:: max(1, len(feats) // 10)][:10]
    with special_ids(model, [0]):
        eng = Intervener(model, PROMPT, feats)
        clean = eng.run(torch.full((1, len(feats)), NAN))
        same = eng.run(torch.tensor([[a0[f] for f in feats]]))
    torch.testing.assert_close(same, clean, rtol=0, atol=1e-5)


def test_i1_live_value_after_an_upstream_edit_is_a_no_op(model):
    """Setting a downstream node to its *live* value (after the upstream edit) changes nothing."""
    feats, a0 = active(model)
    up = next(f for f in feats if f[0] == 0)
    down = next(f for f in feats if f[0] == model.cfg.n_layers - 1 and f[1] >= up[1])
    with special_ids(model, [0]):
        only_up = Intervener(model, PROMPT, [up]).run(torch.tensor([[3 * a0[up]]]))
        _, acts = model.get_activations(PROMPT)  # clean, for the record
        live = _live_activation(model, up, 3 * a0[up], down)
        both = Intervener(model, PROMPT, [up, down]).run(torch.tensor([[3 * a0[up], live]]))
    assert acts[down] == pytest.approx(a0[down])
    torch.testing.assert_close(both, only_up, rtol=0, atol=1e-4)


def _live_activation(model, up, v, down) -> float:
    """Activation of ``down`` after ``do(up := v)``, read at its encoder input."""
    hook = f"blocks.{down[0]}.{model.feature_input_hook}"
    seen = {}

    def grab(x, hook):
        seen["x"] = x.detach().clone()
        return x

    eng = Intervener(model, PROMPT, [up])
    with model.hooks(fwd_hooks=[(hook, grab)]):
        eng.run(torch.tensor([[v]]))
    acts = model.transcoders.encode_layer(seen["x"].float(), down[0])
    return float(acts[0, down[1], down[2]])


def test_i2_known_effect_at_the_last_layer(model):
    """A last-layer, last-position edit only moves the final residual by Δ·d: compute the effect
    by hand from the cached residual, the final RMSNorm and the unembedding."""
    L, P = model.cfg.n_layers, PROMPT.shape[0]
    feats, a0 = active(model)
    cands = [f for f in feats if f[0] == L - 1 and f[1] == P - 1]
    if not cands:
        pytest.skip("no active last-layer feature at the last position")
    f = cands[0]
    v = 5.0 * a0[f]
    with special_ids(model, [0]):
        got = m_of(Intervener(model, PROMPT, [f]).run(torch.tensor([[v]])))[0]
        clean = m_of(Intervener(model, PROMPT, [f]).run(torch.tensor([[NAN]])))[0]
        _, cache = model.run_with_cache(PROMPT.reshape(1, -1))
    r = cache[f"blocks.{L - 1}.hook_resid_post"][0, -1].double()
    dec = model.transcoders._get_decoder_vectors(L - 1, torch.tensor([f[2]])).double()
    d = dec.reshape(-1, model.cfg.d_model)[-1]  # PLT: its only row; CLT: the l → L-1 row

    def by_hand(x):
        w = model.ln_final.w.double()
        n = x / torch.sqrt((x**2).mean() + model.cfg.eps) * w
        z = n @ model.W_U.double() + model.b_U.double()
        return z[TARGET] - z.mean()

    want = by_hand(r + (v - a0[f]) * d) - by_hand(r)
    assert float(got - clean) == pytest.approx(float(want), rel=1e-4, abs=1e-4)


def test_i3_finite_difference_matches_attribution_patching(model):
    feats, a0 = active(model)
    pick = feats[:: max(1, len(feats) // 8)][:8]
    eps = 1e-2
    with special_ids(model, [0]):
        grads = real_gradient(model, PROMPT, TARGET)
        per_unit = atp_per_unit(model, grads, pick)
        eng = Intervener(model, PROMPT, pick)
        n = len(pick)
        rows = torch.full((2 * n, n), NAN)
        for i, f in enumerate(pick):
            rows[2 * i, i] = a0[f] + eps
            rows[2 * i + 1, i] = a0[f] - eps
        m = m_of(eng.run(rows)).double().numpy()
    fd = (m[0::2] - m[1::2]) / (2 * eps)
    np.testing.assert_allclose(fd, per_unit, rtol=2e-2, atol=2e-3)


def test_i6_circuit_endpoints(model):
    """keep(C) = remove(∅) = clean; keep(∅) = remove(C) = everything at the baseline."""
    feats, _ = active(model)
    n = len(feats)
    with special_ids(model, [0]):
        eng = Intervener(model, PROMPT, feats)
        rows = torch.tensor([[NAN] * n, [0.0] * n])  # keep(C) / remove(∅), keep(∅) / remove(C)
        out = m_of(eng.run(rows))
        clean = m_of(Intervener(model, PROMPT, feats[:1]).run(torch.tensor([[NAN]])))
    assert float(out[0]) == pytest.approx(float(clean[0]), abs=1e-5)
    assert abs(float(out[1] - out[0])) > 0  # zeroing every feature does move the output
