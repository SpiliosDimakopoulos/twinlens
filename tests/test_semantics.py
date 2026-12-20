"""Invariants of docs/SEMANTICS.md (v1) on tiny circuit-tracer models (skipped without it).

I1 zero-edit identity, I2 a known effect computed by hand without the intervention code,
I2b cross-layer injection against an independent forward pass, I3 finite differences against
attribution patching. I4 (parity with ``feature_intervention``) lives in test_ct.py; I5 and I6
come with the direct-edge and circuit estimands. CI runs this file in the ``semantics`` job,
where circuit-tracer is installed, so it cannot skip there.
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


def plain_logits(model) -> torch.Tensor:
    """Last-position logits of an ordinary forward pass, with no intervention code."""
    with torch.no_grad():
        return model(PROMPT.reshape(1, -1))[0, -1].float()


def test_i1_zero_edit_identity(model):
    feats, a0 = active(model)
    feats = feats[:: max(1, len(feats) // 10)][:10]
    assert len({f[0] for f in feats}) > 1, "the node set must span several layers"
    ref = plain_logits(model)
    with special_ids(model, [0]):
        eng = Intervener(model, PROMPT, feats)
        out = eng.run(torch.stack([torch.full((len(feats),), NAN), torch.tensor([a0[f] for f in feats])]))
    torch.testing.assert_close(out[0], ref, rtol=0, atol=1e-5)
    torch.testing.assert_close(out[1], ref, rtol=0, atol=1e-5)


def test_i1_live_value_after_an_upstream_edit_is_a_no_op(model):
    """Setting a downstream node to its *live* value (after the upstream edit) changes nothing."""
    feats, a0 = active(model)
    last = model.cfg.n_layers - 1
    with special_ids(model, [0]):
        # the pair whose downstream activation the upstream edit moves the most, so that an
        # implementation which subtracts the clean activation instead of the live one fails
        pairs = [(u, d) for u in feats if u[0] == 0 for d in feats if d[0] == last and d[1] >= u[1]]
        up, down, live = max(
            ((u, d, _live_activation(model, u, 3 * a0[u], d)) for u, d in pairs[:40]),
            key=lambda x: abs(x[2] - a0[x[1]]),
        )
        assert abs(live - a0[down]) > 1e-2, "no upstream edit moves a downstream feature"
        only_up = Intervener(model, PROMPT, [up]).run(torch.tensor([[3 * a0[up]]]))
        both = Intervener(model, PROMPT, [up, down]).run(torch.tensor([[3 * a0[up], live]]))
        clean_down = Intervener(model, PROMPT, [up, down]).run(torch.tensor([[3 * a0[up], a0[down]]]))
    torch.testing.assert_close(both, only_up, rtol=0, atol=1e-4)
    # and the test can tell the two apart: the clean value is a real edit here
    assert (clean_down - only_up).abs().max() > 1e-3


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
    assert abs(float(want)) > 1e-2, "the known effect is too small to test anything"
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
    assert len({f[0] for f in pick}) > 1
    assert (np.abs(fd) > 2e-2).sum() >= len(pick) / 2, "too few non-trivial derivatives"
    np.testing.assert_allclose(fd, per_unit, rtol=2e-2, atol=2e-3)
