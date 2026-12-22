"""Gates against independent references: circuit-tracer's own ablation, finite differences, AtP."""

import pytest
import torch

pytest.importorskip("circuit_tracer")

from test_ct import PROMPT, TARGET, special_ids, tiny_clt, tiny_llama  # noqa: E402

from twinlens.ct import interventions as iv  # noqa: E402
from twinlens.ct.audit import real_model  # noqa: E402
from twinlens.ct.gates import Gates, path_gradient  # noqa: E402


def metric(logits):
    return logits[:, TARGET] - logits.mean(-1)


@pytest.fixture(scope="module", params=["plt", "clt"])
def setup(request):
    model = tiny_llama() if request.param == "plt" else tiny_clt()
    with special_ids(model, [0]):  # else the tokenizer prepends an id outside the tiny vocabulary
        _, acts = model.get_activations(PROMPT)
        yield model, [tuple(f) for f in acts.nonzero().tolist() if f[1] > 0]


def test_zero_gate_is_feature_intervention(setup):
    model, feats = setup
    sets = [[], [0], [len(feats) - 1], list(range(0, len(feats), 2)), list(range(len(feats)))]
    ref = [iv.metrics(iv.ablate(model, PROMPT, [feats[i] for i in s]), TARGET)["m"] for s in sets]
    g = torch.ones(len(sets), len(feats))
    for row, s in enumerate(sets):
        g[row, s] = 0
    with real_model(model):
        got = Gates(model, PROMPT, feats).values(g, metric, chunk=2)
    assert torch.allclose(got, torch.tensor(ref), atol=1e-3)
    assert (got - got[0]).abs().max() > 1e-2  # the edits do something


@pytest.mark.parametrize("level", [1.0, 0.6])
def test_gradient_is_finite_difference(setup, level):
    model, feats = setup
    with real_model(model):
        gates = Gates(model, PROMPT, feats)
        base = torch.full((len(feats),), level)
        grad = gates.gradient(base, metric)
        eps = 1e-2
        top = grad.abs().topk(5).indices.tolist()
        rows = base.repeat(10, 1)
        for r, i in enumerate(top):
            rows[2 * r, i] += eps
            rows[2 * r + 1, i] -= eps
        v = gates.values(rows, metric)
    fd = (v[0::2] - v[1::2]) / (2 * eps)
    torch.testing.assert_close(fd, grad[top], rtol=0.05, atol=5e-3)


def test_path_gradient_is_complete(setup):
    """On a path without activation switches the average gradient sums to the endpoint gap."""
    model, feats = setup
    last = [f for f in feats if f[0] == 2]  # last layer: nothing downstream can switch
    with real_model(model):
        gates = Gates(model, PROMPT, last)
        ends = gates.values(torch.stack([torch.ones(len(last)), torch.zeros(len(last))]), metric)
        total = path_gradient(gates, metric, 64).sum()
    assert abs(float(total - (ends[0] - ends[1]))) < 0.02 * abs(float(ends[0] - ends[1])) + 1e-3
