"""verify_nodes (estimand α) on a tiny circuit-tracer model (skipped without circuit-tracer)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

ct = pytest.importorskip("circuit_tracer")

from test_ct import TARGET, graph_of, special_ids, tiny_llama  # noqa: E402

from twinlens.ct.fast import Intervener  # noqa: E402
from twinlens.verify.core import population, verify_nodes  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    model = tiny_llama()
    return model, graph_of(model, max_feature_nodes=20)  # leaves features out of the graph


def test_population_excludes_the_special_position(setup):
    model, g = setup
    feats, acts, in_graph, _ = population(model, g)
    assert len(feats) > 0 and (feats[:, 1] != 0).all() and (acts != 0).all()
    assert in_graph.any() and (~in_graph).any()


def test_verify_nodes_rows_match_independent_interventions(setup):
    model, g = setup
    with special_ids(model, [0]):
        rows, info = verify_nodes(model, g, budget=12, sizes=(0.0, 1.0, 3.0))
        n = len(rows) // 3
        assert n == 12 and info["n_edits"] == 36
        # size 1 is the identity (SEMANTICS I1)
        assert np.abs(rows[rows["size"] == 1.0].real.to_numpy()).max() < 1e-4
        # size 0 matches a separate one-node ablation through the engine
        r0 = rows[rows["size"] == 0.0].iloc[0]
        f = (int(r0.layer), int(r0.pos), int(r0.feature))
        out = Intervener(model, g.input_tokens, [f]).run(torch.tensor([[float("nan")], [0.0]]))
    m = (out[:, TARGET] - out.mean(-1)).double()
    assert float(m[1] - m[0]) == pytest.approx(r0.real, abs=1e-4)
    assert info["target_id"] == TARGET
    assert ((rows.pi > 0) & (rows.pi <= 1)).all()
    assert rows.frame_complete.eq(info["positivity"]).all()
    # the graph's prediction exists exactly for in-graph nodes
    assert rows.pred_graph.notna().eq(rows.in_graph).all()
    # on a tiny model AtP tracks small real edits in sign for most moving nodes
    d = rows[(rows["size"] == 3.0) & (rows.real.abs() > 1e-3)]
    assert (np.sign(d.pred_atp) == np.sign(d.real)).mean() > 0.6
