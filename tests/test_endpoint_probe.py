"""The endpoint probe on the tiny models: its full patches really reach the runs they stand for."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("circuit_tracer")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import endpoint_probe as ep  # noqa: E402
from test_context_sweep import DONORS, PROMPT, TARGET, model  # noqa: E402, F401

from twinlens.ct.audit import real_model  # noqa: E402


def test_probe(model):  # noqa: F811
    p = {"pid": "x-00", "family": "x", "prompt": PROMPT, "answer_id": TARGET, "contrast_id": 2}
    p["donors"] = DONORS
    answers = {tuple(d.tolist()): 3 for d in DONORS}
    d = ep.prepare(model, p, answers)
    # features that only the donor run has exist, and every value is the one the run shows
    assert d["n_on"] < len(d["every"])
    assert (d["clean"][: d["n_on"]] != 0).all() and (d["clean"][d["n_on"] :] == 0).all()
    with real_model(model):
        df, donor = ep.endpoints(model, p, d, 4)
        x = df[df.frac_on.isna()].set_index("state")
        want = model(d["tokens"][None])[0, -1]
        np.testing.assert_allclose(x.m["clean"], want[TARGET] - want.mean(), atol=1e-4)
        if d["same_length"]:
            want = model(DONORS[0][None])[0, -1]
            np.testing.assert_allclose(x.m["corrupt_run"], want[TARGET] - want.mean(), atol=1e-4)
        # with the clean gates and embeddings the patch is the identity
        g = donor.with_base(d["clean"])
        same = g._forward(torch.zeros(1, g.n)) - g._forward(torch.ones(1, g.n))
        assert same.abs().max() < 1e-4
        s = ep.density(p, donor, d["n_on"], 4, top=3)
    assert np.isfinite(df.select_dtypes("number").drop(columns="frac_on").to_numpy()).all()
    c = s[(s["where"] == "clean") & (s.baseline == "donor")]
    assert len(c) and np.isfinite(s[["m", "dld"]].to_numpy()).all()
