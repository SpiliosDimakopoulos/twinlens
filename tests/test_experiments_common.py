"""experiments/common.py helpers (no model, no results files)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from common import update_summary  # noqa: E402


def test_update_summary_writes_strict_json(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"keep": 1}))
    update_summary({"x": {"rho": np.float64("nan"), "ci": [0.1, float("inf")]}}, path=path)
    assert json.loads(path.read_text()) == {"keep": 1, "x": {"rho": None, "ci": [0.1, None]}}
    assert list(tmp_path.iterdir()) == [path]  # no temp file left behind


def _external_fixture(tmp_path, atp_rows=None):
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 40
    real = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "prompt_id": np.repeat(np.arange(4), n // 4),
            "layer": np.tile(np.arange(n // 4), 4),
            "pos": 0,
            "feature": np.arange(n),
            "kind": "ablate",
            "category": np.repeat(["ioi", "sva"], n // 2),
            "real_dlogp": real,
            "real_dld": real,
            "linear_dlogp": real + rng.normal(scale=2.0, size=n),
            "linear_dld": real + rng.normal(scale=2.0, size=n),
            "linear_fulljac_dlogp": real + rng.normal(scale=1.0, size=n),
            "linear_fulljac_dld": real + rng.normal(scale=1.0, size=n),
        }
    )
    df.to_parquet(tmp_path / "fidelity_ext.parquet")
    atp = df[["prompt_id", "layer", "pos", "feature", "kind"]].assign(atp_dlogp=real)
    (atp if atp_rows is None else atp.iloc[atp_rows]).to_parquet(
        tmp_path / "fidelity_atp_ext.parquet"
    )


def test_external_atp_is_compared_on_the_same_edits(tmp_path):
    import analyze_external as ax

    _external_fixture(tmp_path)
    d, levels = ax.load("gpt2", tmp_path)
    assert levels == ["linear", "linear_fulljac"]
    block = ax._block(d, levels, np.random.default_rng(0))
    assert block["atp"]["spearman"][0] == 1.0  # AtP equals the real effect here
    assert block["atp_minus_linear"]["spearman"][1] > 0
    assert block["atp_minus_fix"]["spearman"][0] > 0
    assert "dld_spearman" not in block["atp"]  # AtP has no contrast-target prediction


def test_external_atp_rows_must_match(tmp_path):
    import analyze_external as ax
    import pytest

    _external_fixture(tmp_path, atp_rows=slice(0, 39))
    with pytest.raises(ValueError, match="rows"):
        ax.load("gpt2", tmp_path)
