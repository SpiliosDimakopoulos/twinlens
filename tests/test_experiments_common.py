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
