"""Small library pieces that need no model weights."""

from __future__ import annotations

import math

import pytest
import torch

from twinlens.circuits.known import induction_stripe
from twinlens.fidelity.trust import TrustModel
from twinlens.twin.transcoders import _ranged_body


def test_induction_stripe_pairs_only_second_repeat_queries():
    s = 4  # BOS + 2 repeats of 4 tokens: positions 0 | 1..4 | 5..8
    n = 1 + 2 * s
    pattern = torch.zeros(n, n)
    for q in range(s + 1, n):  # each 2nd-repeat query attends to the token after its 1st copy
        pattern[q, q - s + 1] = float(q)  # distinct values: a shifted slice fails
    pattern[s, 1] = -1.0  # last 1st-repeat query: not an induction pair, must be ignored
    stripe = induction_stripe(pattern, s)
    assert stripe.shape == (s,)
    assert stripe.tolist() == [5.0, 6.0, 7.0, 8.0]


def _trust(coef: float, intercept: float = 0.0) -> TrustModel:
    return TrustModel(["layer"], [0.0], [1.0], [coef], intercept, "t", {})


@pytest.mark.parametrize("z", [-1000.0, -5.0, 0.0, 5.0, 1000.0])
def test_trust_predict_is_a_stable_sigmoid(z):
    p = _trust(1.0).predict({"layer": z})
    assert 0.0 <= p <= 1.0
    if abs(z) < 50:
        assert p == pytest.approx(1 / (1 + math.exp(-z)))


class _Resp:
    def __init__(self, status: int, body: bytes, content_range: str | None = None):
        self.status, self.body = status, body
        self.headers = {"Content-Range": content_range} if content_range else {}

    def read(self) -> bytes:
        return self.body


def test_ranged_body_checks_status_and_length():
    assert _ranged_body(_Resp(206, b"abcd", "bytes 8-11/100"), 8, 12) == b"abcd"
    with pytest.raises(OSError, match="not honoured"):
        _ranged_body(_Resp(200, b"abcd"), 8, 12)
    with pytest.raises(OSError, match="expected 4"):
        _ranged_body(_Resp(206, b"abc", "bytes 8-11/100"), 8, 12)
    with pytest.raises(OSError, match="expected 8-11"):
        _ranged_body(_Resp(206, b"abcd", "bytes 0-3/100"), 8, 12)
    with pytest.raises(OSError, match="expected 8-11"):  # no Content-Range: cannot be checked
        _ranged_body(_Resp(206, b"abcd"), 8, 12)
