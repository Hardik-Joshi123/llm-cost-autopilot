"""Regression checks for T100's benchmark accounting and statistical boundaries."""

import pytest

from scripts.evaluate_final import latency, load_summary, save


def test_latency_withholds_undersampled_tail_quantiles():
    assert latency([])["median"] is None
    assert latency(list(range(19)))["p95"] is None
    assert latency(list(reversed(range(20)))) == {
        "count": 20, "mean": 9.5, "median": 9.5, "p90": 17, "p95": 18, "max": 19,
    }


def test_load_counts_partial_streams_and_preserves_unknown_cost():
    def sample(operation, status, *, delivered=False, reads=False, delta=None, cost=None, code=None, calls=0):
        return {"operation": operation, "status": status, "delivered": delivered, "read_success": reads,
                "ms": 8, "sse_start_ms": 2 if operation == "sse" else None, "first_delta_ms": delta,
                "complete_usd": cost, "code": code, "mock_invocations": calls}

    summary = load_summary([
        sample("unary", 200, delivered=True, cost="0.10", calls=1),
        sample("read", 200, reads=True),
        sample("sse", 200, delta=3, calls=1),
        sample("sse", 200, delivered=True, cost="0", delta=3, calls=1),
        sample("sse", None, calls=1),
        sample("unary", 429, code="RATE_LIMITED"),
        sample("unary", 403, code="BUDGET_EXHAUSTED"),
    ], 2)
    assert summary["requested"] == 7 and summary["failures"] == 4
    assert summary["delivered"] == 2 and summary["successful_reads"] == 1
    assert summary["mock_invocations"] == 4 and summary["deliveries_per_second"] == 1
    assert summary["financial_denials"] == summary["rate_limit_denials"] == 1
    assert summary["sse_complete"] == summary["sse_partial"] == summary["sse_canceled"] == 1
    assert summary["sse_without_complete_charge"] == 2


def test_evidence_cannot_overwrite_a_previous_run(tmp_path):
    target = tmp_path / "evidence.json"
    save(target, {"unobserved": None})
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        save(target, {"unobserved": 0})
    assert target.read_bytes() == original
