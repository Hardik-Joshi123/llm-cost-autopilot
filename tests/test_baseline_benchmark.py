from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from llm_cost_router import settings
from llm_cost_router.benchmarking.metrics import BenchmarkConfig, Sample, Workload, _latencies, comparisons, load_workload
from llm_cost_router.benchmarking.runner import run_benchmark, write_artifacts
from llm_cost_router.cost.aggregation import RequestCostSummary

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = ROOT / "benchmarks/fixtures/baseline-v1.json"


def sample(identity, amount, *, policy="fixed", currency="USD", scope="request_api_token_charges"):
    charge = RequestCostSummary(
        status="complete" if amount is not None else "partial", total=amount, currency=currency,
        known_subtotal=amount if amount is not None else Decimal("0.001"),
    )
    return Sample(case_id=identity, repetition=1, policy=policy, model="synthetic", native_model="native",
                  eligible=True, outcome="completed", charge=charge.model_copy(update={"scope": scope}))


def test_workload_identity_validation_and_checksum(tmp_path):
    workload, checksum = load_workload(WORKLOAD)
    assert workload.version == "b07-baseline-v1"
    assert checksum == sha256(WORKLOAD.read_bytes()).hexdigest()
    assert load_workload(WORKLOAD) == (workload, checksum)
    assert any(case.request.system_instruction for case in workload.cases)
    assert any(case.request.messages for case in workload.cases)
    assert any(case.request.stream for case in workload.cases)
    assert any("三" in (case.request.prompt or "") for case in workload.cases)
    with pytest.raises(ValidationError, match="unique"):
        Workload(version=workload.version, cases=(workload.cases[0], workload.cases[0]))
    alternative = tmp_path / "equivalent.json"
    alternative.write_bytes(WORKLOAD.read_bytes() + b"\n")
    assert load_workload(alternative)[0] == workload
    assert load_workload(alternative)[1] != checksum
    alternative.write_bytes(b" " * 65537)
    with pytest.raises(ValueError, match="64 KiB"):
        load_workload(alternative)


@pytest.mark.parametrize("settings_override", [
    {"mode": "live"}, {"concurrency": 0}, {"concurrency": 5}, {"repetitions": 5},
    {"timeout_seconds": 21}, {"timeout_seconds": float("nan")}, {"fixed_model": "https://evil.invalid"},
])
def test_rejects_live_and_out_of_bounds_config(settings_override):
    assert BenchmarkConfig().accounting == "strict_isolated"
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(settings_override)


@pytest.mark.parametrize(("start", "end", "difference", "percent", "status"), [
    ("0.040", "0.028", "0.012", "30", "resolved"),
    ("0.040", "0.052", "-0.012", "-30", "resolved"),
    ("0", "0.012", "-0.012", None, "zero_baseline"),
    ("0.012", "0", "0.012", "100", "resolved"),
])
def test_savings_boundaries(start, end, difference, percent, status):
    full, subset = comparisons([sample("a", start)], [sample("a", end, policy="routing")])
    assert full.savings_amount == Decimal(difference)
    assert full.savings_percent == (Decimal(percent) if percent is not None else None)
    assert full.status == subset.status == status
    assert full.matched == full.requested == 1


def test_unknown_cost_withholds_population_savings_and_keeps_paired_completes():
    fixed = [sample("a", "0.020"), sample("b", "0.020")]
    routing = [sample("a", "0.018", policy="routing"), sample("b", "0.010", policy="routing")]
    complete, _ = comparisons(fixed, routing)
    assert (complete.baseline, complete.comparison, complete.savings_percent) == (
        Decimal("0.040"), Decimal("0.028"), Decimal(30),
    )
    routing[1] = sample("b", None, policy="routing")
    incomplete, subset = comparisons(fixed, routing)
    assert incomplete.status == "incomplete" and incomplete.savings_percent is None
    assert subset.matched == 1 and subset.requested == 2
    assert subset.savings_percent == Decimal(10)
    assert routing[1].charge.known_subtotal == Decimal("0.001")


@pytest.mark.parametrize("override", [{"currency": "EUR"}, {"scope": "invoice"}])
def test_incompatible_scopes_and_currencies(override):
    full, subset = comparisons([sample("a", "0.01")], [sample("a", "0.005", **override)])
    assert full.status == subset.status == "incompatible"
    assert full.savings_amount is None and subset.matched == 0


def test_latency_missing_samples_and_percentiles():
    assert _latencies([None]) == {key: 0 if key == "count" else None
                                  for key in ("count", "mean", "p50", "p95", "min", "max")}
    assert _latencies([10, 1, None, 2, 3]) == {"count": 4, "mean": 4, "p50": 2.5, "p95": 10, "min": 1, "max": 10}


@pytest.mark.asyncio
async def test_strict_gateway_benchmark_is_offline_reproducible_and_writes_safe_artifacts(monkeypatch, tmp_path):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    original_storage = tmp_path / "application.db"
    monkeypatch.setattr(settings, "DB_PATH", original_storage)

    def reject_network(*args, **kwargs):
        raise AssertionError("The offline benchmark attempted to construct an HTTP client")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", reject_network)
    workload, checksum = load_workload(WORKLOAD)
    config = BenchmarkConfig(concurrency=2)
    run = await run_benchmark(workload, checksum, config, project_root=ROOT)
    repeated = await run_benchmark(workload, checksum, config, project_root=ROOT)
    assert not original_storage.exists()
    assert run["workload"] == {"version": workload.version, "sha256": checksum}
    assert set(run["policies"]["fixed"].values()) == {"gpt-4o"}
    assert len(set(run["policies"]["routing"].values())) >= 3
    assert run["comparison"] == repeated["comparison"]
    assert run["comparison"]["all_requested"]["savings_percent"] is None
    assert run["comparison"]["matched_complete"]["matched"] == 10

    for policy in ("fixed", "routing"):
        data = run["metrics"][policy]
        assert (data["requested"], data["eligible"], data["attempted"], data["completed"]) == (16, 15, 15, 12)
        assert data["complete_accounting"] == 10 and data["eligible_partial_or_unknown"] == 5
        assert data["accounted_completed_denominator"] == 10
        assert data["objective_checked"] == data["objective_passed"] == 12
        assert data["timeout_rate"] == data["provider_error_rate"] == Decimal("0.06666666666666666666666666666666667")
        assert data["streams_attempted"] == 2 and data["incomplete_stream_rate"] == Decimal("0.5")
        assert data["unknown_cost_attempts"] == 5 and data["total"] is None
        assert data["known_subtotal"] == repeated["metrics"][policy]["known_subtotal"]
        assert data["verification_subtotal"] > 0
        assert data["retry_fallback_subtotal"] is None
        rows = {s["case_id"]: s for s in run["samples"] if s["policy"] == policy}
        assert rows["unsupported"]["ledger_id"] is None
        assert rows["fact"]["charge"]["counts"]["potentially_dispatched"] == 3
        assert set(rows["fact"]["charge"]["by_purpose"]) == {"original", "reference", "judge"}
        assert rows["zero"]["charge"]["by_purpose"]["original"] == "0"
        assert rows["stream"]["first_delta_ms"] < rows["stream"]["foreground_ms"]
        assert rows["incomplete-stream"]["outcome"] == "incomplete_stream"
        assert rows["timeout"]["charge"]["total"] is None
        assert rows["provider-error"]["charge"]["counts"]["potentially_dispatched"] == 1
        assert rows["partial"]["charge"]["status"] == rows["unknown"]["charge"]["status"] == "partial"
        assert len({row["ledger_id"] for row in rows.values()}) == len(rows)

    target = write_artifacts(run, tmp_path)
    raw = (target / "run.json").read_text()
    assert json.loads(raw)["run_id"] == run["run_id"]
    assert {"run.json", "summary.md"} == {item.name for item in target.iterdir()}
    assert "synthetic" in (target / "summary.md").read_text().casefold()
    assert not any(forbidden in raw for forbidden in ("How many moons", "Synthetic reference.", "Return timeout.",
                                                      "Reading room upstairs", "authorization", "raw_response"))
    with pytest.raises(FileExistsError):
        write_artifacts(run, tmp_path)


@pytest.mark.asyncio
async def test_unknown_reference_model_fails_before_gateway_start():
    workload, checksum = load_workload(WORKLOAD)
    with pytest.raises((KeyError, ValueError)):
        await run_benchmark(workload, checksum, BenchmarkConfig(fixed_model="no-model"), project_root=ROOT)
