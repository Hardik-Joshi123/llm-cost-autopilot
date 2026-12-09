from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_cost_router.cost.pricing import PricingContext
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.prediction_evidence import (
    EvidenceBook, EvidenceSnapshot, OutputObservation, load_real_evidence, recent,
)

NOW = datetime(2026, 5, 1, tzinfo=UTC)
CONTEXT = PricingContext(execution="cloud_api", service_tier="standard", region="global",
                         channel="direct", modality="text", speed="standard")
KEY = ModelIdentity(provider="openai", native_model="gpt-4o-mini", revision="v1")
ROOT = Path(__file__).resolve().parents[1]


def observation(kind, i=1, **overrides):
    return kind.model_validate({
        "id": f"sample-{i}", "identity": KEY, "origin": "synthetic", "observed_at": NOW - timedelta(days=i),
        "mode": "unary", "context": CONTEXT, "outcome": "completed", **overrides,
    })


def snapshot(*rows, origin="synthetic"):
    return EvidenceSnapshot(origin=origin, source="operator_attested" if origin == "real" else "deterministic_fixture",
                            records=rows)


def cohort(*rows, identity=KEY, mode="unary", context=CONTEXT):
    return EvidenceBook(snapshot(*rows)).for_model(identity, mode, context)


def test_bound_identity_context_and_mode_are_exact():
    sample = observation(OutputObservation, standard_output_tokens=5)
    assert cohort(sample).records == (sample,)
    for view in (
        cohort(sample, mode="stream"), cohort(sample, identity=KEY.model_copy(update={"revision": None})),
        cohort(sample, identity=KEY.model_copy(update={"provider": "anthropic"})),
        cohort(sample, context=CONTEXT.model_copy(update={"region": "eu"})),
    ):
        assert not view.records and view.state == "loaded"
    assert cohort(sample, context=PricingContext()).state == "execution_context_unverified"
    assert cohort(sample, context=CONTEXT.model_copy(update={"prompt_tokens": 80})).records == (sample,)


def test_date_cutoff_coverage_retains_failures_and_time_boundary():
    rows = [observation(OutputObservation, i, outcome=outcome) for i, outcome in (
        (0, "completed"), (2, "cancelled"), (30, "timeout"), (31, "failed"),
    )]
    view = cohort(*rows)
    fresh, coverage = recent(view, view.records, NOW)
    assert coverage.matched == 4 and coverage.fresh == coverage.used + 2
    assert coverage.stale == coverage.not_yet_observed == 1
    assert {row.outcome for row in fresh} == {"cancelled", "timeout"}
    assert {row.outcome: row.count for row in coverage.outcomes} == {row.outcome: 1 for row in rows}
    with pytest.raises(ValueError, match="aware"):
        recent(view, view.records, NOW.replace(tzinfo=None))


def test_real_loader_refuses_fixture_or_benchmark_and_requires_origin(tmp_path):
    sample = observation(OutputObservation, standard_output_tokens=0)
    file = tmp_path / "book.json"
    file.write_text(snapshot(sample).model_dump_json())
    with pytest.raises(ValueError, match="Synthetic"):
        load_real_evidence(file)
    benchmark = ROOT / "benchmarks/reference/b07/run.json"
    with pytest.raises(ValidationError):
        load_real_evidence(benchmark)
    with pytest.raises(ValidationError, match="origin"):
        snapshot(sample, origin="real")
    real = observation(OutputObservation, origin="real", standard_output_tokens=0)
    file.write_text(snapshot(real, origin="real").model_dump_json())
    found = load_real_evidence(file).for_model(KEY, "unary", CONTEXT)
    assert found.origin == "real" and found.records == (real,)


@pytest.mark.parametrize("overrides", [
    {"standard_output_tokens": -1}, {"standard_output_tokens": False}, {"observed_at": "2026-04-01"},
    {"context": PricingContext()}, {"context": CONTEXT.model_copy(update={"prompt_tokens": 4})},
])
def test_invalid_observations(overrides):
    with pytest.raises(ValidationError):
        observation(OutputObservation, **overrides)


def test_snapshot_refuses_duplicate_ids():
    row = observation(OutputObservation)
    with pytest.raises(ValidationError, match="Duplicate"):
        snapshot(row, row)
