"""Run the bounded B10 evidence audit, synthetic holdout and profiling trials."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from math import ceil
from pathlib import Path
import json
import sqlite3
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router import settings  # noqa: E402
from llm_cost_router.api.schemas import CompletionRequest  # noqa: E402
from llm_cost_router.classifier.request_features import extract_features  # noqa: E402
from llm_cost_router.cost.activation import ExecutionPricing, PricingConfiguration  # noqa: E402
from llm_cost_router.cost.estimation import EstimateAssumptions, estimate_cost  # noqa: E402
from llm_cost_router.cost.pricing import PricingConditions, PricingContext, PricingRates, PricingRecord, PricingRegistry  # noqa: E402
from llm_cost_router.models.capabilities import GATEWAY_CAPABILITIES, ModelCapabilities, ProviderCapability as Cap  # noqa: E402
from llm_cost_router.models.types import ModelConfig, Tier  # noqa: E402
from llm_cost_router.providers.interface import ProviderRequest  # noqa: E402
from llm_cost_router.router.eligibility import ModelIdentity  # noqa: E402
from llm_cost_router.router.prediction_evidence import (  # noqa: E402
    EvidenceBook, EvidenceSnapshot, LatencyObservation, OutputObservation, QualityMethod, QualityObservation, Record,
)
from llm_cost_router.router.prediction_metrics import prediction_metrics  # noqa: E402
from llm_cost_router.router.profiles import profile_candidates  # noqa: E402

AT = datetime(2026, 1, 20, tzinfo=UTC)
CONTEXT = PricingContext(execution="cloud_api", service_tier="standard", region="global",
                         channel="direct", modality="text", speed="standard")
METHOD = QualityMethod(method="synthetic-comparison-v1", evaluator="fixture-evaluator", reference="fixture-reference",
                       scale_min=0, scale_max=1, selection="selective")
BENCHMARK_INPUT = "Summarize the notice for a rehearsal. The horn test will take place after the safety walk."


def audit_sources() -> dict:
    path = settings.DB_PATH
    wal = Path(str(path) + "-wal").is_file()
    sqlite: dict = {"available": path.is_file(), "wal_present": wal, "mode": "read_only_immutable"}
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            sqlite["strict_ledger_tables_present"] = sorted(tables & {"requests", "provider_calls", "reconciliation_records"})
            if "request_log" in tables:
                sqlite["requests"] = dict(zip(
                    ("count", "with_output_tokens", "with_latency", "with_quality", "with_error", "first_day", "last_day"),
                    db.execute("SELECT count(*),count(output_tokens),count(latency_ms),count(quality_score),count(error),"
                               "min(date(timestamp)),max(date(timestamp)) FROM request_log").fetchone(), strict=True,
                ))
                sqlite["provider_counts"] = dict(db.execute(
                    "SELECT CASE WHEN provider IN ('anthropic','gemini','ollama','openai') THEN provider ELSE 'other' END AS key,"
                    "count(*) FROM request_log GROUP BY key ORDER BY key",
                ).fetchall())
                # These are trusted aliases, never arbitrary stored labels or user data.
                sqlite["model_counts"] = dict(db.execute(
                    "SELECT model_id,count(*) FROM request_log WHERE model_id IN (?,?,?,?,?) GROUP BY model_id",
                    ("gpt-4o-mini", "gpt-4o", "claude-haiku-4-5", "claude-sonnet-5", "gemini-3-flash"),
                ).fetchall())
            if "classifier_failures" in tables:
                count, with_score = db.execute("SELECT count(*),count(quality_score) FROM classifier_failures").fetchone()
                sqlite["classifier_feedback"] = {"count": count, "with_score": with_score}
    synthetic = []
    reports = ROOT / "reports/benchmarks"
    local_runs = [path for path in sorted(reports.glob("**/run.json"))
                  if path.parent.parent.name in {"benchmarks", "b08-regression", "b09-regression"}]
    reference = ROOT / "benchmarks/reference/b07/run.json"
    for run_path in local_runs or [reference]:
        with run_path.open("rb") as handle:
            payload = handle.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("Reference run exceeds the audit size bound.")
        run = json.loads(payload)
        rows = run["samples"]
        synthetic.append({"run_id": run["run_id"], "recorded_at": run["recorded_at"], "profiles": len(rows),
                          "coverage": dict(Counter(row["outcome"] for row in rows)),
                          "provider_model_identities": sorted({row["native_model"] for row in rows}),
                          "with_first_delta": sum(row["first_delta_ms"] is not None for row in rows),
                          "origin": "synthetic_benchmark", "eligible_for_real_prediction": False})
    return {"sqlite": sqlite, "synthetic_benchmarks": synthetic,
            "strict_postgresql": "no_authorized_verified_prediction_source_inspected",
            "observed_compatible_real_rows_available": {"output": 0, "latency": 0, "quality": 0},
            "scope": "Available verified sources only. Existing schemas cannot establish provenance for uninspected records.",
            "training": "none_insufficient_compatible_real_data"}


def fixtures() -> tuple[dict[str, ModelConfig], PricingConfiguration, PricingRegistry, EvidenceSnapshot]:
    models = {
        alias: ModelConfig(
            id=alias, provider="openai", provider_model_name=f"fixture-{alias}", model_revision="fixture-v1",
            cost_per_input_token=0, cost_per_output_token=0, quality_tier=Tier.TIER_1, max_output_tokens=256,
            context_window_tokens=8192, context_window_scope="input_and_output",
            capabilities=ModelCapabilities(supported=GATEWAY_CAPABILITIES if alias != "c" else GATEWAY_CAPABILITIES - {Cap.STREAMING},
                                           unsupported={Cap.STREAMING} if alias == "c" else set()),
        )
        for alias in ("a", "b", "c", "d")
    }
    records: list[Record] = []
    prices = []
    for alias, expected, duration, score in (("a", 20, 900, .78), ("b", 60, 1400, .91)):
        model = models[alias]
        prices.append(PricingRecord(
            id=f"fixture-price-{alias}", provider="openai", native_model=model.provider_model_name, revision=model.model_revision,
            conditions=PricingConditions(service_tier="standard", region="global", channel="direct"),
            rates=PricingRates(standard_input=0, standard_output=100), provenance="Original synthetic B10 fixture",
            verification="operator_configured", effective_from=AT - timedelta(days=60),
            application_approved_at=AT - timedelta(days=60),
        ))
        for mode in ("unary", "stream"):
            def fields(kind: str, i: int) -> dict:
                return {
                    "id": f"{alias}-{mode}-{kind}-{i}", "origin": "synthetic", "identity": ModelIdentity.from_model(model),
                    "mode": mode, "context": CONTEXT, "outcome": "completed", "observed_at": AT - timedelta(days=i + 1),
                }
            for i in range(1, 6):
                records.append(OutputObservation.model_validate({**fields("output", i),
                    "standard_output_tokens": expected + (i - 3) * 2, "output_control_tokens": 256}))
                records.append(QualityObservation.model_validate({**fields("quality", i),
                    "method": METHOD, "score": round(score + (i - 3) * .02, 2)}))
            for i in range(1, 21):
                records.append(LatencyObservation.model_validate({**fields("completion", i), "target": "adapter_completion",
                    "milliseconds": duration - 190 + 20 * (i - 1)}))
                if mode == "stream":
                    records.append(LatencyObservation.model_validate({**fields("first", i), "target": "first_delta",
                        "milliseconds": duration / 10 - 9.5 + (i - 1)}))
            records.append(LatencyObservation.model_validate({**fields("timeout", 2), "target": "adapter_completion",
                "outcome": "timeout", "milliseconds": 30000}))
    config = PricingConfiguration(executions=tuple(
        ExecutionPricing(provider="openai", native_model=row.provider_model_name, context=CONTEXT) for row in models.values()
    ))
    return models, config, PricingRegistry(records=tuple(prices)), EvidenceSnapshot(
        origin="synthetic", source="deterministic_fixture", records=tuple(records),
    )


def experiment() -> tuple[dict, dict]:
    models, config, registry, snapshot = fixtures()
    priced = EvidenceBook(snapshot)
    adapters = {"openai": GATEWAY_CAPABILITIES}
    results: dict = {"origin": "synthetic", "split": "fixed training history followed by three protected days",
                     "training_window": "30 calendar days before each cutoff", "predicted_target": {}, "support": {}}
    batches = []
    for mode in ("stream", "unary"):
        body = CompletionRequest(prompt=BENCHMARK_INPUT, stream=mode == "stream")
        for day in (0, 1, 2):
            at = AT + timedelta(days=day)
            batches.append(profile_candidates(body, extract_features(body), models, adapters, pricing=config, prices=registry,
                                              history=priced, at=at))
    fixture = batches[0]
    a, b, c, d = fixture.candidates
    assert a.cost and b.cost and a.quality and b.quality and d.cost and d.quality
    assert (a.cost.foreground_estimate, b.cost.foreground_estimate, a.quality.score, b.quality.score) == (
        Decimal(".002"), Decimal(".006"), .78, .91,
    )
    assert c.eligibility.state == "ineligible" and d.eligibility.state == "eligible" and d.cost.foreground_estimate is None
    results["worked_streaming_profiles"] = [row.model_dump(mode="json") for row in fixture.candidates]
    predictions: dict[str, list] = {}
    baselines: dict[str, list] = {}
    for i, batch in enumerate(batches):
        day = i % 3
        for entry in batch.candidates:
            alias = entry.eligibility.alias
            if alias not in ("a", "b"):
                continue
            assert entry.cost and entry.quality
            base_adjustment = (0, 3, -1)[day]
            ground_tokens = (20 if alias == "a" else 60) + base_adjustment
            ground_duration = (900 if alias == "a" else 1400) + (10, 120, -60)[day]
            ground_score = Decimal(".78" if alias == "a" else ".91") + (Decimal(0), Decimal(".02"), Decimal("-.04"))[day]
            output = entry.cost.predicted_output_tokens
            cost = entry.cost.foreground_estimate
            completion = next(item for item in entry.latency if item.target == "adapter_completion")
            first = next((item for item in entry.latency if item.target == "first_delta"), None)
            last_completion = (900 if alias == "a" else 1400) - 190
            truth_cost = estimate_cost(
                models[alias], ProviderRequest(model=models[alias].provider_model_name, prompt=BENCHMARK_INPUT),
                registry=registry, context=CONTEXT, at=AT + timedelta(days=day), revision="fixture-v1",
                assumptions=EstimateAssumptions(expected_output_tokens=ground_tokens),
            ).total
            cap_baseline = estimate_cost(
                models[alias], ProviderRequest(model=models[alias].provider_model_name, prompt=BENCHMARK_INPUT),
                registry=registry, context=CONTEXT, at=AT + timedelta(days=day), revision="fixture-v1",
            ).total
            comparisons = {
                "output_tokens": (output, ground_tokens, 256),
                "foreground_usd": (cost, truth_cost, cap_baseline),
                "adapter_completion_ms": (completion.median_ms, ground_duration, last_completion),
                "quality_score": (entry.quality.score, ground_score, Decimal(".74" if alias == "a" else ".87")),
            }
            if first is not None:
                comparisons["first_delta_ms"] = (first.median_ms, Decimal(ground_duration) / 10,
                                                  Decimal(90 if alias == "a" else 140) - Decimal("9.5"))
            for key, (predicted, observed, baseline) in comparisons.items():
                truth = Decimal(str(observed)) if observed is not None else None
                predictions.setdefault(key, []).append((Decimal(str(predicted)) if predicted is not None else None, truth))
                baselines.setdefault(key, []).append((Decimal(str(baseline)) if baseline is not None else None, truth))
            results["support"][alias] = {"output": entry.cost.evidence.used, "adapter_latency": completion.evidence.used,
                                         "quality": entry.quality.evidence.used, "holdout": 6}
    results["fixture_definition"] = {
        "source": snapshot.source, "origin": snapshot.origin, "record_count": len(snapshot.records),
        "train_anchor": AT.isoformat(), "candidate_aliases": list(models), "b07_examples_used": 0,
        "baseline": "B05 model cap for output/cost; most recent compatible measurement for timing/quality",
    }
    for key in predictions:
        results["predicted_target"][key] = {"median_estimator": prediction_metrics(predictions[key]),
                                            "baseline": prediction_metrics(baselines[key])}
    return results, timings(models, config, registry, priced, adapters)


def timings(models, config, registry, populated, adapters) -> dict:
    cases = {
        "short": CompletionRequest(prompt="What does a barometer measure?"),
        "medium": CompletionRequest(prompt="Design a small queue for a library repair desk with ticket priorities and fair access."),
        "long": CompletionRequest(prompt="Summarize the note: " + "The repaired door now opens outwards. " * 1300),
        "conversation": CompletionRequest(messages=[{"role": "assistant", "content": "The guards are scripted."},
                                                    {"role": "user", "content": "Explain the last change to their state machine."}]),
        "multilingual": CompletionRequest(prompt="दुकान के बारे में इस संदेश का सारांश दें।"),
    }
    results = {}
    for name, body in cases.items():
        features = extract_features(body)
        for label, history in (("cold", EvidenceBook()), ("synthetic", populated)):
            runs = [profile_candidates(body, features, models, adapters, pricing=config, prices=registry, history=history, at=AT)
                    for _ in range(45)]
            measures = [run.timing for run in runs[5:] if run.timing is not None]
            if len(measures) != 40:
                raise RuntimeError("A profiling timing sample is missing.")
            profile = measures[-1]
            result: dict = {"candidate_count": len(runs[-1].candidates), "characters": features.characters,
                            "history_lookups": profile.history_lookups, "database_queries": profile.database_queries}
            for field in ("eligibility_ms", "cost_ms", "latency_ms", "quality_ms", "elapsed_ms"):
                values = sorted(getattr(row, field) for row in measures)
                result[field] = {"median": median(values), "p95": values[ceil(len(values) * .95) - 1]}
            results[f"{name}_{label}"] = result
    return {"warmup": 5, "observations_per_case": 40, "includes_request_analysis": False, "unit": "ms", "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ml/b10")
    args = parser.parse_args()
    audit = audit_sources()
    result, measurements = experiment()
    args.output.mkdir(exist_ok=False, parents=True)
    for name, payload in (("evidence-audit", audit), ("synthetic-evaluation", result), ("timings", measurements)):
        (args.output / f"{name}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n", encoding="utf-8",
        )
    print(args.output)


if __name__ == "__main__":
    main()
