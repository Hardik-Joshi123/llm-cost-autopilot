"""Strict, offline gateway comparison using only deterministic fixture observations."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from llm_cost_router.benchmarking.metrics import Sample, Workload, _latencies, comparisons, metrics
from llm_cost_router.benchmarking.runner import _fixtures_for, _sample, _serialize, isolated_gateway
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.config import load_routing_config
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import (
    EvidenceBook, EvidenceSnapshot, LatencyObservation, OutputObservation, QualityMethod,
    QualityObservation, Record,
)
from llm_cost_router.router.router import Router

METHOD = QualityMethod(
    method="b11-fixture-rubric-v1", evaluator="b11-fixture-evaluator", reference="b11-fixture-reference",
    scale_min=0, scale_max=1, selection="documented_all",
)
# Standard output tokens, adapter milliseconds and scale-bound rubric score.
FIXTURE = {
    "gpt-4o-mini": (65, 690, 0.65),
    "gpt-4o": (90, 1200, 0.87),
    "claude-haiku-4-5": (55, 780, 0.78),
    "claude-sonnet-5": (110, 1400, 0.98),
    "gemini-3-flash": (40, 660, 0.72),
}


def synthetic_history(pricing: PricingConfiguration, at: datetime) -> EvidenceSnapshot:
    records: list[Record] = []
    for alias, (tokens, timing, quality) in FIXTURE.items():
        identity = ModelIdentity.from_model(MODEL_REGISTRY[alias])
        context = pricing.context_for(identity.provider, identity.native_model)
        for mode in ("unary", "stream"):
            for offset in range(1, 6):
                common: dict[str, Any] = {
                    "identity": identity, "context": context, "origin": "synthetic", "outcome": "completed",
                    "observed_at": at - timedelta(days=offset), "mode": mode,
                }
                tag = f"b11-{alias}-{mode}-{offset}"
                records.extend((
                    OutputObservation(id=f"{tag}-output", standard_output_tokens=tokens, **common),
                    LatencyObservation(id=f"{tag}-latency", target="adapter_completion", milliseconds=timing, **common),
                    QualityObservation(id=f"{tag}-quality", method=METHOD, score=quality, **common),
                ))
    return EvidenceSnapshot(origin="synthetic", source="deterministic_fixture", records=tuple(records))


def benchmark_policy(name: str) -> RoutingPolicy:
    weights = {"cost": 100, "latency": 1, "quality": 1} if name != "quality-first" else {
        "cost": 1, "latency": 1, "quality": 100,
    }
    return RoutingPolicy.model_validate({
        "id": name, "weights": weights, "quality_method": METHOD, "cost": {"lower": 0, "upper": "0.003"},
        "min_quality": "0.80" if name == "blocked-cold-start" else None,
    })


def _routing_metrics(evidence: list[dict[str, Any]], samples: list[Sample]) -> dict[str, Any]:
    decisions = [item["decision"] for item in evidence if "decision" in item]
    candidates = [candidate for row in decisions for candidate in row["ranking"]["candidates"]]
    available = Counter(
        trace["objective"] for row in candidates for trace in row["objectives"] if trace["value"] is not None
    )
    decisions_by_method = Counter(row["method"] for row in decisions)
    selected = Counter(sample.model for sample in samples if sample.ledger_id and sample.model)
    timing_keys = {key for row in evidence for key in row.get("timing_ms", {})}
    return {
        "selection_methods": dict(decisions_by_method), "durable": sum(row["persistence"] == "durable" for row in decisions),
        "executed_models": dict(selected),
        "legacy_disagreements": sum(row["execution_target"] not in (None, row["legacy"]) for row in decisions),
        "objective_available": dict(available), "candidates": dict(Counter(row["status"] for row in candidates)),
        "eligibility": dict(Counter(row["eligibility"]["state"] for row in candidates)),
        "exclusions": dict(Counter(reason for row in candidates if row["status"] == "excluded" for reason in row["reasons"])),
        "constraints": dict(Counter(f'{item["objective"]}:{item["state"]}' for row in candidates for item in row["constraints"])),
        "upstream_invocations": sum(item.get("upstream_invocations", 0) for item in evidence),
        "local_timings_ms": {key: _latencies([row.get("timing_ms", {}).get(key) for row in evidence])
                             for key in sorted(timing_keys)},
    }


async def run_intelligent(
    workload: Workload, checksum: str, baseline: dict[str, Any], *, root: Path, timeout: float,
) -> dict[str, Any]:
    if baseline["workload"]["sha256"] != checksum:
        raise ValueError("Reference benchmark must use the same protected workload.")
    pricing = _fixtures_for(set(MODEL_REGISTRY))
    reference = {kind: [Sample.model_validate(row) for row in baseline["samples"] if row["policy"] == kind]
                 for kind in ("fixed", "routing")}
    at = datetime.now(UTC)
    snapshot = synthetic_history(pricing, at)
    history = EvidenceBook(snapshot)
    results = {}
    async with isolated_gateway(pricing, timeout, root) as (app, ledger):
        app.state.router = Router(load_routing_config(root / "config/routing.yaml"))
        app.state.routing_mode = "intelligent"
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
        for label in ("cost-first", "quality-first", "cold-start", "blocked-cold-start"):
            has_history = label in ("cost-first", "quality-first")
            app.state.experimental_routing_evidence = has_history
            app.state.candidate_history = history if has_history else EvidenceBook()
            app.state.pricing_registry = pricing.build_registry(PricingRegistry(records=())) if has_history else PricingRegistry(records=())
            policy = benchmark_policy(label)
            app.state.routing_policy = policy
            samples: list[Sample] = []
            details: list[dict[str, Any]] = []
            for case in workload.cases:
                row: dict[str, Any] = {"case_id": case.id}
                samples.append(await _sample(app, ledger, case, "routing", 1, timeout, routing_evidence=row))
                details.append(row)
            matched = {}
            for control, control_samples in reference.items():
                full, common = comparisons(control_samples, samples)
                matched[control] = {"all_requested": full.model_dump(mode="json"), "matched_complete": common.model_dump(mode="json")}
            results[label] = {
                "policy": policy.model_dump(mode="json"), "fingerprint": policy.fingerprint,
                "fixture_history": has_history, "fixture_prices": has_history, "metrics": metrics(samples),
                "routing": _routing_metrics(details, samples), "comparisons": matched,
                "samples": [sample.model_dump(mode="json") for sample in samples], "decisions": details,
            }
    return {
        "version": "b11-intelligent-v1", "run_id": uuid4().hex, "recorded_at": at.isoformat(),
        "workload": {"version": workload.version, "sha256": checksum}, "reference_run_id": baseline["run_id"],
        "configuration": {"timeout_seconds": timeout, "concurrency": 1, "repetitions": 1, "accounting": "strict_isolated",
                          "verification": "existing_gateway_policy"},
        "synthetic_evidence": {"version": "b11-fixture-v1", "observations": len(snapshot.records),
                               "sha256": sha256(snapshot.model_dump_json().encode()).hexdigest(), "inputs": FIXTURE},
        "runs": results,
        "limits": "Fixture responses, prices and predictions are synthetic. Local timings measure this offline runner.",
    }


def write_intelligent(run: dict[str, Any], destination: Path) -> Path:
    target = destination / f"b11-{run['run_id']}"
    target.mkdir(parents=True, exist_ok=False)
    (target / "run.json").write_text(json.dumps(run, indent=2, default=_serialize) + "\n", encoding="utf-8")
    lines = [
        "# B11 offline intelligent routing", "", run["limits"], "",
        "| Policy | Requested | Attempted | Completed | Complete accounting | Known USD subtotal |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in run["runs"].items():
        values = result["metrics"]
        lines.append(f"| {name} | {values['requested']} | {values['attempted']} | {values['completed']} | "
                     f"{values['complete_accounting']} | {values['known_subtotal']} |")
    lines.extend(["", "See `run.json` for linked decisions, method and model distributions, "
                   "fixture provenance, matched financial populations and timings."])
    (target / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
