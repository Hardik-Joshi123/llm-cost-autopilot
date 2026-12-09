"""Bounded T100 evaluation using the protected datasets and disposable gateways."""

import argparse
import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import importlib.metadata
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter, process_time
import tracemalloc
from uuid import uuid4

from sqlalchemy import insert, text

from llm_cost_router.benchmarking.observability import configured
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.benchmarking.security_hardening import environment, policy, quota_state
from llm_cost_router.benchmarking.security_isolation import counts, exchange, provision
from llm_cost_router.benchmarking.verification import FOREGROUND, _count_kind, _fixtures, _sample, _sdk_for
from llm_cost_router.classifier.analysis import analyze_request
from llm_cost_router.classifier.dataset import SplitManifest, load_dataset, partition
from llm_cost_router.classifier.supervised import TARGETS, load_trusted_bundle, model_input, ranked_predictions
from llm_cost_router.classifier.train_supervised import ABSTAIN, _slice_metrics, decisions, measures, target_label
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.learning_models import LearningRequest
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall
from llm_cost_router.evaluation.dataset import load_corpus, read_protected_inputs
from llm_cost_router.learning.feedback import LearningStore, Scope
from llm_cost_router.learning.history import Window, read_history
from llm_cost_router.observability.telemetry import binding
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router

ROOT = Path(__file__).resolve().parents[1]
PROTECTED_REFERENCE = "benchmarks/reference/b26-protected"
CLASSIFIER_REFERENCE = "benchmarks/reference/b09/evaluation.json"
MATRIX = {
    "unary": (1, 2, 5, 10),
    "read": (1, 2, 5, 10),
    "sse": (1, 5),
    "mixed": (5, 10),
}
SAMPLES = 20
HISTORY = (100, 500, 1000)
PROMPT = {"prompt": "Extract the synthetic identifier A12 from this sentence.", "max_tokens": 24}
FROZEN = (
    "benchmarks/fixtures/baseline-v1.json",
    "config/routing.yaml",
    "data/classifier/b09-v1/examples.jsonl",
    "data/classifier/b09-v1/manifest.json",
    "data/classifier/b09-v1/splits.json",
    "data/classifier/models/b09-v1/estimators.joblib",
    "data/classifier/models/b09-v1/manifest.json",
    CLASSIFIER_REFERENCE,
    "datasets/evaluation/b12-v1/cases.jsonl",
    "datasets/evaluation/b12-v1/responses.jsonl",
    f"{PROTECTED_REFERENCE}/manifest.json",
    "deploy/docker/requirements-prod.txt",
    "deploy/ci/requirements-verification.txt",
    "frontend/package-lock.json",
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: object) -> None:
    if path.exists():
        raise FileExistsError(f"Evidence already exists at {path}. Choose a fresh output directory.")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")


def freeze(output: Path) -> None:
    baseline = ROOT / PROTECTED_REFERENCE
    fields = {"pricing", "policies", "configuration", "policy_fingerprint", "policy", "manifest", "workload",
              "workload_sha256", "frozen_policy", "held_out_cases_sha256", "fixture_sha256", "dataset_sha256"}
    frozen = {}
    for item in sorted(baseline.glob("*/**/run.json")):
        data = json.loads(item.read_bytes())
        frozen[item.relative_to(baseline).as_posix()] = {"sha256": digest(item),
            **{key: data[key] for key in sorted(fields & data.keys())}}
    save(output / "workload-manifest.json", {"version": "b28-v1", "kind": "synthetic fixture",
         "files": {name: digest(ROOT / name) for name in FROZEN}, "protected_snapshots": frozen,
         "load": {"concurrency": MATRIX, "samples_per_cell": SAMPLES, "warmups_per_cell": 1,
                  "prompt": PROMPT, "read_path": "/v1/models", "timeout_per_cell_seconds": 90,
                  "selection": "legacy gpt-4o-mini, tenant-authenticated, verification off"},
         "history": {"scope_sizes": HISTORY, "accepted_bound": 500, "warm_reads": 8},
         "verification_control": {"workload": "B13 ordered fixtures", "verification": "off", "concurrency": 1,
                                  "per_request_timeout_seconds": 5},
         "populations": {
             "requested": "Every scheduled case, including failure, withholding and unsupported capabilities.",
             "delivered": "Completed JSON or SSE with answer content.",
             "evaluated": "Delivered answers with a compatible deterministic pass/fail label.",
             "matched": "Same workload case and repeat, requiring each reported metric's evidence in both arms.",
             "financially_complete": "All relevant attempt charges recorded with a complete parent total."},
         "environment": {"os": platform.platform(), "python": platform.python_version(), "cpu_threads": os.cpu_count(),
                         "packages": {name: importlib.metadata.version(name) for name in
                                      ("httpx", "SQLAlchemy", "scikit-learn", "numpy", "pytest")},
                         "native_threads": {name: os.environ.get(name) for name in
                                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}})


def classifier() -> dict:
    directory = ROOT / "data/classifier/b09-v1"
    samples, checksum = load_dataset(directory / "examples.jsonl")
    split_path = directory / "splits.json"
    dataset = json.loads((directory / "manifest.json").read_bytes())
    assert dataset["dataset_sha256"] == checksum and dataset["splits_sha256"] == digest(split_path)
    partitions = partition(samples, SplitManifest.model_validate_json(split_path.read_bytes()), checksum)
    bundle = load_trusted_bundle(ROOT / "data/classifier/models", "b09-v1")
    assert bundle.manifest.dataset_sha256 == checksum and bundle.manifest.split_sha256 == digest(split_path)
    held = partitions["test"]
    deterministic = [analyze_request(row.request) for row in held]
    inputs = [model_input(row.request, result.features) for row, result in zip(held, deterministic, strict=True)]
    old = json.loads((ROOT / CLASSIFIER_REFERENCE).read_bytes())
    targets = {}
    for target in TARGETS:
        ranked = ranked_predictions(bundle.estimators[target], inputs)
        truth = [target_label(row, target) for row in held]
        threshold = bundle.manifest.targets[target].threshold
        predictions = {
            "selected_raw": decisions(inputs, ranked, 0),
            "selected": decisions(inputs, ranked, threshold),
            "b08_heuristic": [
                row.task.primary if target == "category" else row.complexity.level if row.complexity.level != "unknown" else ABSTAIN
                for row in deterministic],
        }
        metrics = {key: measures(target, truth, values) for key, values in predictions.items()}
        targets[target] = {"threshold": threshold, "held_out": metrics,
            "historical_metric_parity": {key: metrics[key] == old["targets"][target]["held_out"][key] for key in metrics},
            "slices": _slice_metrics(target, held, truth, predictions),
            "disagreements": sum(a != b for a, b in zip(predictions["selected"], predictions["b08_heuristic"], strict=True))}
    return {"dataset_sha256": checksum, "splits_sha256": digest(split_path),
            "estimator_sha256": digest(ROOT / "data/classifier/models/b09-v1/estimators.joblib"),
            "partitions": {key: len(rows) for key, rows in partitions.items()}, "targets": targets}


def latency(values: list[float]) -> dict:
    samples = sorted(values)
    size = len(samples)
    if size == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {"count": size, "mean": round(mean(samples), 3), "median": round(median(samples), 3),
            "p90": round(samples[ceil(size * .90) - 1], 3) if size >= 20 else None,
            "p95": round(samples[ceil(size * .95) - 1], 3) if size >= 20 else None, "max": round(samples[-1], 3)}


async def verification_control() -> dict:
    dataset = ROOT / "datasets/evaluation/b12-v1"
    corpus = load_corpus(dataset / "cases.jsonl", dataset / "responses.jsonl", protected=read_protected_inputs(ROOT))
    fixtures = _fixtures(corpus)
    pricing = _fixtures_for({FOREGROUND, "gpt-4o", "claude-sonnet-5"})
    async with isolated_gateway(pricing, 5, ROOT) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), FOREGROUND)))
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
        app.state.verification_mode = "off"
        app.state.verification_policy = None
        app.state.verification_origin = "synthetic_fixture"
        app.state.providers["openai"]._client.chat.completions.create = _sdk_for(fixtures)
        cases = [await _sample(app, ledger, fixture) for fixture in fixtures]
    assert all(case["calls"] == 1 and case["decision"]["status"] == "disabled" for case in cases)
    return {"mode": "off", "model": FOREGROUND, "protected_case_sha256": corpus.case_sha256,
            "protected_answer_sha256": corpus.fixture_sha256, "metrics": _count_kind(cases), "cases": cases}


def load_summary(rows: list[dict], elapsed: float) -> dict:
    deliveries = sum(item["delivered"] for item in rows)
    reads = sum(item["read_success"] for item in rows)
    invocations = sum(item["mock_invocations"] for item in rows)
    return {"requested": len(rows), "delivered": deliveries, "successful_reads": reads, "mock_invocations": invocations,
            "failures": len(rows) - deliveries - reads, "status": dict(Counter(item["status"] for item in rows)),
            "financial_denials": sum((item["code"] or "").startswith("BUDGET_") for item in rows),
            "rate_limit_denials": sum(item["status"] == 429 for item in rows), "wall_seconds": round(elapsed, 5),
            "requests_per_second": round(len(rows) / elapsed, 3),
            "deliveries_per_second": round(deliveries / elapsed, 3), "reads_per_second": round(reads / elapsed, 3),
            "dispatches_per_second": round(invocations / elapsed, 3),
            "latency_ms": latency([item["ms"] for item in rows]),
            "sse_start_at_application_ms": latency([item["sse_start_ms"] for item in rows if item["sse_start_ms"] is not None]),
            "sse_first_delta_at_application_ms": latency([item["first_delta_ms"] for item in rows if item["first_delta_ms"] is not None]),
            "sse_total_ms": latency([item["ms"] for item in rows if item["operation"] == "sse"]),
            "sse_complete": sum(item["operation"] == "sse" and item["delivered"] for item in rows),
            "sse_partial": sum(item["operation"] == "sse" and item["first_delta_ms"] is not None
                               and not item["delivered"] for item in rows),
            "sse_canceled": sum(item["operation"] == "sse" and item["status"] is None for item in rows),
            "sse_without_complete_charge": sum(item["operation"] == "sse" and item["complete_usd"] is None for item in rows)}


async def load() -> dict:
    results = []
    async with environment(ROOT) as (app, _, tenant):
        actor = provision(tenant, "T100 load", capacity="100")
        ledger = tenant.services(actor.actor(tenant)).ledger
        for mode, levels in MATRIX.items():
            for concurrency in levels:
                quota_state(app, policy(org=100, project=100, credential=100))
                pending = asyncio.Semaphore(concurrency)

                async def request(index: int) -> dict:
                    async with pending:
                        operation = ("unary", "read", "sse")[index % 3] if mode == "mixed" else mode
                        started = perf_counter()
                        observed = {}

                        async def measured(scope, receive, send):
                            async def time_send(message):
                                if message["type"] == "http.response.start":
                                    observed["start"] = (perf_counter() - started) * 1000
                                elif (message["type"] == "http.response.body"
                                      and message.get("body", b"").startswith(b"event: delta")):
                                    observed.setdefault("delta", (perf_counter() - started) * 1000)
                                await send(message)
                            await app(scope, receive, time_send)

                        result, packet = await exchange(measured, actor.key, project=actor.project,
                            tag=f"b28-{mode}-{concurrency}-{index}",
                            path="/v1/models" if operation == "read" else "/v1/completions",
                            method="GET" if operation == "read" else "POST",
                            body=None if operation == "read" else {**PROMPT, "stream": operation == "sse"})
                        return {"index": index, "operation": operation, "status": result["status"], "code": result["code"],
                            "ms": result["ms"], "mock_invocations": result["calls"], "request": result["request"],
                            "read_success": operation == "read" and result["status"] == 200,
                            "delivered": operation != "read" and result["status"] == 200
                                         and packet.get("outcome") == "completed" and bool(packet.get("output")),
                            "sse_start_ms": observed.get("start") if operation == "sse" else None,
                            "first_delta_ms": observed.get("delta") if operation == "sse" else None}

                async with asyncio.timeout(90):
                    await request(-1)
                    before = counts(tenant)
                    cpu, start = process_time(), perf_counter()
                    rows = await asyncio.gather(*(request(index) for index in range(SAMPLES)))
                    wall, cpu_time = perf_counter() - start, process_time() - cpu
                after = counts(tenant)
                for row in rows:
                    charge = aggregate_request(ledger, row.pop("request")) if row["request"] else None
                    row["complete_usd"] = charge.total if charge else None
                    row["known_usd"] = charge.known_subtotal if charge else None
                measurements = load_summary(rows, wall)
                ledger_delta = {key: after[key] - before[key] for key in before}
                assert ledger_delta["attempts"] == measurements["mock_invocations"]
                result = {"mode": mode, "concurrency": concurrency, "cpu_seconds": round(cpu_time, 4),
                          "measurements": measurements, "rows": rows, "ledger_delta": ledger_delta}
                results.append(result)
                print(f"{mode} at concurrency {concurrency}: {measurements['failures']} failures", flush=True)
    return {"backend": "disposable migrated SQLite, Redis quota protocol, mock SDK", "execution": "in-process ASGI",
            "telemetry_during_load": "off", "cells": results}


def profile_rows(ledger, scope: str, size: int, at: datetime) -> None:
    parents, calls, roots = [], [], []
    evidence = AttemptEvidence(status="completed", outcome="completed", received_response=True,
                               reported_model="gpt-4o-mini", latency_ms=25).model_dump(mode="json")
    for _ in range(size):
        identity, attempt, correlation = uuid4(), uuid4(), uuid4().hex
        parents.append({"id": identity, "request_id": correlation, "trace_id": correlation, "created_at": at,
                        "foreground_closed": True, "verification": "not_required", "attempt_count": 1})
        calls.append({"id": attempt, "request_id": identity, "sequence": 1, "purpose": "original", "provider": "openai",
                      "requested_model": "gpt-4o-mini", "created_at": at, "dispatched_at": at, "finalized_at": at,
                      "status": "completed", "evidence": evidence})
        roots.append({"request_id": identity, "scope": scope, "origin": "synthetic", "mode": "unary",
                      "task": "extraction", "complexity": "low", "enrolled_at": at,
                      "answer_id": attempt, "complete": True, "delivery": "json_sent", "partial": False,
                      "receipt_at": at, "settled_at": at})
    with ledger.sessions.begin() as session:
        session.execute(insert(AccountingRequest), parents)
        session.execute(insert(ProviderCall), calls)
        session.execute(insert(LearningRequest), roots)


async def history() -> dict:
    result = []
    async with environment(ROOT) as (_, ledger, _tenant):
        now = datetime.now(UTC)
        window = Window(now - timedelta(days=2), now, now)
        at = now - timedelta(days=1)
        profile_rows(ledger, "b28-unrelated", 100, at)
        for size in HISTORY:
            scope = f"b28-history-{size}"
            profile_rows(ledger, scope, size, at)
            store = LearningStore(ledger.sessions, Scope(deployment=scope), origin="synthetic")
            started = perf_counter()
            if size > window.limit:
                try:
                    read_history(store, window, origin="synthetic")
                except ValueError as error:
                    assert "exceeds the history bound" in str(error)
                    result.append({"requested_scope_rows": size, "status": "bound_rejected",
                                   "guard_ms": round((perf_counter() - started) * 1000, 3)})
                    continue
                raise AssertionError("The history size guard returned a partial cohort.")
            assert len(read_history(store, window, origin="synthetic")) == size
            runtime, exporter, _ = configured()
            try:
                samples = []
                for _ in range(8):
                    exporter.clear()
                    cpu = process_time()
                    with binding(runtime):
                        entries = read_history(store, window, origin="synthetic")
                    spans = exporter.get_finished_spans()
                    parent = next(span for span in spans if span.name == "history.read")
                    assert len(entries) == size and all(item.features.scope == scope for item in entries)
                    times = {name: sum((span.end_time - span.start_time) / 1e6 for span in spans if span.name == name)
                             for name in ("history.read", "history.query", "history.cohort")}
                    samples.append({"cpu_ms": (process_time() - cpu) * 1000, "times_ms": times,
                                    "queries": parent.attributes["autopilot.count.queries"],
                                    "materialized_rows": parent.attributes["autopilot.count.rows"]})
                tracemalloc.start()
                try:
                    read_history(store, window, origin="synthetic")
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                with ledger.sessions() as session:
                    plan = list(session.execute(text("EXPLAIN QUERY PLAN SELECT request_id FROM learning_requests "
                        "WHERE scope=:scope AND origin='synthetic' AND enrolled_at>=:start AND enrolled_at<:end "
                        "ORDER BY enrolled_at,request_id LIMIT 501"),
                        {"scope": scope, "start": window.start, "end": window.end}))
                result.append({"requested_scope_rows": size, "status": "completed", "samples": samples,
                               "latency_ms": latency([item["times_ms"]["history.read"] for item in samples]),
                               "sqlite_index_plan": [row[-1] for row in plan], "python_allocation_peak_bytes": peak})
            finally:
                runtime.close()
    return {"backend": "migrated SQLite", "seed": "synthetic roots with one committed attempt each",
            "foreign_scope_exclusion": 100, "maximum_read_scope": 500, "cohorts": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "classifier", "load", "history", "verification-control"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        freeze(args.output)
        return
    frozen = json.loads((args.output / "workload-manifest.json").read_bytes())
    if any(digest(ROOT / name) != expected for name, expected in frozen["files"].items()):
        raise ValueError("A frozen workload input changed.")
    if args.mode == "classifier":
        result = classifier()
    elif args.mode == "load":
        result = asyncio.run(load())
    elif args.mode == "history":
        result = asyncio.run(history())
    else:
        result = asyncio.run(verification_control())
    save(args.output / (args.mode + ("-results.json" if args.mode == "load" else ".json")), result)


if __name__ == "__main__":
    main()
