"""Run controlled quality recovery through ASGI, normalized SDK fixtures and strict audit storage."""

import asyncio
from collections import Counter
from collections.abc import AsyncGenerator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import httpx
from openai import APIConnectionError, APITimeoutError
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from openai.types.chat import ChatCompletion
from starlette.concurrency import run_in_threadpool

from llm_cost_router.benchmarking.fixtures import Probe, Stream, _openai, invocation
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.runner import _fixtures_for, _scope, isolated_gateway
from llm_cost_router.benchmarking.verification import _compared
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.database.quality_audit import load_quality
from llm_cost_router.evaluation.contracts import EvaluationCase, EvaluationSummary, ObservedModel, Versioned
from llm_cost_router.evaluation.judge import JUDGE_METHOD, JudgeAssessment, JudgeScore
from llm_cost_router.evaluation.dataset import load_corpus, read_protected_inputs
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR
from llm_cost_router.evaluation.thresholds import Requirement, ThresholdPolicy, decide_quality
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import LocalBinding, VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy

ORIGINAL, ALTERNATIVE = "gpt-4o-mini", "gpt-4o"


@dataclass(frozen=True)
class RecoveryFixture:
    case: EvaluationCase
    metric: str
    original: str
    alternative: str
    expected_original: bool | None
    expected_alternative: bool | None
    incident: str = "normal"


def _cases(root: Path) -> tuple[RecoveryFixture, ...]:
    data = root / "datasets/evaluation/b12-v1"
    corpus = load_corpus(data / "cases.jsonl", data / "responses.jsonl", protected=read_protected_inputs(root))
    cases = {item.id: item for item in corpus.cases}
    # Original and alternative texts are explicitly authored fixture
    # responses. They are never included in a provider input payload.
    rows = (
        ("math-negative-floor", "numeric", "12", "-12", False, True, "normal"),
        ("math-juice-share", "numeric", "3/8 L", "0.375 mL", True, False, "normal"),
        ("math-rebate-total", "numeric", "210 credits", "200 credits", False, False, "normal"),
        ("math-balance-zero", "numeric", "0 or 1", "0", None, True, "normal"),
        ("math-sensor-increment", "numeric", "1 V", "undetermined", False, None, "normal"),
        ("math-salt-ratio", "numeric", "5/12", "refusal", False, None, "blocked"),
        ("math-half-fraction", "numeric", "2", "unused", False, None, "timeout"),
        ("qa-door-tally", "numeric", "14", "4", False, True, "missing_usage"),
        ("extract-invoice-shape", "json_content", '{"name":"Kite","amount":71}', '{"name":"Kite","amount":17}', False, True, "normal"),
        ("qa-tide-marker", "exact", "Pier Slate", "Pier Iris", False, True, "normal"),
    )
    return tuple(RecoveryFixture(cases[case_id], *values) for case_id, *values in rows)


def _binding(item: RecoveryFixture, *, stream: bool = False) -> LocalBinding:
    case = item.case.model_copy(update={"request": item.case.request.model_copy(update={"stream": stream})})
    threshold = ThresholdPolicy(id=f"quality-{item.metric}", requirements=(Requirement(
        id="required-fixture-check", method=LOCAL_EVALUATOR.identity, rubric=Versioned(id=case.rubric.id, version=case.rubric.version),
        metric=Versioned(id=item.metric), comparison="must_pass",
    ),))
    return LocalBinding(case=case, threshold=threshold)


def _wire(fixture: RecoveryFixture, *, stream: bool = False) -> Case:
    return Case(id=fixture.case.id, task=fixture.case.category,
                request=fixture.case.request.model_copy(update={"stream": stream}), answer=fixture.original)


class DisconnectStream(Stream):
    async def __aiter__(self) -> AsyncGenerator[Any, None]:
        yield self.events[0]
        await asyncio.Future()


def _sdk(fixtures: tuple[RecoveryFixture, ...], *, disconnect: bool = False):
    by_id = {item.case.id: item for item in fixtures}

    async def complete(*, model: str, stream: bool = False, messages=None, **kwargs):
        probe = invocation.get()
        fixture = by_id[probe.case.id]
        # Both foreground models receive the original task only.
        assert messages[-1]["content"] == probe.case.request.prompt
        raw = await _openai(model=model, stream=stream, messages=messages, **kwargs)
        if isinstance(raw, Stream):
            return DisconnectStream(raw.events) if disconnect else raw
        if model == ORIGINAL:
            return raw
        if fixture.incident == "timeout":
            raise APITimeoutError(request=httpx.Request("POST", "https://offline.invalid/completion"))
        if fixture.incident == "provider_error":
            raise APIConnectionError(request=httpx.Request("POST", "https://offline.invalid/completion"))
        completion = cast(ChatCompletion, raw)
        choice = completion.choices[0]
        choice = choice.model_copy(update={
            "message": choice.message.model_copy(update={"content": fixture.alternative}),
            "finish_reason": "content_filter" if fixture.incident == "blocked" else "stop",
        })
        # Identical model, prompt and answer fixtures have identical reported
        # usage across policies, independent of the upstream call's ordinal.
        input_tokens = 16 + (len(probe.case.request.prompt.encode("utf-8")) + 3) // 4
        output_tokens = max(1, len(fixture.alternative) // 4)
        usage = CompletionUsage(prompt_tokens=input_tokens, completion_tokens=output_tokens,
                                total_tokens=input_tokens + output_tokens,
                                prompt_tokens_details=PromptTokensDetails(cached_tokens=0))
        return completion.model_copy(update={"choices": [choice], "usage": None if fixture.incident == "missing_usage" else usage})

    return complete


async def _invoke(app, ledger, fixture: RecoveryFixture, *, streaming: bool = False, disconnect: bool = False) -> dict[str, Any]:
    wire = _wire(fixture, stream=streaming)
    probe = Probe(wire)
    scope = _scope()
    status = None
    received = False
    packets = []
    headers: dict[bytes, bytes] = {}
    start = perf_counter()
    delivered = None
    first_delta = asyncio.Event()

    async def receive():
        nonlocal received
        if received:
            if disconnect:
                await first_delta.wait()
                return {"type": "http.disconnect"}
            await asyncio.Future()
        received = True
        return {"type": "http.request", "body": wire.request.model_dump_json().encode(), "more_body": False}

    async def send(message):
        nonlocal status, delivered
        if message["type"] == "http.response.start":
            status = message["status"]
            headers.update(dict(message["headers"]))
        elif message["type"] == "http.response.body":
            packet = message.get("body", b"")
            packets.append(packet)
            if disconnect and packet.startswith(b"event: delta"):
                delivered = perf_counter()
                first_delta.set()
            if not message.get("more_body"):
                delivered = perf_counter()

    token = invocation.set(probe)
    try:
        async with asyncio.timeout(5):
            await app(scope, receive, send)
    finally:
        invocation.reset(token)
    finished = perf_counter()
    if probe.accounting_id is None or delivered is None:
        raise RuntimeError("Recovery workload lost accounting or transport evidence.")
    identity = probe.accounting_id
    summary = await run_in_threadpool(aggregate_request, ledger, identity)
    _, attempts = await run_in_threadpool(ledger.snapshot, identity)
    audits = {row.slot: row for row in await run_in_threadpool(load_quality, ledger.sessions, identity)}
    if summary.counts is None or summary.counts.potentially_dispatched != probe.calls:
        raise RuntimeError("Provider invocation count does not match the strict ledger.")
    payload = None
    native = None
    if not streaming:
        payload = json.loads(b"".join(packets))
        if status == 200:
            native = payload["model_used"]
            expected = fixture.alternative if native == ALTERNATIVE else fixture.original
            if payload["outcome"] == "blocked":
                expected = ""
            if payload["output"] != expected:
                raise RuntimeError("Delivered content does not belong to the recorded model.")
    if "selection" in audits and status == 200 and (
        "delivery" not in audits or audits["delivery"].payload["state"] != "json_sent"
        or audits["selection"].payload["selected"]["alias"] != native
    ):
        raise RuntimeError("Selected and sent evidence disagree.")
    if disconnect and ("delivery" not in audits or audits["delivery"].payload["state"] != "disconnected" or probe.calls != 1):
        raise RuntimeError("Disconnected stream lost delivery evidence or generated an alternative.")
    return {
        "case": fixture.case.id, "status": status, "delivered_model": native, "calls": probe.calls,
        "expected_original": fixture.expected_original, "expected_alternative": fixture.expected_alternative,
        "delivered_correct": (fixture.expected_alternative if native == ALTERNATIVE else fixture.expected_original) if native else None,
        "attempts": [{"id": str(attempt.id), "purpose": attempt.purpose, "status": attempt.status,
                      "provider": attempt.provider, "model": attempt.requested_model,
                      "predecessor": str(attempt.predecessor_id) if attempt.predecessor_id else None,
                      "settled_total": attempt.evidence.get("total") if attempt.evidence else None} for attempt in attempts],
        "audit": {slot: {"id": str(row.id), "record": row.payload} for slot, row in audits.items()},
        "accounting": summary.model_dump(mode="json"),
        "timing_ms": {
            **scope["state"].get("quality_recovery_timings", {}),
            "delivery": (delivered - start) * 1000, "post_delivery": (finished - delivered) * 1000,
        },
        "quality_status": headers.get(b"x-quality-status", b"").decode() or None,
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    quality: Counter[str] = Counter()
    delivery: Counter[str] = Counter()
    attempts: Counter[str] = Counter()
    escalation: Counter[str] = Counter()
    billed: dict[str, list[Decimal]] = {}
    for row in rows:
        audit = row["audit"]
        origin = audit.get("original_evaluation", {}).get("record")
        quality[origin["quality"]["status"] if origin else "unevaluated"] += 1
        plan = audit.get("escalation", {}).get("record")
        if plan:
            escalation[plan["state"]] += 1
        selection = audit.get("selection", {}).get("record")
        delivery[selection["disposition"] if selection else "no_selection"] += 1
        for attempt in row["attempts"]:
            attempts[attempt["purpose"]] += 1
            if attempt["settled_total"] is not None:
                billed.setdefault(attempt["purpose"], []).append(Decimal(attempt["settled_total"]))
    known = [Decimal(row["accounting"]["known_subtotal"]) for row in rows if row["accounting"]["known_subtotal"] is not None]
    complete = [Decimal(row["accounting"]["total"]) for row in rows if row["accounting"]["total"] is not None]
    relevant = [row for row in rows if row["expected_original"] is not None or row["expected_alternative"] is not None]
    originally_wrong = [row for row in rows if row["expected_original"] is False]
    tried = [row for row in originally_wrong if "authorization" in row["audit"]]
    corrected = sum(row["delivered_correct"] is True and row["delivered_model"] == ALTERNATIVE for row in tried)
    timings = {name for row in rows for name in row["timing_ms"]}
    return {
        "requests": len(rows), "original_quality": dict(quality), "escalation": dict(escalation), "delivery": dict(delivery),
        "attempts": dict(attempts), "provider_invocations": sum(row["calls"] for row in rows),
        "alternative_evaluations": sum("alternative_evaluation" in row["audit"] for row in rows),
        "delivered_quality": dict(Counter(row["quality_status"] or "unevaluated" for row in rows if row["delivered_model"])),
        "correct_delivered": sum(row["delivered_correct"] is True for row in relevant),
        "incorrect_delivered": sum(row["delivered_correct"] is False for row in relevant),
        "labeled_requests": len(relevant),
        "correct_original_withheld": sum(row["expected_original"] is True and row["status"] == 502 for row in relevant),
        "unknown_quality_delivered": sum(row["delivered_model"] is not None and row["delivered_correct"] is None for row in rows),
        "corrected": corrected, "tried_originally_incorrect": len(tried), "all_originally_incorrect": len(originally_wrong),
        "known_by_purpose_usd": {purpose: sum_known_amounts(values) for purpose, values in billed.items()},
        "known_subtotal_usd": sum_known_amounts(known), "financial_complete": len(complete),
        "complete_population_usd": sum_known_amounts(complete) if len(complete) == len(rows) else None,
        "unpriced_attempts": sum(row["accounting"]["counts"]["unpriced"] for row in rows),
        "timing_ms": {name: _latencies([row["timing_ms"].get(name) for row in rows]) for name in sorted(timings)},
    }


def worked_cost() -> dict[str, Decimal | None]:
    amount = 100 * Decimal(".001") + 15 * Decimal(".010") + 15 * Decimal(".002")
    alternative = 100 * Decimal(".010")
    return {"conditional": amount, "always": alternative, "difference": alternative - amount,
            "known_if_one_judge_missing": amount - Decimal(".002"), "savings_if_one_judge_missing": None}


def _conflicting_score(binding: LocalBinding, row: dict[str, Any]) -> dict[str, Any]:
    """Replay a measured local failure with a synthetic successful judge score."""
    local = EvaluationSummary.model_validate(row["audit"]["alternative_evaluation"]["record"]["local"])
    rubric = Versioned(id="fixture-relevance")
    threshold = binding.threshold.model_copy(update={"requirements": (*binding.threshold.requirements, Requirement(
        id="synthetic-judge-relevance", method=JUDGE_METHOD, rubric=rubric, metric=Versioned(id="relevance"),
        comparison="minimum_score", limit=Decimal(4),
    ))})
    judge_model = ObservedModel(provider="anthropic", native_model="claude-sonnet-5")
    judge = JudgeAssessment(rubric=rubric, status="evaluated", reason="synthetic_conflict_probe",
                            requested_judge=judge_model, observed_judge=judge_model,
                            evaluated_model=local.actual_model, independence="different_provider", reference_origin=None,
                            outcome="completed", mode="unary", population="b14-threshold-replay",
                            policy=Versioned(id=threshold.id, version=threshold.version),
                            at=datetime.now(UTC), provenance="synthetic_fixture", scores=(JudgeScore(dimension="relevance", score=5),))
    result = decide_quality(threshold, local=local, judge=judge)
    if result.status != "failed" or not result.conflicting_requirements:
        raise RuntimeError("A synthetic judge score overrode a measured mandatory local failure.")
    return {"source_case": row["case"], "provider_invocations": 0, "judge_provenance": judge.provenance,
            "decision": result.model_dump(mode="json")}


async def experiment(root: Path) -> dict[str, Any]:
    fixtures = _cases(root)
    pricing = _fixtures_for({ORIGINAL, ALTERNATIVE})
    records = tuple(record.model_copy(update={"rates": record.rates.model_copy(update={
        "standard_input": Decimal("10"), "standard_output": Decimal("30"),
    })}) if record.native_model == ALTERNATIVE else record for record in pricing.records)
    pricing = pricing.model_copy(update={"records": records})
    verification = VerificationPolicy(
        id="b14-local-only", population="protected-synthetic-task-sample", default_scope="required",
        max_operations=0, allow_stream=True,
        local_cases=tuple(_binding(case) for case in fixtures) + (_binding(fixtures[0], stream=True),),
    )
    policies = {
        "original-only": (ORIGINAL, RecoveryPolicy(id="original-only", candidates=(), replacement=False)),
        "always-alternative": (ALTERNATIVE, RecoveryPolicy(id="always-alternative", candidates=(), replacement=False)),
        "conditional": (ORIGINAL, RecoveryPolicy(id="conditional", candidates=(ALTERNATIVE,), allow_indeterminate=True)),
    }
    by_policy = {}
    async with isolated_gateway(pricing, 5, root) as (app, ledger):
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
        app.state.verification_mode = "selective"
        app.state.verification_policy = verification
        app.state.verification_origin = "synthetic_fixture"
        client = app.state.providers["openai"]._client
        client.chat.completions.create = _sdk(fixtures)
        for name, (model, recover) in policies.items():
            app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), model)))
            app.state.recovery_policy = recover
            by_policy[name] = [await _invoke(app, ledger, fixture) for fixture in fixtures]

        controlled = {}
        base = policies["conditional"][1]
        for name, changes in (("same_model", {"candidates": (ORIGINAL,)}), ("ceiling", {"ceiling_usd": Decimal(0)})):
            app.state.recovery_policy = base.model_copy(update=changes)
            controlled[name] = await _invoke(app, ledger, fixtures[0])
        app.state.recovery_policy = base
        full_registry = app.state.pricing_registry
        app.state.pricing_registry = PricingRegistry(records=tuple(row for row in full_registry.records if row.native_model != ALTERNATIVE))
        controlled["price_missing"] = await _invoke(app, ledger, fixtures[0])
        app.state.pricing_registry = full_registry
        controlled["ordinary_sse"] = await _invoke(app, ledger, fixtures[0], streaming=True)
        client.chat.completions.create = _sdk(fixtures, disconnect=True)
        controlled["sse_disconnect"] = await _invoke(app, ledger, fixtures[0], streaming=True, disconnect=True)
        for name, fixture in (
            ("malformed_alternative", replace(fixtures[8], alternative='{\"name\":', expected_alternative=False)),
            ("provider_error", replace(fixtures[0], incident="provider_error", expected_alternative=None)),
        ):
            client.chat.completions.create = _sdk((fixture,))
            controlled[name] = await _invoke(app, ledger, fixture)

    data = [(item.case.id, item.case.request.model_dump(mode="json"), item.original, item.alternative,
             item.expected_original, item.expected_alternative, item.incident) for item in fixtures]
    for same, recovered in zip(by_policy["always-alternative"], by_policy["conditional"], strict=True):
        alternatives = [attempt for attempt in recovered["attempts"] if attempt["purpose"] == "escalation"]
        if alternatives and same["attempts"][0]["settled_total"] != alternatives[0]["settled_total"]:
            raise RuntimeError("The same alternative fixture produced different charges across policies.")
    return {
        "version": "b14-protected-synthetic-recovery-v1", "workload_sha256": sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        "origin": "B12 case inputs and separately authored synthetic original and alternative outputs",
        "configuration": {"concurrency": 1, "timeout_seconds": 5, "strict_migrated_database": "SQLite"},
        "policies": {key: {"foreground": value[0], "config": value[1].model_dump(mode="json"), "fingerprint": value[1].fingerprint}
                     for key, value in policies.items()},
        "verification_policy": {"id": verification.id, "fingerprint": verification.fingerprint},
        "results": {key: {"metrics": _metrics(rows), "cases": rows} for key, rows in by_policy.items()},
        "controls": controlled,
        "conflicting_score_replay": _conflicting_score(_binding(fixtures[2]), by_policy["conditional"][2]),
        "comparisons": {key: _compared(by_policy[key], by_policy["conditional"]) for key in ("original-only", "always-alternative")},
        "worked_arithmetic": worked_cost(),
    }
