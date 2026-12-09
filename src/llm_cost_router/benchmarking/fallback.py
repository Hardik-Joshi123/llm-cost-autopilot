"""ASGI fallback comparison with real adapter translation and scripted SDK calls."""

from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import anthropic
import httpx
import openai
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from llm_cost_router.benchmarking.fixtures import _anthropic, invocation
from llm_cost_router.benchmarking.reliability import Fault, KEY, MODEL, OffsetClock, _case, _invoke, _metrics, _provider
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.benchmarking.verification import _policies
from llm_cost_router.database.background_models import FallbackRecord
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.policy import CircuitPolicy, ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.recovery_policy import RecoveryPolicy

ALT = "claude-sonnet-5"
MANIFEST: tuple[tuple[str, tuple[str, ...], tuple[str, ...], dict[str, Any]], ...] = (
    ("immediate", ("success",), (), {}),
    ("retry", ("server", "success"), (), {}),
    ("recover", ("server", "server"), (), {}),
    ("alt-timeout", ("server", "server"), ("fail-alt",), {}),
    ("permanent", ("invalid",), (), {}),
    ("circuit-primary", ("success",), ("primary-open",), {}),
    ("circuit-alternative", ("server",), ("alt-open",), {}),
    ("ambiguous-denied", ("connect",), (), {"allow_ambiguous_dispatch": False}),
    ("cross-provider-denied", ("server",), (), {"transitions": ()}),
    ("unsupported-control", ("server",), ("temperature",), {}),
    ("unknown-price", ("server",), ("no-price",), {}),
    ("ceiling", ("server",), (), {"ceiling_usd": Decimal(0)}),
    ("combined-cap", ("server",), (), {"max_attempts": 2}),
    ("stream-partial", ("stream-partial",), ("stream",), {}),
    ("expired-parent", ("server",), ("expiry",), {}),
    ("cancel-backoff", ("server",), ("cancel",), {}),
    ("preparation-failure", ("server",), ("no-intent",), {}),
    ("settlement-failure", ("server",), ("no-settlement",), {}),
    ("b14-scoped", ("server",), ("b14",), {}),
)


async def experiment(root: Path) -> dict:
    retry = RetryPolicy(max_attempts=2, allowed=("unavailable", "connection"), base_seconds=.003,
                        jitter="none", allow_ambiguous_dispatch=True)
    limits = ReliabilityPolicy(id="b16-reliability", retry=retry, stream_idle_seconds=.08,
                               circuit=CircuitPolicy(enabled=True, failure_threshold=3))
    policy = FallbackPolicy(id="b16-offline-fallback", candidates=(ALT,), transitions=(("openai", "anthropic"),),
                            allowed=("unavailable", "connection", "circuit_open"),
                            allow_ambiguous_dispatch=True, allow_unknown_context=True)
    samples = {}
    async with isolated_gateway(_fixtures_for({MODEL, ALT}), .45, root) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
        app.state.offline_openai_client = app.state.providers["openai"]._client
        app.state.candidate_credentials = {"openai": True, "anthropic": True}
        prices = app.state.pricing_registry
        for active in (False, True):
            outcomes = []
            for name, order, flags, modifications in MANIFEST:
                fault = Fault(name, order, "stream" in flags)
                _provider(app, fault)
                clock = OffsetClock()
                resolved_limits = limits if "cancel" not in flags else limits.model_copy(update={
                    "retry": retry.model_copy(update={"base_seconds": .15}),
                })
                runtime = Reliability(resolved_limits, clock=clock, origin="synthetic_fixture")
                app.state.reliability = runtime
                app.state.fallback_policy = policy.model_copy(update=modifications) if active else None
                world = tuple(r for r in prices.records if r.native_model != ALT)
                app.state.pricing_registry = prices.model_copy(update={"records": world}) if "no-price" in flags else prices
                app.state.verification_mode = "selective" if "b14" in flags else "legacy"
                app.state.verification_policy = _policies(())["all-applicable"] if "b14" in flags else None
                app.state.recovery_policy = RecoveryPolicy(id="b16-prior-quality-work", candidates=("gpt-4o",)) if "b14" in flags else None

                async def expired(**_kwargs):
                    invocation.get().calls += 1
                    clock.offset += 100
                    raise openai.APIConnectionError(request=httpx.Request("POST", "https://offline.invalid"))

                if "expiry" in flags:
                    app.state.offline_openai_client.chat.completions.create = expired

                async def alternate(*, model: str, **kwargs):
                    if "fail-alt" in flags:
                        invocation.get().calls += 1
                        raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://offline.invalid"))
                    response = await _anthropic(model=model, **kwargs)
                    first = response.content[0]
                    return response.model_copy(update={
                        "content": [first.model_copy(update={"text": invocation.get().case.answer})],
                        "usage": response.usage.model_copy(update={"input_tokens": 30, "output_tokens": 4}),
                    })

                app.state.providers["anthropic"]._client.messages.create = alternate
                for flag, key in (("primary-open", KEY), ("alt-open", ("anthropic", MODEL_REGISTRY[ALT].provider_model_name))):
                    if flag in flags:
                        for _ in range(limits.circuit.failure_threshold):
                            runtime.circuit.record(runtime.circuit.acquire(key), "failure")
                case = _case(fault)
                if "temperature" in flags:
                    case = case.model_copy(update={"request": case.request.model_copy(update={"temperature": .5})})
                def unavailable(*_args, **_kwargs):
                    raise OperationalError(None, None, RuntimeError("Synthetic accounting failure"))

                prepare, finalize = ledger.prepare_attempt, ledger.finalize
                try:
                    if "no-intent" in flags:
                        ledger.prepare_attempt = unavailable
                    if "no-settlement" in flags:
                        ledger.finalize = unavailable
                    row = await _invoke(app, ledger, case, cancel_backoff="cancel" in flags)
                finally:
                    ledger.prepare_attempt, ledger.finalize = prepare, finalize
                identity = row["financial"]["accounting_id"] if row["financial"] else None
                with ledger.sessions() as session:
                    decision = session.scalar(select(FallbackRecord).where(FallbackRecord.request_id == UUID(identity))) if identity else None
                    row["fallback"] = ({**decision.payload, "attempt_id": decision.attempt_id, "result": decision.result} if decision else None)
                delivered = next((a for a in reversed(row["attempts"]) if a["status"] == "completed"), None) if row["output_observed"] else None
                row["delivered_deployment"] = delivered["model"] if delivered else None
                row["delivered_purpose"] = delivered["purpose"] if delivered else None
                outcomes.append(row)
            metrics = _metrics(outcomes)
            metrics["original_completions"] = sum(r["delivered_purpose"] == "original" for r in outcomes)
            metrics["retry_successes"] = sum(r["delivered_purpose"] == "retry" for r in outcomes)
            metrics["fallback_success"] = sum(r["delivered_purpose"] == "fallback" for r in outcomes)
            metrics["fallback_failed"] = sum(not r["output_observed"] and any(a["purpose"] == "fallback" for a in r["attempts"]) for r in outcomes)
            metrics["fallback_blocked"] = sum(bool(r["fallback"] and not r["fallback"]["selected"]) for r in outcomes)
            samples["enabled" if active else "baseline"] = {"metrics": metrics, "cases": outcomes}
    matched = [(left["financial"]["total"], right["financial"]["total"])
               for left, right in zip(samples["baseline"]["cases"], samples["enabled"]["cases"], strict=True)
               if left["financial"] and right["financial"]
               and left["financial"]["total"] is not None and right["financial"]["total"] is not None]
    return {"version": "b16-fallback-v1", "origin": "synthetic_fixture", "manifest": MANIFEST,
            "sha256": sha256(json.dumps(MANIFEST, default=str, sort_keys=True).encode()).hexdigest(),
            "fallback_fingerprint": policy.fingerprint, "fallback_policy": policy.model_dump(mode="json"),
            "reliability_policy": limits.model_dump(mode="json"), "results": samples,
            "matched_cost": {"cases": len(matched), "baseline_usd": sum((Decimal(left) for left, _ in matched), Decimal(0)) if matched else None,
                             "enabled_usd": sum((Decimal(right) for _, right in matched), Decimal(0)) if matched else None}}
