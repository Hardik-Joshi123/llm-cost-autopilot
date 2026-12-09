"""Small ASGI replay comparison. Every SDK invocation uses a synthetic fixture."""

import asyncio
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from uuid import UUID
from unittest.mock import patch

from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from llm_cost_router.api.idempotency import RequestIdempotency
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.recovery import _binding, _cases, _sdk
from llm_cost_router.benchmarking.reliability import Fault, _provider
from llm_cost_router.benchmarking.runner import _fixtures_for, _scope, isolated_gateway
from llm_cost_router.benchmarking.verification import Fixture, _policies, _sdk_for
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.database.idempotency_models import RequestReplay
from llm_cost_router.database.session import get_db_session
from llm_cost_router.reliability.policy import ReliabilityPolicy, RetryPolicy
from llm_cost_router.reliability.fallback import FallbackPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import VerificationPolicy
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.scheduling import Scheduling

MODEL = "gpt-4o-mini"
MANIFEST = ("baseline-1", "baseline-2", "baseline-3", "original", "sequential-replay", "sequential-replay-2", "concurrent-owner",
            "concurrent-duplicate", "concurrent-replay", "conflict", "other-scope", "retry-owner", "retry-replay",
            "fallback-owner", "fallback-replay", "replacement-owner", "replacement-replay", "pending-owner",
            "pending-replay", "missing-payload", "expired-replay", "stream-key", "lost-send", "lost-send-replay",
            "ambiguous-owner", "ambiguous-duplicate", "claim-store-outage")


async def experiment(root: Path) -> dict:
    rows = []
    body = CompletionRequest(prompt="Provide the fixed offline test reply.", system_instruction="Use text.")
    wire = Case(id="request-idempotency", task="controlled", request=body, answer="A synthetic answer.")
    now = [datetime.now(UTC)]
    async with isolated_gateway(_fixtures_for({MODEL, "gpt-4o"}), 2, root) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
        app.state.offline_openai_client = app.state.providers["openai"]._client
        app.state.candidate_credentials = {"openai": True}
        app.state.request_idempotency = authority = RequestIdempotency(
            ledger, SecretStr(Fernet.generate_key().decode()), "trusted_scope", None, 60, clock=lambda: now[0],
        )
        app.state.reliability = Reliability(ReliabilityPolicy(id="fixture", retry=RetryPolicy(
            max_attempts=2, allow_ambiguous_dispatch=True, base_seconds=.01, jitter="none",
        )), origin="synthetic_fixture")
        _provider(app, Fault("success", ("success",)))

        async def dispatch(name, *, key=None, scope="first", data=body, broken_send=False, source=wire):
            probe = Probe(source)
            mark = perf_counter()
            token = invocation.set(probe)
            status = None
            reply = None
            replay = False
            state = _scope()
            state["llm_trusted_caller"] = scope
            if key is not None:
                state["headers"].append((b"idempotency-key", key.encode()))
            received = False

            async def receive():
                nonlocal received
                if received:
                    await asyncio.Future()
                received = True
                return {"type": "http.request", "body": data.model_dump_json().encode(), "more_body": False}

            async def send(message):
                nonlocal status, reply, replay
                if message["type"] == "http.response.start":
                    status = message["status"]
                    replay = dict(message["headers"]).get(b"idempotency-replayed") == b"true"
                elif message["type"] == "http.response.body":
                    if broken_send:
                        raise OSError("Synthetic disconnect before response body")
                    reply = json.loads(message["body"])

            try:
                async with asyncio.timeout(5):
                    await app(state, receive, send)
            except RuntimeError:
                if not broken_send:
                    raise
            finally:
                invocation.reset(token)
            account = (((reply or {}).get("financial") or {}).get("request_accounting") or {}).get("accounting_id")
            if account is None and key is not None and probe.calls:
                with ledger.sessions() as session:
                    account_id = session.scalar(select(RequestReplay.request_id).where(
                        RequestReplay.key_digest == authority.digest("key", key),
                        RequestReplay.scope_digest == authority.digest("scope", scope),
                    ))
                    account = str(account_id) if account_id is not None else None
            launched = probe.accounting_id or (UUID(account) if account and probe.calls else None)
            billed = aggregate_request(ledger, launched) if launched else None
            if probe.calls and (billed is None or billed.counts is None or billed.counts.potentially_dispatched != probe.calls):
                raise RuntimeError("Observed SDK invocations disagree with committed attempt evidence.")
            row = {"case": name, "http": status, "error": (reply or {}).get("error_code"), "replay": replay,
                   "calls": probe.calls, "logical_request": account or (str(probe.accounting_id) if probe.accounting_id else None),
                   "known_usd": billed.known_subtotal if billed else None, "complete_usd": billed.total if billed else None,
                   "model": (reply or {}).get("model_used"), "delivery_failed": broken_send, "ms": (perf_counter() - mark)*1000}
            rows.append(row)
            return row

        for count in range(3):
            await dispatch(f"baseline-{count+1}")
        first = await dispatch("original", key="seq")
        replay = await dispatch("sequential-replay", key="seq")
        await dispatch("sequential-replay-2", key="seq")
        if first["logical_request"] != replay["logical_request"] or replay["calls"] != 0:
            raise RuntimeError("Equivalent client deliveries lost their original accounting identity.")
        entered, release = asyncio.Event(), asyncio.Event()
        _provider(app, Fault("wait", ("success",)), trial=(entered, release))
        active = asyncio.create_task(dispatch("concurrent-owner", key="duel"))
        await asyncio.wait_for(entered.wait(), 5)
        await dispatch("concurrent-duplicate", key="duel")
        release.set()
        await active
        await dispatch("concurrent-replay", key="duel")

        _provider(app, Fault("success", ("success",)))
        await dispatch("conflict", key="seq", data=body.model_copy(update={"temperature": 0}))
        await dispatch("other-scope", key="seq", scope="second")
        _provider(app, Fault("retry", ("server", "success")))
        await dispatch("retry-owner", key="retry")
        await dispatch("retry-replay", key="retry")
        app.state.fallback_policy = FallbackPolicy(id="b17-fallback", candidates=("gpt-4o",), allowed=("unavailable",),
                                                   allow_ambiguous_dispatch=True, allow_unknown_context=True)
        _provider(app, Fault("fallback", ("server", "server", "success")))
        await dispatch("fallback-owner", key="switch")
        await dispatch("fallback-replay", key="switch")
        app.state.fallback_policy = None
        fixture = _cases(root)[0]
        app.state.verification_mode = "selective"
        app.state.verification_origin = "synthetic_fixture"
        app.state.verification_policy = VerificationPolicy(id="replay-local", population="synthetic",
                                                           default_scope="required", local_cases=(_binding(fixture),))
        app.state.recovery_policy = RecoveryPolicy(id="replay-replace", candidates=("gpt-4o",))
        source = Case(id=fixture.case.id, task=fixture.case.category, request=fixture.case.request, answer=fixture.original)
        app.state.offline_openai_client.chat.completions.create = _sdk((fixture,))
        await dispatch("replacement-owner", key="quality", data=source.request, source=source)
        await dispatch("replacement-replay", key="quality", data=source.request, source=source)

        app.state.recovery_policy = None
        fixture_job = Fixture(wire, None, 4)
        app.state.verification_policy = _policies((fixture_job,))["all-applicable"]
        app.state.offline_openai_client.chat.completions.create = _sdk_for((fixture_job,))
        broker: list[str] = []
        jobs = Jobs(ledger)
        app.state.durable_verification = Scheduling(Publisher(jobs, broker.append),
                                                     PayloadCipher(SecretStr(Fernet.generate_key().decode())), 90, 5)
        await dispatch("pending-owner", key="pending")
        await dispatch("pending-replay", key="pending")
        job = jobs.status(UUID(broker[0])) if len(broker) == 1 else None
        if job is None or job["state"] != "published":
            raise RuntimeError("Durable verification was duplicated or replay lost the pending workflow.")
        app.state.durable_verification = None
        app.state.verification_mode = "off"
        with get_db_session(ledger.sessions) as session:
            row = session.scalar(select(RequestReplay).where(
                RequestReplay.key_digest == authority.digest("key", "pending"),
                RequestReplay.scope_digest == authority.digest("scope", "first"),
            ))
            if row is not None:
                row.ciphertext = None
        await dispatch("missing-payload", key="pending")
        _provider(app, Fault("success", ("success",)))
        await dispatch("stream-key", key="sse", data=body.model_copy(update={"stream": True}))
        await dispatch("lost-send", key="disconnect", broken_send=True)
        await dispatch("lost-send-replay", key="disconnect")
        _provider(app, Fault("ambiguous", ("timeout",)))
        await dispatch("ambiguous-owner", key="ambiguous")
        await dispatch("ambiguous-duplicate", key="ambiguous")
        with patch.object(authority, "claim", side_effect=OperationalError(None, None, RuntimeError("Synthetic storage outage"))):
            await dispatch("claim-store-outage", key="outage")
        now[0] += timedelta(seconds=61)
        await dispatch("expired-replay", key="seq")
        with ledger.sessions() as session:
            identity = session.scalar(select(RequestReplay.id).where(
                RequestReplay.key_digest == authority.digest("key", "seq"),
                RequestReplay.scope_digest == authority.digest("scope", "first"),
            ))
        if not isinstance(identity, UUID):
            raise RuntimeError("No durable replay record.")
        samples = []
        for _ in range(100):
            mark = perf_counter()
            authority.fingerprint(body)
            samples.append((perf_counter()-mark)*1000)
    return {"version": "b17-request-fixtures-v1", "backend": "disposable SQLite and mock SDK", "manifest": MANIFEST,
            "sha256": sha256(json.dumps(MANIFEST).encode()).hexdigest(), "cases": rows,
            "metrics": {"requests": len(rows), "sdk_invocations": sum(r["calls"] for r in rows),
                        "logical_operations": len({r["logical_request"] for r in rows if r["logical_request"]}),
                        "replays": sum(r["replay"] for r in rows), "duplicates_in_progress": sum(r["error"] == "IDEMPOTENCY_IN_PROGRESS" for r in rows),
                        "conflicts": sum(r["error"] == "IDEMPOTENCY_CONFLICT" for r in rows),
                        "replay_unavailable": sum(r["error"] == "IDEMPOTENCY_REPLAY_UNAVAILABLE" for r in rows),
                        "reconciliation_required": sum(r["error"] == "IDEMPOTENCY_RECONCILIATION_REQUIRED" for r in rows),
                        "baseline_known_usd": sum_known_amounts([r["known_usd"] for r in rows if r["case"].startswith("baseline-")]),
                        "one_keyed_group_known_usd": next(r["known_usd"] for r in rows if r["case"] == "original"),
                        "incremental_replay_calls": sum(r["calls"] for r in rows if r["replay"]),
                        "fingerprinting_ms": _latencies(samples),
                        "replay_ms": _latencies([r["ms"] for r in rows if r["replay"]]),
                        "idempotent_original_ms": _latencies([r["ms"] for r in rows if r["case"] in ("original", "concurrent-owner", "other-scope")])}}
