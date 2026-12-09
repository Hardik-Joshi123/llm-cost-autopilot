"""Durable gateway and worker replay with disposable rows and a mocked broker."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from uuid import UUID

from cryptography.fernet import Fernet
from kombu.exceptions import OperationalError
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError

from llm_cost_router import settings
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.metrics import Case
from llm_cost_router.benchmarking.runner import _fixtures_for, isolated_gateway
from llm_cost_router.benchmarking.verification import Fixture, _policies, _sample, _sdk_for
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.database.session import get_db_session
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.reliability.policy import ReliabilityPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling

MODEL = "gpt-4o-mini"
SCENARIOS = ("normal", "publication_gap", "duplicate_delivery", "claim_only", "prepared", "dispatched",
             "settled", "missing_payload", "changed_policy", "expired", "invalid_judge", "unknown_usage")


async def experiment(root: Path, *, guarded: bool = False) -> dict:
    cfg = settings.get_settings().model_copy(update={"background_payload_key": SecretStr(Fernet.generate_key().decode())})
    cipher = PayloadCipher(cfg.background_payload_key)
    limits = ReliabilityPolicy(id="b16-job-experiment", verification_seconds=2)
    rows = []
    async with isolated_gateway(_fixtures_for({MODEL, "gpt-4o"}), .45, root) as (app, ledger):
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), MODEL)))
        app.state.verification_mode = "selective"
        app.state.verification_origin = "synthetic_fixture"
        app.state.candidate_credentials = {"openai": True}
        scenarios = (*SCENARIOS, "fenced_recovery", "checkpoint_repair", "publication_status_lost") if guarded else SCENARIOS
        for name in scenarios:
            base = datetime.now(UTC)
            offset = 0
            publisher_calls: list[str] = []

            def send(value: str) -> None:
                publisher_calls.append(value)
                if name == "publication_gap" and len(publisher_calls) == 1:
                    raise OperationalError("Synthetic broker outage")

            class ControlledJobs(Jobs):
                missed_ack = False

                def published(self, identity):
                    if name == "publication_status_lost" and not self.missed_ack:
                        self.missed_ack = True
                        raise SQLAlchemyError("Synthetic publication-status write fault")
                    super().published(identity)

                def finish(self, job, *, reason, result=None):
                    if name == "checkpoint_repair" and result is not None:
                        self.checkpoint(job, reason, result)
                        return False
                    return super().finish(job, reason=reason, result=result)

            jobs = ControlledJobs(ledger, guarded=guarded, clock=lambda: base + timedelta(seconds=offset))
            publisher = Publisher(jobs, send)
            app.state.durable_verification = Scheduling(publisher, cipher, 90 if guarded else 30, 2)
            runtime = Reliability(limits, origin="synthetic_fixture")
            app.state.reliability = runtime
            fixture = Fixture(Case(
                id=name, task="question_answering", request=CompletionRequest(prompt="Give a short offline description."),
                answer="A fixed synthetic task answer.",
            ), True, "prose" if name == "invalid_judge" else 4, unknown_usage=name == "unknown_usage")
            policy = _policies((fixture,))["all-applicable"]
            app.state.verification_policy = policy
            app.state.providers["openai"]._client.chat.completions.create = _sdk_for((fixture,))
            session = JudgeEnvironment(MODEL_REGISTRY, app.state.providers, app.state.candidate_credentials,
                                       app.state.pricing_config, app.state.pricing_registry)

            @asynccontextmanager
            async def environment(_):
                current = policy.model_copy(update={"version": "retired"}) if name == "changed_policy" else policy
                yield SelectiveVerification("selective", current, session, origin="synthetic_fixture"), runtime

            start = perf_counter()
            request = await _sample(app, ledger, fixture)
            if len(publisher_calls) != 1 or request["calls"] != 1:
                raise RuntimeError("Scheduling dispatched verification or failed to capture a publication attempt.")
            job = UUID(publisher_calls[0])
            initial = jobs.status(job)
            if initial is None:
                raise RuntimeError("The broker saw an uncommitted job.")
            rediscovered = jobs.pending() if name in ("publication_gap", "publication_status_lost") else ()
            if rediscovered:
                if rediscovered != (job,) or not publisher.publish(job):
                    raise RuntimeError("The publication gap did not recover.")
            if name == "missing_payload":
                with get_db_session(ledger.sessions) as db:
                    db.get(BackgroundJob, job).payload = None
            simulated = None
            outcomes = []
            stale_denied = False
            probe = Probe(fixture.wire, calls=1)
            token = invocation.set(probe)
            try:
                if name in ("claim_only", "prepared", "dispatched", "settled"):
                    claim = jobs.claim(job)
                    if claim is None:
                        raise RuntimeError("The simulated worker did not claim its job.")
                    claim_token = active_claim.set(claim.token)
                    try:
                        if name != "claim_only":
                            simulated = ledger.prepare_attempt(
                                claim.request_id, purpose="reference", provider="openai", requested_model="gpt-4o",
                                predecessor=claim.answer_id,
                            )
                            if name in ("dispatched", "settled"):
                                ledger.mark_dispatched(simulated)
                            if name == "settled":
                                ledger.finalize(simulated, AttemptEvidence(status="completed", outcome="completed", received_response=True))
                    finally:
                        active_claim.reset(claim_token)
                    offset = 60
                    jobs.reap()
                    outcomes.append(await execute(job, jobs, cfg, runtime=environment))
                elif name == "expired":
                    offset = 120 if guarded else 60
                    jobs.reap()
                    outcomes.append(await execute(job, jobs, cfg, runtime=environment))
                elif name == "fenced_recovery":
                    owner = jobs.claim(job)
                    offset = 40
                    if owner is None or not jobs.recover_unstarted(job) or not publisher.publish(job):
                        raise RuntimeError("Safe pre-preparation recovery did not requeue.")
                    old = active_claim.set(owner.token)
                    try:
                        ledger.prepare_attempt(owner.request_id, purpose="reference", provider="openai", requested_model="gpt-4o",
                                               predecessor=owner.answer_id)
                    except LedgerConflict:
                        stale_denied = True
                    finally:
                        active_claim.reset(old)
                    outcomes.append(await execute(job, jobs, cfg, runtime=environment))
                    if not stale_denied:
                        raise RuntimeError("Expired owner was allowed to prepare.")
                elif name == "duplicate_delivery":
                    outcomes.extend(await asyncio.gather(execute(job, jobs, cfg, runtime=environment),
                                                         execute(job, jobs, cfg, runtime=environment)))
                    outcomes.append(await execute(job, jobs, cfg, runtime=environment))
                else:
                    outcomes.append(await execute(job, jobs, cfg, runtime=environment))
                    if name == "checkpoint_repair":
                        offset = 40
                        if jobs.reap() != {"completed": 1}:
                            raise RuntimeError("Stored evaluation could not repair finalization.")
            finally:
                invocation.reset(token)
            final = jobs.status(job)
            if final is None:
                raise RuntimeError("Job evidence disappeared.")
            identity = final["request_id"]
            _, attempts = ledger.snapshot(identity)
            charge = aggregate_request(ledger, identity)
            rows.append({
                "case": name, "initial_state": initial["state"], "job": final, "outcomes": outcomes,
                "rediscovered": bool(rediscovered), "mock_broker_messages": publisher_calls, "sdk_calls": probe.calls,
                "worker_sdk_calls": probe.calls - 1, "simulated_crash_attempt_id": simulated,
                "attempts": [{"id": x.id, "status": x.status, "purpose": x.purpose, "previous": x.predecessor_id}
                             for x in attempts],
                "financial": charge.model_dump(mode="json"), "total_ms": (perf_counter() - start) * 1000,
            })
            if guarded:
                rows[-1]["stale_owner_denied"] = stale_denied
    return {
        "version": "b17-guarded-jobs-v1" if guarded else "b16-durable-jobs-v1",
        "mode": "ASGI, SQLite, mocked broker and actual worker service",
        "manifest": scenarios, "sha256": sha256(json.dumps(scenarios).encode()).hexdigest(), "policy_fingerprint": policy.fingerprint,
        "cases": rows, "metrics": {"jobs": len(rows), "states": dict(Counter(r["job"]["state"] for r in rows)),
                                    "sdk_calls": sum(r["sdk_calls"] for r in rows),
                                    "worker_sdk_calls": sum(r["worker_sdk_calls"] for r in rows),
                                    "rediscovered": sum(r["rediscovered"] for r in rows),
                                    "publications_attempted": sum(len(r["mock_broker_messages"]) for r in rows),
                                    "unpriced_attempts": sum(r["financial"]["counts"]["unpriced"] for r in rows)},
    }
