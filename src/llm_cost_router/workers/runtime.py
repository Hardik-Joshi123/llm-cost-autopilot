"""Fresh asynchronous provider lifecycle per Celery task."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from functools import lru_cache
from uuid import UUID

from anyio import CancelScope
from starlette.concurrency import run_in_threadpool

from llm_cost_router import settings
from llm_cost_router.auth.permissions import AccessDenied, AuthenticationRequired
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.auth.audit import Event, SecurityAudit
from llm_cost_router.auth.secrets import EncryptionSettings, KeyVersionUnavailable
from llm_cost_router.cost.activation import load_pricing
from llm_cost_router.cost.budget import configured_budgets
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.database.session import get_db_session, get_session_factory
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.observability.telemetry import correlate, observe
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter
from llm_cost_router.reliability.deadline import Deadline
from llm_cost_router.reliability.policy import ReliabilityPolicy, load_policy
from llm_cost_router.reliability.runtime import Execution, Reliability, within_execution
from llm_cost_router.router.policy_config import load_operator_policy
from llm_cost_router.verification.policy import load_policy as load_verification_policy
from llm_cost_router.verification.selective import SelectiveVerification, VerificationDecision
from llm_cost_router.workers.payload import PayloadCipher, PayloadUnavailable, authorized_targets
from llm_cost_router.workers.repository import Jobs
from sqlalchemy.exc import SQLAlchemyError


@lru_cache(maxsize=4)
def process_reliability(policy: ReliabilityPolicy) -> Reliability:
    return Reliability(policy)


@asynccontextmanager
async def worker_runtime(cfg: settings.Settings):
    policy = await run_in_threadpool(load_verification_policy, cfg.verification_policy_file, MODEL_REGISTRY)
    reliability = process_reliability(await run_in_threadpool(load_policy, cfg.reliability_policy_file))
    pricing, registry = await run_in_threadpool(load_pricing, settings.PRICING_CONFIG_PATH)
    async with AsyncExitStack() as stack:
        providers = {}
        for cls in (OpenAIAdapter, AnthropicAdapter, GeminiAdapter, OllamaAdapter):
            provider = cls(default_timeout=cfg.provider_timeout_seconds, **(
                {"base_url": cfg.ollama_base_url} if cls is OllamaAdapter else {}
            ))
            providers[provider.provider_name] = await stack.enter_async_context(provider)
        ready = {name: bool(cfg.get_secret_value(name + "_api_key")) for name in ("openai", "anthropic", "gemini")}
        yield SelectiveVerification("selective", policy, JudgeEnvironment(MODEL_REGISTRY, providers, ready, pricing, registry)), reliability


async def execute(identity: UUID, jobs: Jobs, cfg: settings.Settings, *, runtime=worker_runtime) -> str:
    try:
        cipher = PayloadCipher(cfg.background_payload_key, encryption=EncryptionSettings.load(cfg).worker)
    except ValueError:
        return "worker_key_configuration_unavailable"
    job = await run_in_threadpool(jobs.claim, identity)
    if job is None:
        return "not_claimed"
    with observe("worker.execute") as observed:
        correlate(job=identity, accounting=job.request_id)
        result, status = await _execute_claimed(identity, jobs, cfg, runtime, cipher, job)
        observed.result = status
        return result


async def _execute_claimed(identity, jobs, cfg, runtime, cipher, job) -> tuple[str, str]:
    allowance = Deadline.after(job.execution_seconds, boundary="verification")
    outcome = "worker_interrupted"
    status = "failed"
    final: VerificationDecision | None = None

    def observe(result: VerificationDecision) -> None:
        nonlocal final
        if result.status != "running":
            final = result

    try:
        data = cipher.open(job.payload)
        tenant = jobs.ledger.tenant
        if data.tenant_scope != (tenant.scope if tenant is not None else None):
            raise PayloadUnavailable("Verification payload has a different tenant authority.")
        if tenant is not None:
            if tenant.actor is not None:
                raise PayloadUnavailable("User authority cannot execute durable verification jobs.")
            def verify_tenant() -> None:
                with get_db_session(jobs.ledger.sessions) as session:
                    jobs.ledger.require_owner(session, job.request_id, execution=True)
            await run_in_threadpool(verify_tenant)
        if (data.job_id, data.request_id, data.answer_id, data.policy_fingerprint) != (
            identity, job.request_id, job.answer_id, job.fingerprint,
        ):
            raise PayloadUnavailable("Verification payload is bound to a different job.")
        budgets = jobs.ledger.budgets
        if (data.budget_scope, data.budget_hard_fingerprint) != (
            budgets.scope if budgets is not None else None, budgets.hard_fingerprint if budgets is not None else None,
        ):
            raise PayloadUnavailable("Verification payload has a different financial authority.")
        async with runtime(cfg) as (service, reliability):
            if service.policy is None or (service.policy.id, service.policy.fingerprint) != (job.policy_id, job.fingerprint):
                outcome = "policy_changed"
            else:
                # One lease owner, one verification allowance. No retry of
                # possibly billable provider steps on task failure or eviction.
                execution = Execution(reliability, allowance.child(reliability.policy.verification_seconds, "verification"))
                token = active_claim.set(job.token)
                try:
                    with execution.bind():
                        work = await within_execution(lambda: run_in_threadpool(
                            service.plan, data.candidate(), complexity=data.complexity, analysis_version=data.analysis_version,
                            accounting_id=job.request_id, foreground_attempt=job.answer_id, can_account=True,
                        ))
                        if (work.job is None or work.decision.strategy != data.strategy
                                or authorized_targets(work) != data.targets):
                            outcome = "authorization_changed"
                        else:
                            await service.run(work, jobs.ledger, observe, durable_claim=True)
                            outcome = final.reason if final is not None else "verification_unresolved"
                finally:
                    active_claim.reset(token)
    except KeyVersionUnavailable:
        outcome = "key_version_unavailable"
    except PayloadUnavailable:
        outcome = "payload_unavailable"
    except (AccessDenied, AuthenticationRequired):
        outcome = "tenant_inactive"
    except asyncio.CancelledError:
        raise
    except Exception:
        outcome = "worker_configuration_or_execution_unavailable"
    finally:
        with CancelScope(shield=True):
            if not await run_in_threadpool(jobs.finish, job, reason=outcome, result=final):
                outcome = "ownership_expired"
                status = "stale"
            else:
                status = "completed" if final is not None and final.status == "completed" else "failed"
            if status != "stale" and (cfg.security_audit_enabled or cfg.is_production):
                authority = jobs.ledger.tenant
                audit = SecurityAudit(jobs.ledger.sessions)
                event = Event.WORKER_FINISHED
                if outcome in ("payload_unavailable", "key_version_unavailable"):
                    event = Event.WORKER_PAYLOAD_DENIED
                elif outcome == "tenant_inactive":
                    event = Event.WORKER_TENANT_DENIED
                await run_in_threadpool(
                    audit.observe, event, "completed" if event is Event.WORKER_FINISHED else "denied",
                    kind="worker", organization=authority.worker_org if authority else None,
                    project=authority.worker_project if authority else None, request=job.request_id, job=identity,
                )
    return outcome, status


def run_job(identity: UUID, cfg: settings.Settings) -> str:
    if (cfg.background_job_mode != "durable" or cfg.verification_mode != "selective"
            or cfg.reliability_mode != "enforce" or not cfg.provider_ledger_enabled):
        return "worker_not_authorized"
    if cfg.is_production and (cfg.tenant_mode != "authenticated" or not cfg.security_audit_enabled):
        return "worker_not_authorized"
    sessions = get_session_factory()
    try:
        if cfg.tenant_mode == "authenticated":
            baseline = load_operator_policy(cfg.routing_policy_file, MODEL_REGISTRY) if cfg.routing_mode != "legacy" else None
            ledger = TenantRuntime(sessions, cfg, baseline).worker_ledger(identity)
            if ledger is None:
                if cfg.security_audit_enabled:
                    SecurityAudit(sessions).observe(Event.WORKER_OWNERSHIP_DENIED, "denied", kind="worker", job=identity)
                return "worker_tenant_authority_unavailable"
        else:
            ledger = ProviderCallLedger(sessions, budgets=configured_budgets(sessions, cfg))
    except (SQLAlchemyError, ValueError, OSError):
        return "worker_financial_authority_unavailable"
    jobs = Jobs(ledger, guarded=cfg.job_idempotency_mode == "guarded")
    return asyncio.run(execute(identity, jobs, cfg))
