"""One operator-authorized alternative generation after an operational failure."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from anyio import CancelScope
from pydantic import Field, StrictBool, model_validator
from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.request_features import RequestFeatures
from llm_cost_router.core.exceptions import CircuitOpenError, LedgerUnavailableError, ProviderError, ProviderExecutionError
from llm_cost_router.cost.estimation import CostEstimate, estimate_cost
from llm_cost_router.cost.execution import AccountedAttempt, SettledAttempt, prepare_accounted_attempt
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger, lock_request
from llm_cost_router.database.background_models import FallbackRecord
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.session import get_db_session
from llm_cost_router.evaluation.contracts import Frozen, Identifier, Versioned
from llm_cost_router.evaluation.judge import JudgeEnvironment, JudgeStop, _check_payload
from llm_cost_router.evaluation.parsing import MAX_JSON_CHARS, structured
from llm_cost_router.evaluation.thresholds import Exact, fingerprint
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.providers.interface import ProviderRequest, ProviderResponse
from llm_cost_router.reliability.retry import classify
from llm_cost_router.reliability.runtime import Execution, within_execution
from llm_cost_router.router.eligibility import ModelIdentity, evaluate_candidates
from llm_cost_router.router.profiles import adapter_declarations
from llm_cost_router.router.decision import RoutingDecision
from llm_cost_router.observability.telemetry import observed

Trigger = Literal["connection", "rate_limited", "unavailable", "server_error", "timeout", "circuit_open"]


class FallbackPolicy(Versioned):
    schema_version: Literal["provider-fallback-v1"] = "provider-fallback-v1"
    candidates: Annotated[tuple[Identifier, ...], Field(min_length=1, max_length=8)]
    allowed: tuple[Trigger, ...] = ("circuit_open", "rate_limited")
    transitions: Annotated[tuple[tuple[Literal["openai", "anthropic", "gemini", "ollama"],
                                           Literal["openai", "anthropic", "gemini", "ollama"]], ...], Field(max_length=12)] = ()
    max_attempts: Annotated[int, Field(strict=True, ge=1, le=4)] = 3
    allow_ambiguous_dispatch: StrictBool = False
    allow_unknown_context: StrictBool = False
    unknown_cost: Literal["allow", "deny"] = "deny"
    ceiling_usd: Annotated[Exact, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def unique(self):
        if any(len(set(values)) != len(values) for values in (self.allowed, self.candidates, self.transitions)):
            raise ValueError("Fallback policy lists must be unique.")
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)


def load_policy(path: Path | None, models: Mapping[str, ModelConfig]) -> FallbackPolicy:
    if path is None:
        raise ValueError("A fallback policy file is required.")
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_CHARS + 1)
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError("Fallback policy exceeds its file limit.")
    structured(raw.decode("utf-8"))
    policy = FallbackPolicy.model_validate_json(raw)
    if set(policy.candidates).difference(models):
        raise ValueError("Fallback policy references an unknown deployment.")
    return policy


class Considered(Frozen):
    alias: Identifier
    reason: str


class Decision(Frozen):
    id: UUID
    request_id: UUID
    policy: Versioned
    fingerprint: str
    routing_id: UUID | None
    routing_snapshot: dict[str, object] | None
    primary: ModelIdentity
    previous: tuple[UUID, ...]
    trigger: Trigger
    certainty: Literal["possible_dispatch", "upstream_rejected", "not_dispatched"]
    remaining_seconds: float
    max_attempts: int
    considered: tuple[Considered, ...]
    selected: ModelIdentity | None = None
    estimate_usd: Exact | None = None
    reason: str


@dataclass(frozen=True)
class Plan:
    decision: Decision
    model: ModelConfig | None = None
    estimate: CostEstimate | None = None
    request: ProviderRequest | None = None


def _trigger(error: ProviderError) -> Trigger | None:
    if isinstance(error, CircuitOpenError):
        return "circuit_open"
    kind = classify(error).kind
    return kind if kind in ("connection", "rate_limited", "unavailable", "server_error", "timeout") else None


def plan_fallback(
    policy: FallbackPolicy, env: JudgeEnvironment, execution: Execution, error: ProviderError, *,
    accounting_id: UUID, previous: Sequence[ProviderCall], original: ModelConfig, body: CompletionRequest,
    request: ProviderRequest, features: RequestFeatures | None, routing: RoutingDecision | None,
) -> Plan | None:
    trigger = _trigger(error)
    if trigger is None:
        return None
    last = previous[-1] if previous else None
    failure = classify(error)
    exposure = any(row.status not in ("not_dispatched", "prepared") for row in previous)
    certainty = ("possible_dispatch" if exposure and (len(previous) > 1 or failure.dispatch != "upstream_rejected")
                 else "upstream_rejected" if exposure else "not_dispatched")
    considered: list[Considered] = []

    def decision(reason, selected=None, estimate=None):
        return Decision(id=uuid4(), request_id=accounting_id, policy=Versioned(id=policy.id, version=policy.version),
                        fingerprint=policy.fingerprint, routing_id=routing.id if routing else None,
                        routing_snapshot=routing.diagnostics() if routing else None, primary=ModelIdentity.from_model(original),
                        previous=tuple(row.id for row in previous), trigger=trigger, certainty=certainty,
                        remaining_seconds=execution.deadline.remaining(), max_attempts=policy.max_attempts,
                        considered=tuple(considered), selected=selected, estimate_usd=estimate, reason=reason)

    if last is not None and (last.status in ("prepared", "dispatched") or last.purpose not in ("original", "retry")):
        return Plan(decision("accounting_unresolved"))
    if trigger not in policy.allowed:
        return Plan(decision("failure_excluded"))
    if certainty == "possible_dispatch" and not policy.allow_ambiguous_dispatch:
        return Plan(decision("ambiguous_dispatch_denied"))
    if len(previous) >= policy.max_attempts:
        return Plan(decision("combined_limit"))
    if body.stream:
        return Plan(decision("stream_unsupported"))
    if features is None:
        return Plan(decision("request_features_unavailable"))
    try:
        _check_payload(body.model_dump_json())
    except JudgeStop:
        return Plan(decision("unsafe_payload"))
    attempted = {(row.provider, row.requested_model) for row in previous}
    attempted.add((original.provider, original.provider_model_name))
    eligible = evaluate_candidates(body, features, env.models, adapter_declarations(env.providers), env.credentials)
    by_alias = {alias: row for row in eligible.candidates for alias in row.aliases}
    seen = set()
    for alias in policy.candidates:
        row, model = by_alias.get(alias), env.models.get(alias)
        reason = None
        if row is None or model is None:
            considered.append(Considered(alias=alias, reason="unavailable"))
            continue
        key = (model.provider, model.provider_model_name)
        if key in attempted or key in seen:
            reason = "same_deployment"
        elif model.provider != original.provider and (original.provider, model.provider) not in policy.transitions:
            reason = "transition_denied"
        elif row.hard_reasons or any(item.code not in ("context_limit_unknown", "context_estimate_missing")
                                     or not policy.allow_unknown_context for item in row.uncertainty):
            reason = "capability_or_context"
        elif row.readiness != "unknown":
            reason = "deployment_unavailable"
        elif execution.runtime.circuit.state(key) == "open":
            reason = "circuit_open"
        seen.add(key)
        if reason is not None:
            considered.append(Considered(alias=alias, reason=reason))
            continue
        replacement = request.model_copy(update={"model": model.provider_model_name,
                                                  "max_tokens": body.max_tokens or model.max_output_tokens})
        pricing = env.pricing.context_for(model.provider, replacement.model)
        estimate = estimate_cost(model, replacement, registry=env.registry, at=datetime.now(UTC),
                                 context=pricing, revision=model.model_revision)
        if estimate.total is None and (policy.unknown_cost == "deny" or policy.ceiling_usd is not None):
            considered.append(Considered(alias=alias, reason="incremental_price_unknown"))
            continue
        if policy.ceiling_usd is not None and estimate.total is not None and estimate.total > policy.ceiling_usd:
            considered.append(Considered(alias=alias, reason="incremental_ceiling_exceeded"))
            continue
        considered.append(Considered(alias=alias, reason="authorized"))
        return Plan(decision("authorized", ModelIdentity.from_model(model), estimate.total), model, estimate, replacement)
    return Plan(decision("no_eligible_candidate"))


def persist(ledger: ProviderCallLedger, plan: Plan) -> None:
    record = plan.decision
    with get_db_session(ledger.sessions) as session:
        lock_request(session, record.request_id)
        session.add(FallbackRecord(
            id=record.id, request_id=record.request_id, predecessor_id=record.previous[-1] if record.previous else None,
            selected_provider=plan.model.provider if plan.model else None,
            selected_model=plan.request.model if plan.request else None,
            created_at=datetime.now(UTC), payload=record.model_dump(mode="json"),
        ))


def finish(ledger: ProviderCallLedger, decision: UUID, result: str) -> None:
    with get_db_session(ledger.sessions) as session:
        session.execute(update(FallbackRecord).where(FallbackRecord.id == decision, FallbackRecord.result.is_(None)).values(result=result))


@observed("reliability.fallback", lambda value: "completed" if value else "rejected")
async def fallback(
    policy: FallbackPolicy, env: JudgeEnvironment, execution: Execution, error: ProviderError, ledger: ProviderCallLedger,
    accounting_id: UUID, *, original: ModelConfig, body: CompletionRequest, request: ProviderRequest,
    features: RequestFeatures | None, routing: RoutingDecision | None,
) -> tuple[ProviderResponse, SettledAttempt, AccountedAttempt, Plan] | None:
    try:
        snapshot = await run_in_threadpool(ledger.snapshot, accounting_id)
        if snapshot is None:
            raise LedgerConflict("Missing foreground request.")
        plan = await within_execution(lambda: run_in_threadpool(
            plan_fallback, policy, env, execution, error, accounting_id=accounting_id, previous=snapshot[1],
            original=original, body=body, request=request, features=features, routing=routing,
        ))
        if plan is None:
            return None
        await run_in_threadpool(persist, ledger, plan)
        if plan.model is None or plan.request is None or plan.estimate is None:
            return None
        result = "interrupted"
        try:
            attempt = await prepare_accounted_attempt(
                ledger, accounting_id, provider=plan.model.provider, requested_model=plan.request.model, purpose="fallback",
                registry=env.registry, context=env.pricing.context_for(plan.model.provider, plan.request.model),
                predecessor=plan.decision.previous[-1] if plan.decision.previous else None, estimate=plan.estimate,
                started_at=plan.estimate.at, fallback_id=plan.decision.id,
                provider_request=plan.request,
            )
            response, settlement = await attempt.generate(env.providers[plan.model.provider], plan.request)
            if not settlement.persisted:
                raise LedgerUnavailableError("Fallback settlement is unavailable.")
            result = settlement.evidence.outcome or settlement.evidence.status
            if result not in ("completed", "truncated"):
                raise ProviderExecutionError("The fallback deployment did not supply a usable answer.")
            return response, settlement, attempt, plan
        except (ProviderError, BudgetAdmissionError) as exc:
            if result == "interrupted":
                result = exc.error_code
            raise
        finally:
            with CancelScope(shield=True):
                await run_in_threadpool(finish, ledger, plan.decision.id, result)
    except (SQLAlchemyError, LedgerConflict):
        raise LedgerUnavailableError("Fallback accounting is unavailable.") from None
