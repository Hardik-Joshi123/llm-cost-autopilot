"""Select one compatible, explicitly approved quality-recovery deployment."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID, uuid4

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.request_features import RequestFeatures
from llm_cost_router.cost.estimation import CostEstimate, estimate_cost
from llm_cost_router.evaluation.contracts import Frozen, ObservedModel, ResponseOutcome, Versioned
from llm_cost_router.evaluation.judge import JudgeEnvironment, JudgeStop, _check_payload, deployment
from llm_cost_router.evaluation.thresholds import QualityDecision
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.providers.interface import ProviderRequest, ProviderResponse
from llm_cost_router.router.eligibility import evaluate_candidates
from llm_cost_router.router.profiles import adapter_declarations
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.observability.telemetry import observed

DeliveryState = Literal[
    "undelivered", "selected", "json_sent", "sse_started", "sse_partial", "sse_terminal",
    "disconnected", "failed", "unknown",
]


class AnswerIdentity(Frozen):
    attempt_id: UUID
    alias: str
    requested: ObservedModel
    reported: ObservedModel | None = None
    outcome: ResponseOutcome


@dataclass(frozen=True)
class GeneratedAnswer:
    identity: AnswerIdentity
    response: ProviderResponse = field(repr=False)


class ConsideredCandidate(Frozen):
    alias: str
    identity: ObservedModel | None
    reasons: tuple[str, ...]


class EscalationDecision(Frozen):
    id: UUID
    policy: Versioned
    fingerprint: str
    accounting_id: UUID
    routing_decision: UUID | None = None
    request_id: str
    trace_id: str
    original: AnswerIdentity
    quality: QualityDecision
    delivery: DeliveryState
    state: Literal["not_required", "blocked", "planned", "completed", "failed", "cancelled"]
    reason: str
    candidates: tuple[ConsideredCandidate, ...] = ()
    target: ConsideredCandidate | None = None
    generation_estimate_usd: Decimal | None = None
    incremental_estimate_usd: Decimal | None = None
    allowed_operations: int
    planned_operations: int = 0
    attempt_id: UUID | None = None


@dataclass(frozen=True)
class EscalationPlan:
    evidence: EscalationDecision
    model: ModelConfig | None = None
    request: ProviderRequest | None = field(default=None, repr=False)
    estimate: CostEstimate | None = None


@observed("quality.escalate", lambda value: "selected" if value.model else "skipped")
def plan_escalation(
    policy: RecoveryPolicy, env: JudgeEnvironment, body: CompletionRequest, request: ProviderRequest,
    original: AnswerIdentity, quality: QualityDecision, *, accounting_id: UUID, features: RequestFeatures | None,
    delivery: DeliveryState = "undelivered", used_operations: int = 0, explicit_model: str | None = None,
    routing_decision: UUID | None = None, comparable_reference: bool = True,
) -> EscalationPlan:
    considered: list[ConsideredCandidate] = []
    common = dict(
        id=uuid4(), policy=Versioned(id=policy.id, version=policy.version), fingerprint=policy.fingerprint,
        accounting_id=accounting_id, routing_decision=routing_decision, request_id=request.request_id or "",
        trace_id=request.trace_id or "", original=original, quality=quality, delivery=delivery,
        allowed_operations=max(0, policy.max_operations - used_operations),
    )

    def declined(reason: str, *, unnecessary: bool = False) -> EscalationPlan:
        return EscalationPlan(EscalationDecision(
            **common, state="not_required" if unnecessary else "blocked", reason=reason, candidates=tuple(considered),
        ))

    if delivery != "undelivered" or body.stream:
        return declined("original_delivery_started")
    if original.outcome != "completed":
        return declined("original_generation_ineligible")
    if quality.status not in ("failed", "indeterminate"):
        return declined("quality_trigger_absent", unnecessary=True)
    if quality.status == "indeterminate" and not policy.allow_indeterminate:
        return declined("indeterminate_trigger_disabled")
    if not policy.replacement or not policy.candidates:
        return declined("replacement_disabled")
    if explicit_model is not None:
        return declined("explicit_model_cannot_be_substituted")
    if not comparable_reference:
        return declined("generated_reference_comparison_unavailable")
    remaining = 1 if policy.alternative_evaluation == "local_only" else 2
    if used_operations + remaining > policy.max_operations:
        return declined("recovery_operation_limit")
    if features is None:
        return declined("request_features_unavailable")

    try:
        for value in (request.prompt, request.system_instruction, *(message.content for message in request.messages or ()),
                      *(message.name for message in request.messages or ())):
            if value:
                _check_payload(value)
    except JudgeStop:
        return declined("credential_pattern_in_request")

    result = evaluate_candidates(body, features, env.models, adapter_declarations(env.providers), env.credentials)
    eligibility = {alias: row for row in result.candidates for alias in row.aliases}
    for alias in policy.candidates:
        row, model = eligibility.get(alias), env.models.get(alias)
        if model is None or row is None:
            considered.append(ConsideredCandidate(alias=alias, identity=None, reasons=("deployment_unavailable",)))
            continue
        identity = deployment(model)
        reasons = [item.code for item in row.hard_reasons]
        reasons.extend(item.code for item in row.uncertainty if (
            item.code not in ("context_limit_unknown", "context_estimate_missing") or not policy.allow_context_unknown
        ))
        if row.readiness != "unknown":
            reasons.extend(row.readiness_reasons or ("deployment_unavailable",))
        if any(
            original_model is not None and (original_model.provider, original_model.native_model)
            == (identity.provider, identity.native_model) for original_model in (original.requested, original.reported)
        ):
            reasons.append("same_deployment")
        if model.provider != original.requested.provider and not policy.allow_cross_provider:
            reasons.append("cross_provider_disabled")
        if reasons:
            considered.append(ConsideredCandidate(alias=alias, identity=identity, reasons=tuple(reasons)))
            continue
        replacement = request.model_copy(update={
            "model": model.provider_model_name, "max_tokens": body.max_tokens or model.max_output_tokens,
        })
        context = env.pricing.context_for(model.provider, replacement.model)
        estimate = estimate_cost(model, replacement, registry=env.registry, at=datetime.now(UTC),
                                 context=context, revision=model.model_revision)
        incremental = estimate.total if policy.alternative_evaluation == "local_only" else None
        if policy.ceiling_usd is not None and (incremental is None or incremental > policy.ceiling_usd):
            reason = "incremental_estimate_unknown" if incremental is None else "incremental_ceiling_exceeded"
            considered.append(ConsideredCandidate(alias=alias, identity=identity, reasons=(reason,)))
            continue
        if (estimate.total is None or incremental is None) and policy.unknown_cost == "deny":
            considered.append(ConsideredCandidate(alias=alias, identity=identity, reasons=("incremental_estimate_unknown",)))
            continue
        target = ConsideredCandidate(alias=alias, identity=identity, reasons=())
        considered.append(target)
        return EscalationPlan(EscalationDecision(
            **common, state="planned", reason="approved_ordered_candidate", candidates=tuple(considered), target=target,
            generation_estimate_usd=estimate.total, incremental_estimate_usd=incremental, planned_operations=remaining,
        ), model, replacement, estimate)
    return declined("no_eligible_recovery_candidate")
