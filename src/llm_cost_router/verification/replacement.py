"""Explicit delivery decisions over independently evaluated answers."""

from typing import Literal
from uuid import UUID, uuid4

from llm_cost_router.evaluation.contracts import Frozen, Versioned
from llm_cost_router.evaluation.thresholds import QualityDecision
from llm_cost_router.verification.escalation import AnswerIdentity, DeliveryState
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.verification.selective import VerificationDecision
from llm_cost_router.observability.telemetry import observed


class ReplacementDecision(Frozen):
    id: UUID
    policy: Versioned
    fingerprint: str
    original: AnswerIdentity
    alternative: AnswerIdentity | None = None
    original_quality: QualityDecision
    alternative_quality: QualityDecision | None = None
    original_evaluation: UUID | None = None
    alternative_evaluation: UUID | None = None
    selected: AnswerIdentity | None = None
    delivery: DeliveryState
    compatible: bool | None = None
    disposition: Literal["original_retained", "alternative_selected", "withheld", "already_delivered"]
    reason: str


def compatible_evaluations(original: VerificationDecision, alternative: VerificationDecision) -> bool:
    if not original.quality.fingerprint or original.quality.fingerprint != alternative.quality.fingerprint:
        return False
    if original.local and alternative.local and (
        original.local.dataset != alternative.local.dataset or original.local.case_id != alternative.local.case_id
    ):
        return False
    if original.judge or alternative.judge:
        for judge in (original.judge, alternative.judge):
            if judge and (judge.reference_origin == "provider_generated" or judge.independence == "self_judging"):
                return False
        if original.judge and alternative.judge:
            a, b = original.judge, alternative.judge
            return (a.rubric == b.rubric and a.evaluator == b.evaluator and a.requested_judge == b.requested_judge
                    and (a.observed_judge is None or a.observed_judge == b.observed_judge)
                    and (a.reference_origin, a.reference_identity) == (b.reference_origin, b.reference_identity))
    return True


@observed("quality.select", lambda value: "selected" if value.selected else "withheld")
def select_response(
    policy: RecoveryPolicy, original: AnswerIdentity, quality: QualityDecision, *,
    alternative: AnswerIdentity | None = None, alternative_quality: QualityDecision | None = None,
    original_evaluation: UUID | None = None, alternative_evaluation: UUID | None = None,
    compatible: bool | None = None, delivery: DeliveryState = "undelivered", recovery_reason: str | None = None,
) -> ReplacementDecision:
    selected = original
    state: Literal["original_retained", "alternative_selected", "withheld", "already_delivered"] = "original_retained"
    if delivery != "undelivered":
        state, reason = "already_delivered", "delivery_already_started"
    elif quality.status == "passed":
        reason = "original_quality_passed"
    elif quality.status == "not_applicable" and not policy.required:
        reason = "quality_not_applicable"
    elif (policy.replacement and (quality.status == "failed" or quality.status == "indeterminate" and policy.allow_indeterminate)
          and alternative is not None and alternative.outcome == "completed" and alternative_quality is not None
          and alternative_quality.status == "passed" and compatible is True):
        selected, state, reason = alternative, "alternative_selected", "alternative_satisfies_compatible_requirements"
    else:
        if alternative is None:
            reason = recovery_reason or "recovery_unavailable"
        elif not compatible:
            reason = "alternative_evidence_incompatible"
        elif alternative_quality is None or alternative_quality.status != "passed":
            reason = "alternative_quality_unsatisfied"
        else:
            reason = "replacement_not_authorized"
        if policy.failure == "withhold":
            state = "withheld"
    return ReplacementDecision(
        id=uuid4(), policy=Versioned(id=policy.id, version=policy.version), fingerprint=policy.fingerprint,
        original=original, alternative=alternative, original_quality=quality, alternative_quality=alternative_quality,
        original_evaluation=original_evaluation, alternative_evaluation=alternative_evaluation, compatible=compatible,
        selected=selected if state != "withheld" else None, delivery=delivery if delivery != "undelivered"
        else "selected" if state != "withheld" else "undelivered", disposition=state, reason=reason,
    )
