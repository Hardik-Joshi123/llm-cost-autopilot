"""One pre-delivery quality workflow over the existing accounted generation path."""

import asyncio
from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from anyio import CancelScope
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.analysis import RequestAnalysis
from llm_cost_router.core.exceptions import (
    ApplicationError, CircuitOpenError, ExecutionDeadlineExceeded, ProviderTimeoutError, QualityAuditUnavailable,
    ReliabilityStateUnavailable,
)
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError
from llm_cost_router.cost.execution import AccountedAttempt, SettledAttempt, prepare_accounted_attempt
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger
from llm_cost_router.database.quality_audit import Slot, Snapshot, append_quality
from llm_cost_router.evaluation.contracts import ResponseOutcome
from llm_cost_router.evaluation.judge import JUDGE_METHOD, Candidate, deployment, observed
from llm_cost_router.evaluation.thresholds import decide_quality
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.observability import get_logger
from llm_cost_router.providers.interface import Outcome, ProviderRequest, ProviderResponse
from llm_cost_router.reliability.runtime import active_execution, within_execution
from llm_cost_router.verification.escalation import AnswerIdentity, GeneratedAnswer, plan_escalation
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.verification.replacement import ReplacementDecision, compatible_evaluations, select_response
from llm_cost_router.verification.selective import SelectiveVerification, VerificationDecision

from typing import get_args, cast

logger = get_logger("verification.recovery")
_OUTCOMES = frozenset(get_args(Outcome))


@dataclass(frozen=True)
class RecoveryResult:
    decision: ReplacementDecision
    selected: GeneratedAnswer
    model: ModelConfig
    attempt_settlement: SettledAttempt
    timings_ms: dict[str, float]


def _answer(model: ModelConfig, response: ProviderResponse, attempt_id: UUID) -> GeneratedAnswer:
    value = response.metadata.get("outcome")
    outcome = cast(ResponseOutcome, value) if isinstance(value, str) and value in _OUTCOMES else "unknown"
    return GeneratedAnswer(AnswerIdentity(
        attempt_id=attempt_id, alias=model.id, requested=deployment(model),
        reported=observed(response.provider, response.reported_model), outcome=outcome,
    ), response)


class QualityRecovery:
    def __init__(self, verifier: SelectiveVerification, policy: RecoveryPolicy, ledger: ProviderCallLedger):
        self.verifier, self.policy, self.ledger = verifier, policy, ledger

    async def run(
        self, body: CompletionRequest, request: ProviderRequest, model: ModelConfig, response: ProviderResponse,
        original: AccountedAttempt, settled: SettledAttempt, *, accounting_id: UUID, row_id: int, analysis: RequestAnalysis | None,
        routing_decision: UUID | None,
    ) -> RecoveryResult:
        started = False
        completed = False
        audit_ms = 0.0
        timings: dict[str, float] = {"original_generation": response.latency_ms}
        original_answer = _answer(model, response, original.id)
        category = analysis.task.primary if analysis is not None and not analysis.task.ambiguous else "unknown"

        async def persist(slot: Slot, attempt_id: UUID, payload: Snapshot) -> UUID:
            nonlocal audit_ms
            mark = perf_counter()
            try:
                with CancelScope(shield=True):
                    return await run_in_threadpool(append_quality, self.ledger.sessions, accounting_id, attempt_id, slot, payload)
            finally:
                audit_ms += (perf_counter() - mark) * 1000

        async def evaluate(answer: GeneratedAnswer, *, stage: str, remaining: int) -> tuple[VerificationDecision, int]:
            identity = answer.identity
            subject = Candidate(
                body, answer.response.content if identity.outcome != "blocked" else "", category, identity.outcome,
                identity.requested, identity.reported, request.request_id or "", request.trace_id or "",
            )
            work = await within_execution(lambda: run_in_threadpool(
                self.verifier.plan, subject, complexity=analysis.complexity.level if analysis else "unknown",
                analysis_version=analysis.features.schema_version if analysis else None, accounting_id=accounting_id,
                foreground_attempt=identity.attempt_id, can_account=True,
            ))
            decision = work.decision.model_copy(update={"timing": "pre_delivery_json"})
            if decision.local_ms is not None:
                timings[f"{stage}_local"] = decision.local_ms
            if work.job is None:
                return decision, 0
            if work.threshold is not None and not any(item.method == JUDGE_METHOD for item in work.threshold.requirements):
                return decision.model_copy(update={
                    "status": "unavailable", "reason": "judge_cannot_supply_required_evidence", "planned_operations": 0,
                }), 0
            if decision.planned_operations > remaining or (stage == "alternative" and (
                self.policy.alternative_evaluation == "local_only" or work.job.reference is not None
            )):
                return decision.model_copy(update={
                    "status": "unavailable", "reason": "recovery_evaluation_limit", "planned_operations": 0,
                }), 0
            mark = perf_counter()
            assessment = await self.verifier.assess(work, self.ledger)
            elapsed = (perf_counter() - mark) * 1000
            timings[f"{stage}_judge_workflow"] = elapsed
            return decision.model_copy(update={
                "status": "completed" if assessment.status == "evaluated" else "failed",
                "reason": assessment.reason, "judge": assessment, "workflow_ms": elapsed,
                "quality": decide_quality(work.threshold, local=decision.local, judge=assessment),
            }), decision.planned_operations

        try:
            with CancelScope(shield=True):
                await run_in_threadpool(self.ledger.close_foreground, accounting_id, row_id, expects_verification=settled.persisted)
                if not settled.persisted:
                    raise QualityAuditUnavailable("The original attempt could not be settled.")
                await run_in_threadpool(self.ledger.transition_verification, accounting_id, "running")
                started = True
            original_eval, used = await evaluate(original_answer, stage="original", remaining=self.policy.max_operations)
            original_id = await persist("original_evaluation", original.id, original_eval)
            mark = perf_counter()
            comparable = original_eval.strategy != "reference_judge" and (
                self.policy.alternative_evaluation != "local_only" or original_eval.local is not None
            )
            planned = await within_execution(lambda: run_in_threadpool(
                plan_escalation, self.policy, self.verifier.env, body, request, original_answer.identity, original_eval.quality,
                accounting_id=accounting_id, features=analysis.features if analysis else None, used_operations=used,
                routing_decision=routing_decision, comparable_reference=comparable,
            ))
            timings["planning"] = (perf_counter() - mark) * 1000
            alternative = None
            alternative_eval = None
            alternative_id = None
            alternative_settled = None
            escalation = planned.evidence
            if planned.model and planned.request and planned.estimate:
                await persist("authorization", original.id, escalation)
                selected_model = planned.model
                provider = self.verifier.env.providers[selected_model.provider]
                operation = planned.request
                context = self.verifier.env.pricing.context_for(selected_model.provider, operation.model)
                try:
                    attempt = await prepare_accounted_attempt(
                        self.ledger, accounting_id, purpose="escalation", provider=selected_model.provider,
                        requested_model=operation.model, registry=self.verifier.env.registry, context=context,
                        estimate=planned.estimate, predecessor=original.id, started_at=planned.estimate.at,
                        provider_request=operation,
                    )
                except (BudgetAdmissionError, CircuitOpenError, ReliabilityStateUnavailable, ExecutionDeadlineExceeded) as exc:
                    escalation = escalation.model_copy(update={
                        "state": "blocked",
                        "reason": "escalation_deadline_expired" if isinstance(exc, ExecutionDeadlineExceeded)
                        else "escalation_budget_denied" if isinstance(exc, BudgetAdmissionError)
                        and self.ledger.budgets and self.ledger.budgets.policy else "escalation_admission_denied",
                    })
                    await persist("escalation", original.id, escalation)
                    if isinstance(exc, ExecutionDeadlineExceeded):
                        raise
                else:
                    escalation = escalation.model_copy(update={"attempt_id": attempt.id})
                    mark = perf_counter()
                    try:
                        result, alternative_settled = await attempt.generate(provider, operation)
                        if not alternative_settled.persisted:
                            raise QualityAuditUnavailable("The alternative attempt could not be settled.")
                    except asyncio.CancelledError as exc:
                        with CancelScope(shield=True):
                            if not attempt.dispatched:
                                await attempt.failure(exc)
                            await persist("escalation", original.id, escalation.model_copy(update={
                                "state": "cancelled", "reason": "escalation_cancelled",
                            }))
                        raise
                    except QualityAuditUnavailable:
                        raise
                    except ApplicationError as exc:
                        escalation = escalation.model_copy(update={
                            "state": "failed", "reason": "escalation_timeout" if isinstance(exc, ProviderTimeoutError)
                            else "escalation_provider_failed",
                        })
                    else:
                        alternative = _answer(selected_model, result, attempt.id)
                        success = alternative.identity.outcome == "completed"
                        escalation = escalation.model_copy(update={
                            "state": "completed" if success else "failed",
                            "reason": "alternative_generated" if success else "alternative_response_ineligible",
                        })
                    timings["escalation_generation"] = (perf_counter() - mark) * 1000
                    await persist("escalation", original.id, escalation)
                    if alternative:
                        alternative_eval, _ = await evaluate(alternative, stage="alternative", remaining=self.policy.max_operations - used - 1)
                        alternative_id = await persist("alternative_evaluation", alternative.identity.attempt_id, alternative_eval)
            else:
                await persist("escalation", original.id, escalation)
            comparable_result = compatible_evaluations(original_eval, alternative_eval) if alternative_eval else None
            choice = select_response(
                self.policy, original_answer.identity, original_eval.quality,
                alternative=alternative.identity if alternative else None, alternative_quality=alternative_eval.quality if alternative_eval else None,
                original_evaluation=original_id, alternative_evaluation=alternative_id,
                compatible=comparable_result, recovery_reason=escalation.reason,
            )
            await persist("selection", original.id, choice)
            if execution := active_execution.get():
                execution.deadline.require()
            completed = True
            timings["audit"] = audit_ms
            if choice.disposition == "alternative_selected":
                assert alternative is not None and alternative_settled is not None and planned.model is not None
                return RecoveryResult(choice, alternative, planned.model, alternative_settled, timings)
            return RecoveryResult(choice, original_answer, model, settled, timings)
        except (LedgerConflict, SQLAlchemyError):
            raise QualityAuditUnavailable("Required quality audit persistence failed.") from None
        finally:
            if started:
                with CancelScope(shield=True):
                    try:
                        await run_in_threadpool(self.ledger.transition_verification, accounting_id, "completed" if completed else "failed")
                    except (LedgerConflict, SQLAlchemyError):
                        logger.error("Quality recovery accounting remains unresolved")
                        if completed:
                            raise QualityAuditUnavailable("Quality recovery completion could not be committed.") from None
