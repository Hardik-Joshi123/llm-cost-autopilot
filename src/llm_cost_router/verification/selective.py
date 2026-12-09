"""One request-local verification decision and its bounded background execution."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
import json
from time import perf_counter
from types import MappingProxyType
from typing import Literal
from uuid import UUID, uuid4

from anyio import CancelScope
from pydantic import AwareDatetime
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.classifier.complexity import Level
from llm_cost_router.cost.estimation import CostEstimate
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.evaluation.contracts import EvaluationInput, EvaluationSummary, Frozen, ObservedModel, TextReference, Versioned
from llm_cost_router.evaluation.judge import (
    AccountedJudge, Candidate, JudgeAssessment, JudgeEnvironment, JudgeJob, JudgeProvenance, JudgeStop, ReferenceEvidence,
    plan_judge,
)
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR
from llm_cost_router.evaluation.thresholds import QualityDecision, ThresholdPolicy, decide_quality
from llm_cost_router.verification.policy import VerificationMode, VerificationPolicy, request_digest
from llm_cost_router.observability.telemetry import observed

Workflow = Literal["disabled", "shadow", "skipped", "local", "unavailable", "scheduled", "running", "completed", "failed", "cancelled"]
Strategy = Literal["none", "local", "direct", "reference_judge"]
Origin = Literal["synthetic_fixture", "authorized_observation"]


class VerificationDecision(Frozen):
    id: UUID
    mode: VerificationMode
    at: AwareDatetime
    policy: Versioned | None
    fingerprint: str | None
    population: str | None
    request_id: str
    trace_id: str
    accounting_id: UUID | None
    foreground_attempt: UUID | None
    evaluated_model: ObservedModel | None
    analysis_version: str | None
    task: str
    complexity: Level
    outcome: str
    required: bool
    strategy: Strategy
    hypothetical_strategy: Strategy | None = None
    status: Workflow
    reason: str
    planned_operations: int = 0
    considered_operations: int = 0
    estimate_usd: Decimal | None = None
    reference_estimate_usd: Decimal | None = None
    judge_estimate_usd: Decimal | None = None
    quality: QualityDecision
    local: EvaluationSummary | None = None
    judge: JudgeAssessment | None = None
    planning_ms: float = 0
    local_ms: float | None = None
    workflow_ms: float | None = None
    timing: Literal["post_delivery", "pre_delivery_json"] = "post_delivery"
    origin: Origin

    def diagnostics(self) -> dict[str, object]:
        return {
            "verification_decision_id": str(self.id), "verification_mode": self.mode,
            "verification_policy": self.policy.id if self.policy else None, "policy_fingerprint": self.fingerprint,
            "population": self.population, "strategy": self.strategy, "hypothetical_strategy": self.hypothetical_strategy,
            "workflow": self.status, "quality": self.quality.status, "reason": self.reason,
            "required": self.required, "planned_calls": self.planned_operations,
            "recorded_reference_intent": bool(self.judge and self.judge.reference_attempt),
            "recorded_judge_intent": bool(self.judge and self.judge.judge_attempt),
        }


@dataclass(frozen=True)
class Work:
    decision: VerificationDecision
    threshold: ThresholdPolicy | None = field(default=None, repr=False)
    job: JudgeJob | None = field(default=None, repr=False)


def _total(*estimates: CostEstimate) -> Decimal | None:
    if all(item.total is not None for item in estimates):
        return sum_known_amounts(item.total for item in estimates)
    return None


class SelectiveVerification:
    """The gateway owns foreground closure; this service owns one optional claim."""

    def __init__(self, mode: VerificationMode, policy: VerificationPolicy | None, env: JudgeEnvironment, *,
                 origin: Origin = "authorized_observation"):
        self.mode, self.policy, self.env, self.origin = mode, policy, env, origin
        self._bindings = MappingProxyType({
            request_digest(row.case.request): row for row in policy.local_cases
        } if policy else {})
        self._fingerprint = policy.fingerprint if policy else None

    def _cost_allowed(self, required: bool, *estimates: CostEstimate) -> bool:
        policy = self.policy
        assert policy is not None
        cost = _total(*estimates)
        if policy.estimated_ceiling_usd is not None:
            return cost is not None and cost <= policy.estimated_ceiling_usd
        if cost is not None:
            return True
        return policy.unknown_cost == "allow" or policy.unknown_cost == "required_only" and required

    @observed("quality.plan", lambda value: value.decision.status)
    def plan(
        self, candidate: Candidate, *, complexity: Level, analysis_version: str | None, accounting_id: UUID | None,
        foreground_attempt: UUID | None, can_account: bool,
    ) -> Work:
        start = perf_counter()
        policy = self.policy
        binding = self._bindings.get(request_digest(candidate.body)) if self._bindings else None
        category = binding.case.category if binding is not None else candidate.category
        scope = policy.default_scope if policy else "skip"
        if policy and category in policy.required_categories:
            scope = "required"
        elif policy and category in policy.optional_categories:
            scope = "optional"
        threshold = binding.threshold if binding else policy.threshold if policy else None
        local = None
        local_ms = None
        required = scope == "required"

        def work(status: Workflow, reason: str, strategy: Strategy = "none", job: JudgeJob | None = None) -> Work:
            chosen = job is not None and status == "scheduled"
            quality = decide_quality(
                threshold, local=local, requested=local is not None or status not in ("skipped", "disabled"),
                applicable=scope != "skip",
            )
            if self.mode == "shadow":
                if status not in ("skipped", "disabled"):
                    hypothetical: Strategy | None = strategy
                else:
                    hypothetical = None
                status, strategy, chosen = "shadow", "none", False
                quality = decide_quality(threshold, requested=False, applicable=scope != "skip")
            else:
                hypothetical = None
            reference_estimate = job.reference.estimate if job and job.reference else None
            judge_estimate = job.judge.estimate if job else None
            estimates = tuple(item for item in (reference_estimate, judge_estimate) if item)
            decision = VerificationDecision(
                id=uuid4(), mode=self.mode, at=datetime.now(UTC), policy=Versioned(id=policy.id, version=policy.version)
                if policy else None, fingerprint=self._fingerprint, population=policy.population if policy else None,
                request_id=candidate.request_id, trace_id=candidate.trace_id, accounting_id=accounting_id,
                foreground_attempt=foreground_attempt, evaluated_model=candidate.observed, analysis_version=analysis_version,
                task=category, complexity=complexity, outcome=candidate.outcome, required=required, strategy=strategy,
                hypothetical_strategy=hypothetical, status=status, reason=reason, considered_operations=len(estimates),
                planned_operations=len(estimates) if chosen else 0,
                estimate_usd=_total(*estimates) if estimates else None,
                reference_estimate_usd=reference_estimate.total if reference_estimate else None,
                judge_estimate_usd=judge_estimate.total if judge_estimate else None, quality=quality,
                local=local if self.mode != "shadow" else None,
                planning_ms=(perf_counter() - start) * 1000, local_ms=local_ms, origin=self.origin,
            )
            return Work(decision, threshold, job if chosen else None)

        if self.mode == "off":
            return work("disabled", "verification_disabled")
        if policy is None:
            return work("unavailable", "operator_policy_unavailable")
        if scope == "skip":
            return work("skipped", "task_outside_policy")
        if candidate.body.stream and not policy.allow_stream:
            return work("unavailable" if required else "skipped", "stream_policy_disabled")
        if candidate.outcome != "completed" or not candidate.answer.strip():
            return work("unavailable" if required else "skipped", "foreground_evidence_incomplete")

        if binding:
            entered = EvaluationInput(
                id=uuid4().hex, case=binding.case, answer=candidate.answer, outcome=candidate.outcome, provenance=self.origin,
                population="selective" if self.origin == "authorized_observation" else "fixture_suite",
                mode="stream" if candidate.body.stream else "unary", observed_at=datetime.now(UTC),
                request_id=candidate.request_id, trace_id=candidate.trace_id,
                accounting_id=accounting_id if self.origin != "synthetic_fixture" else None,
                attempt_id=foreground_attempt if self.origin != "synthetic_fixture" else None,
                actual_model=candidate.observed,
            )
            mark = perf_counter()
            local = LOCAL_EVALUATOR.evaluate(entered)
            local_ms = (perf_counter() - mark) * 1000
            if decide_quality(threshold, local=local).status in ("passed", "failed"):
                return work("local", "trusted_local_gate_decisive", "local")
        if not required and complexity not in policy.optional_complexity:
            return work("skipped", "optional_complexity_not_selected")
        if policy.judge is None:
            return work("unavailable", "no_permitted_judge")
        if not can_account or accounting_id is None or foreground_attempt is None:
            return work("unavailable", "strict_accounting_required")
        evidence = None
        if binding and binding.send_reference and isinstance(binding.case.reference, TextReference):
            evidence = ReferenceEvidence(
                text=json.dumps(binding.case.reference.accepted, ensure_ascii=False),
                origin="operator_answer" if binding.case.provenance == "operator-reference-v1" else "independent_annotation",
                identity=Versioned(id=binding.case.id, version=binding.case.dataset.version),
            )
        generate = category in policy.reference_categories and evidence is None
        strategy: Strategy = "reference_judge" if generate else "direct"
        if (2 if generate else 1) > policy.max_operations:
            return work("unavailable", "operation_bound_exceeded", strategy)
        try:
            job = plan_judge(candidate, policy.judge, self.env, generate_reference=generate, evidence=evidence)
        except JudgeStop as exc:
            return work("unavailable", exc.reason, strategy)
        except ValueError:
            return work("unavailable", "judgment_evidence_invalid", strategy)
        estimates = (job.reference.estimate, job.judge.estimate) if job.reference else (job.judge.estimate,)
        if not self._cost_allowed(required, *estimates):
            return work("unavailable" if required else "skipped",
                        "verification_estimate_unknown" if _total(*estimates) is None else "verification_estimate_exceeds_ceiling",
                        strategy, job)
        return work("scheduled", "required_evidence_pending" if required else "optional_evidence_selected", strategy, job)

    @observed("quality.evaluate", lambda value: "completed" if value.status == "evaluated" else "unavailable")
    async def assess(self, work: Work, ledger: ProviderCallLedger) -> JudgeAssessment:
        """Assess planned work inside a workflow whose caller has claimed the ledger."""
        base = work.decision
        if (work.job is None or base.accounting_id is None or base.foreground_attempt is None
                or base.policy is None or base.population is None):
            raise ValueError("Assessment requires an authorized accounted job.")
        return await AccountedJudge(self.env, ledger).evaluate(
            work.job, base.accounting_id, base.foreground_attempt, JudgeProvenance(base.policy, base.population, self.origin),
            approve=lambda *items: self._cost_allowed(base.required, *items),
        )

    async def run(
        self, work: Work, ledger: ProviderCallLedger, publish: Callable[[VerificationDecision], None],
        *, durable_claim: bool = False,
    ) -> None:
        base, job = work.decision, work.job
        accounting_id, foreground = base.accounting_id, base.foreground_attempt
        if job is None or accounting_id is None or foreground is None or base.policy is None or base.population is None:
            return
        started = perf_counter()
        claimed = False
        status: Workflow = "failed"
        reason = "verification_interrupted"
        result = None
        try:
            if not durable_claim:
                with CancelScope(shield=True):
                    await run_in_threadpool(ledger.transition_verification, accounting_id, "running")
                    claimed = True
            publish(base.model_copy(update={"status": "running"}))
            result = await self.assess(work, ledger)
            status = "completed" if result.status == "evaluated" else "failed"
            reason = result.reason
        except asyncio.CancelledError:
            status, reason = "cancelled", "verification_cancelled"
            raise
        except (SQLAlchemyError, LedgerConflict):
            reason = "verification_claim_unavailable"
        except Exception:
            reason = "verification_execution_failed"
        finally:
            if claimed:
                with CancelScope(shield=True):
                    try:
                        await run_in_threadpool(ledger.transition_verification, accounting_id,
                                                "completed" if status == "completed" else "failed")
                    except (SQLAlchemyError, LedgerConflict):
                        status, reason = "failed", "verification_lifecycle_unresolved"
            quality = decide_quality(work.threshold, local=base.local, judge=result)
            publish(base.model_copy(update={
                "status": status, "reason": reason, "judge": result, "quality": quality,
                "workflow_ms": (perf_counter() - started) * 1000,
            }))
