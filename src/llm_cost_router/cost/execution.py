"""Account for one authorized invocation without adding retries or fallback."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, TypeAlias, cast, get_args
from uuid import UUID

from anyio import CancelScope
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.core.exceptions import (
    ApplicationError,
    ExecutionDeadlineExceeded,
    IncompleteProviderStreamError,
    LedgerUnavailableError,
    ProviderInvalidRequestError,
    ProviderError,
    ProviderTimeoutError,
    UnsupportedCapabilityError,
)
from llm_cost_router.cost.calculation import ActualCost, calculate_actual_cost
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError
from llm_cost_router.cost.estimation import CostEstimate
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence, EstimateSnapshot, Purpose, TerminalStatus
from llm_cost_router.cost.pricing import PricingContext, PricingRegistry
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.telemetry import Invocation, dispatch_marker, invocation, observe, observed, outcome as observed_outcome, record
from llm_cost_router.providers.interface import BaseProvider, Outcome, ProviderRequest, ProviderResponse, ProviderResponseChunk
from llm_cost_router.reliability.circuit import Permit
from llm_cost_router.reliability.runtime import Execution, active_execution
from llm_cost_router.reliability.retry import RetryStep, classify, retry_step

if TYPE_CHECKING:
    from llm_cost_router.router.decision import RoutingDecision

logger = get_logger("cost.execution")
_OUTCOMES = frozenset(get_args(Outcome))
Observed: TypeAlias = ProviderResponse | ProviderResponseChunk
TimeoutBoundary: TypeAlias = Literal["foreground", "attempt", "stream_first", "stream_idle", "stream_total", "verification", "recovery", "sdk"]


@dataclass(frozen=True)
class SettledAttempt:
    actual: ActualCost
    evidence: AttemptEvidence
    persisted: bool


@dataclass
class AccountedAttempt:
    ledger: ProviderCallLedger
    id: UUID
    provider: str
    requested_model: str
    registry: PricingRegistry
    context: PricingContext
    started_at: datetime
    dispatched: bool = False
    execution: Execution | None = None
    permit: Permit | None = None
    invoked_at: float | None = None
    attempt_limit: float | None = None
    observed_operation: bool = False
    last_settlement: SettledAttempt | None = None
    purpose: Purpose = "original"
    accounting_id: UUID | None = None
    observation: Invocation | None = None

    async def dispatch(self) -> None:
        # Cancellation of the HTTP task cannot interrupt the DB commit and
        # concurrently enter provider execution on another path.
        with CancelScope(shield=True):
            try:
                with observe("finance.dispatch_marker"):
                    await run_in_threadpool(self.ledger.mark_dispatched, self.id)
            except (SQLAlchemyError, LedgerConflict):
                raise LedgerUnavailableError("Provider dispatch marker could not be committed.") from None
            self.dispatched = True
            dispatch_marker(self.provider, self.purpose)

    def begin(self, mode: str = "unary") -> None:
        if self.execution is not None:
            self.execution.deadline.require()
            self.invoked_at = self.execution.runtime.clock()
        self.observation = invocation(self.provider, self.purpose, mode, attempt=self.id, accounting=self.accounting_id)

    async def generate(self, provider: BaseProvider, request: ProviderRequest) -> tuple[ProviderResponse, SettledAttempt]:
        if self.execution is None:
            return await self.complete(lambda: provider.complete(request))
        execution = self.execution

        async def invoke() -> ProviderResponse:
            return await provider.complete(execution.request(request, provider.default_timeout))

        return await self.complete(invoke, cap=request.timeout or provider.default_timeout)

    async def complete(
        self, call: Callable[[], Awaitable[ProviderResponse]], *, cap: float | None = None,
    ) -> tuple[ProviderResponse, SettledAttempt]:
        if self.execution is None and self.ledger.budgets is None:
            await self.dispatch()
        try:
            if self.execution is not None:
                execution = self.execution
                execution.deadline.require()
                await self.dispatch()
                policy_cap = execution.runtime.policy.attempt_seconds
                seconds = min(cap, policy_cap) if cap is not None else policy_cap
                limit = execution.deadline.child(seconds, "attempt")
                self.attempt_limit = min(seconds, limit.require())

                async def invoke() -> ProviderResponse:
                    self.begin()
                    return await call()

                response = await limit.run(invoke)
            else:
                if self.ledger.budgets is not None:
                    await self.dispatch()
                self.begin()
                response = await call()
        except BaseException as exc:
            with CancelScope(shield=True):
                try:
                    await self.failure(exc)
                except Exception:
                    logger.error("Provider attempt remains unresolved", extra={"provider_call_id": str(self.id)})
            raise
        return response, await self.settle(response, "completed")

    async def failure(self, exc: BaseException, observed: Observed | None = None) -> SettledAttempt:
        error_code = exc.error_code if isinstance(exc, ApplicationError) else "PROVIDER_EXECUTION_ERROR"
        status: TerminalStatus
        if not self.dispatched or (self.execution is not None and self.invoked_at is None) or (
            observed is None and isinstance(exc, (ProviderInvalidRequestError, UnsupportedCapabilityError))
            and exc.http_status == 400
        ):
            status = "not_dispatched"
        elif isinstance(exc, (ProviderTimeoutError, TimeoutError)):
            status = "timeout"
        elif isinstance(exc, asyncio.CancelledError):
            status, error_code = "cancelled", "STREAM_CANCELLED"
        elif isinstance(exc, IncompleteProviderStreamError):
            status = "incomplete"
        else:
            status = "provider_failure"
        return await self.settle(observed, status, error_code, error=exc)

    async def settle(
        self, observed: Observed | None, status: TerminalStatus, error_code: str | None = None,
        *, error: BaseException | None = None,
    ) -> SettledAttempt:
        if self.observation is not None:
            self.observation.stop_clock()
        usage = observed.usage if isinstance(observed, ProviderResponse) or (observed is not None and observed.terminal) else None
        result = calculate_actual_cost(
            self.provider, self.requested_model, observed.reported_model if observed is not None else None, usage,
            registry=self.registry, context=self.context, started_at=self.started_at,
            reported_provider=observed.provider if observed is not None else None,
        )
        if isinstance(observed, ProviderResponse):
            raw_outcome = observed.metadata.get("outcome")
            response_id = observed.metadata.get("id") or observed.metadata.get("response_id")
            if response_id is None and observed.provider == "gemini":
                response_id = getattr(observed.raw_response, "response_id", None)
        elif isinstance(observed, ProviderResponseChunk):
            raw_outcome = observed.outcome
            response_id = observed.provider_response_id
        else:
            raw_outcome = response_id = None
        outcome = cast(Outcome, raw_outcome) if isinstance(raw_outcome, str) and raw_outcome in _OUTCOMES else None
        if status == "completed" and outcome in (None, "incomplete"):
            status = "incomplete"
        evidence = AttemptEvidence.capture(
            status, result, usage, received_response=observed is not None, outcome=outcome,
            finish_reason=observed.finish_reason if observed is not None else None,
            latency_ms=observed.latency_ms if observed is not None else None, error_code=error_code,
            provider_response_id=response_id if isinstance(response_id, str) else None,
        )
        if self.execution is not None:
            elapsed = ((self.execution.runtime.clock() - self.invoked_at) * 1000
                       if self.invoked_at is not None else evidence.latency_ms)
            boundary = (cast(TimeoutBoundary, error.boundary) if isinstance(error, ExecutionDeadlineExceeded)
                        else "sdk" if isinstance(error, (ProviderTimeoutError, TimeoutError)) else None)
            evidence = evidence.model_copy(update={"latency_ms": evidence.latency_ms if observed is not None and
                                                  evidence.latency_ms is not None else elapsed,
                                                  "timeout_boundary": boundary, "execution_cap_seconds": self.attempt_limit})
            if not self.observed_operation:
                self.observed_operation = True
                runtime = self.execution.runtime
                if runtime.policy.circuit.backend == "redis":
                    with CancelScope(shield=True):
                        await run_in_threadpool(runtime.record, (self.provider, self.requested_model), self.permit, self.id,
                                                invoked=self.invoked_at is not None and status != "not_dispatched",
                                                observed=observed, error=error, elapsed_ms=elapsed)
                else:
                    runtime.record((self.provider, self.requested_model), self.permit, self.id,
                                   invoked=self.invoked_at is not None and status != "not_dispatched",
                                   observed=observed, error=error, elapsed_ms=elapsed)
        with CancelScope(shield=True):
            try:
                with observe("finance.settle") as settlement:
                    stored = await run_in_threadpool(self.ledger.finalize, self.id, evidence)
                    settlement.result = ("unavailable" if stored is False else "duplicate"
                                         if self.last_settlement and self.last_settlement.persisted else "settled")
                if stored is False:
                    self._finish_observation(evidence, False, error)
                    self.last_settlement = SettledAttempt(result, evidence, False)
                    return self.last_settlement
            except (SQLAlchemyError, LedgerConflict):
                logger.error("Provider attempt finalization unavailable", extra={"provider_call_id": str(self.id)})
                self._finish_observation(evidence, False, error)
                self.last_settlement = SettledAttempt(result, evidence, False)
                return self.last_settlement
        self.last_settlement = SettledAttempt(result, evidence, True)
        self._finish_observation(evidence, True, error)
        return self.last_settlement

    def _finish_observation(self, evidence: AttemptEvidence, persisted: bool, error: BaseException | None) -> None:
        if self.observation is not None:
            result = evidence.status
            if result == "provider_failure":
                result = "throttled" if error and observed_outcome(error) == "throttled" else "failure"
            elif result == "completed" and evidence.outcome is not None:
                result = evidence.outcome
            self.observation.finish(result, usage=evidence.native_usage is not None,
                                    cost_complete=evidence.total is not None, persisted=persisted)


@observed("finance.prepare")
async def prepare_accounted_attempt(
    ledger: ProviderCallLedger, request_id: UUID, *, purpose: Purpose, provider: str, requested_model: str,
    registry: PricingRegistry, context: PricingContext, estimate: CostEstimate | None = None,
    started_at: datetime | None = None, predecessor: UUID | None = None,
    decision: RoutingDecision | None = None,
    fallback_id: UUID | None = None,
    provider_request: ProviderRequest | None = None,
) -> AccountedAttempt:
    at = started_at or datetime.now(UTC)
    if at.utcoffset() is None:
        raise ValueError("Pricing timestamps require a time zone.")
    execution = active_execution.get()
    permit = None
    try:
        if execution is not None:
            execution.deadline.require()
            with observe("reliability.circuit"):
                permit = await execution.runtime.admission((provider, requested_model), execution.deadline)
            if ledger.budgets is not None:
                execution.deadline.require()
        budgets = ledger.budgets
        proposal = budgets.proposal(estimate, provider_request) if budgets is not None else None
        if proposal is not None and budgets is not None and budgets.policy is not None:
            budgets.policy.hard.validate_quote(proposal, budgets.local_loopback)
        with CancelScope(shield=True):
            identity = await run_in_threadpool(
                ledger.prepare_attempt, request_id, purpose=purpose, provider=provider, requested_model=requested_model,
                estimate=EstimateSnapshot.capture(estimate) if estimate else None, predecessor=predecessor,
                **({"decision": decision} if decision is not None else {}),
                **({"fallback_id": fallback_id} if fallback_id is not None else {}),
                **({"reservation": proposal} if proposal is not None else {}),
            )
    except BaseException as exc:
        if execution is not None and permit is not None:
            with CancelScope(shield=True):
                await execution.runtime.release(permit)
        budgets = ledger.budgets
        if decision is not None and budgets is not None and budgets.policy and budgets.policy.financial_routing:
            from llm_cost_router.budget.routing import record_denial

            reason = exc.reason if isinstance(exc, BudgetAdmissionError) else "preparation_unavailable"
            with CancelScope(shield=True):
                try:
                    await run_in_threadpool(record_denial, budgets, decision.id, request_id, reason)
                except SQLAlchemyError:
                    logger.warning("Financial routing outcome could not be recorded", extra={"decision_id": str(decision.id)})
        if isinstance(exc, (SQLAlchemyError, LedgerConflict)):
            raise LedgerUnavailableError("Provider intent could not be committed.") from None
        raise
    return AccountedAttempt(ledger, identity, provider, requested_model, registry, context, at, execution=execution,
                            permit=permit, purpose=purpose, accounting_id=request_id)


async def generate_foreground(
    first: AccountedAttempt, provider: BaseProvider, request: ProviderRequest,
    prepare_retry: Callable[[UUID], Awaitable[AccountedAttempt]], steps: list[RetryStep],
    *, max_attempts: int | None = None,
) -> tuple[ProviderResponse, SettledAttempt, AccountedAttempt]:
    """Run same-deployment attempts while foreground accounting remains open."""
    execution = first.execution
    assert execution is not None
    policy = execution.runtime.policy.retry
    if max_attempts is not None:
        policy = policy.model_copy(update={"max_attempts": min(policy.max_attempts, max_attempts)})
    attempt = first
    for count in range(1, policy.max_attempts + 1):
        try:
            response, settlement = await attempt.generate(provider, request)
        except ProviderError as exc:
            if not attempt.last_settlement or not attempt.last_settlement.persisted:
                raise LedgerUnavailableError("A foreground attempt could not be settled.") from None
            failure = classify(exc)
            remaining = execution.deadline.remaining()
            if attempt.permit is not None and attempt.permit.trial:
                steps.append(RetryStep(attempt.id, failure, remaining, "half_open_trial"))
                raise
            decision = retry_step(policy, attempt.id, failure, count, remaining)
            steps.append(decision)
            record("reliability.retry", "accepted" if decision.delay_seconds is not None else "rejected")
            if decision.delay_seconds is None:
                raise
            with observe("reliability.backoff"):
                await execution.deadline.run(lambda: asyncio.sleep(decision.delay_seconds or 0))
            attempt = await prepare_retry(attempt.id)
        else:
            return response, settlement, attempt
    raise AssertionError("The retry policy did not enforce its attempt limit.")
