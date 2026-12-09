"""Read-only aggregation of complete or partially known provider charges."""

from decimal import Decimal
from collections.abc import Sequence
from typing import Literal, cast
from uuid import UUID

from pydantic import BaseModel, Field

from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence, Purpose, VerificationState
from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, ReconciliationRecord

AggregationStatus = Literal[
    "disabled", "unavailable", "pending_execution", "pending_verification", "complete",
    "partial", "unknown", "indeterminate", "incompatible_currency", "no_dispatched_attempts",
]
_FOREGROUND = {"original", "retry", "fallback", "escalation"}


class AttemptCounts(BaseModel):
    recorded: int
    potentially_dispatched: int
    completed: int
    failed: int
    unpriced: int
    pending: int


class RequestCostSummary(BaseModel):
    accounting_id: UUID | None = None
    request_id: str | None = None
    trace_id: str | None = None
    status: AggregationStatus
    scope: Literal["request_api_token_charges"] = "request_api_token_charges"
    verification: VerificationState | None = None
    counts: AttemptCounts | None = None
    currency: str | None = None
    known_subtotal: Decimal | None = None
    total: Decimal | None = None
    generation_subtotal: Decimal | None = None
    verification_subtotal: Decimal | None = None
    by_purpose: dict[Purpose, Decimal] = Field(default_factory=dict)
    separate_charges: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    reconciled_attempts: int = 0
    billing_observations: int = 0


def aggregate_request(ledger: ProviderCallLedger, identity: UUID) -> RequestCostSummary:
    snapshot = ledger.reconciled_snapshot(identity)
    if snapshot is None:
        return RequestCostSummary(accounting_id=identity, status="unavailable", reasons=("request_missing",))
    return summarize_snapshot(identity, snapshot)


def summarize_snapshot(identity: UUID, snapshot: tuple[
    AccountingRequest, Sequence[tuple[ProviderCall, ReconciliationRecord | None, ReconciliationRecord | None]],
]) -> RequestCostSummary:
    request, rows = snapshot
    active = [(call, fix) for call, fix, _ in rows if fix is None or fix.effective is not None]
    pending = sum(call.status in ("prepared", "dispatched") for call, _ in active)
    potentially_dispatched = [(call, fix) for call, fix in active if call.status not in ("prepared", "not_dispatched")]
    amounts: list[tuple[Purpose, Decimal]] = []
    currencies: set[str] = set()
    separate: set[str] = set()
    reasons: set[str] = set()
    unpriced = 0
    for call, fix in potentially_dispatched:
        payload = fix.effective if fix is not None else call.evidence
        evidence = AttemptEvidence.model_validate(payload) if payload is not None else None
        if evidence is None or evidence.total is None:
            unpriced += 1
        if evidence is None:
            continue
        separate.update(evidence.separate_charges)
        if evidence.total is None:
            reasons.update(evidence.usage_issues)
        amount = evidence.total if evidence.total is not None else evidence.subtotal
        if amount is not None and evidence.currency is not None:
            currencies.add(evidence.currency)
            amounts.append((cast(Purpose, call.purpose), amount))

    mixed = len(currencies) > 1
    currency = next(iter(currencies)) if len(currencies) == 1 else None
    subtotal = sum_known_amounts(amount for _, amount in amounts) if not mixed else None
    by_purpose: dict[Purpose, Decimal] = {}
    if not mixed:
        for purpose in dict.fromkeys(purpose for purpose, _ in amounts):
            known = sum_known_amounts(value for kind, value in amounts if kind == purpose)
            if known is not None:
                by_purpose[purpose] = known
    generation = sum_known_amounts(amount for purpose, amount in by_purpose.items() if purpose in _FOREGROUND)
    verification = sum_known_amounts(amount for purpose, amount in by_purpose.items() if purpose not in _FOREGROUND)
    if mixed:
        reasons.add("mixed_currencies")
    if pending:
        reasons.add("attempt_finalization_pending")
    if unpriced:
        reasons.add("unpriced_attempts")
    if request.verification in ("scheduled", "running"):
        reasons.add("verification_pending")

    status: AggregationStatus
    if not request.foreground_closed:
        status = "pending_execution"
    elif request.verification in ("scheduled", "running"):
        status = "pending_verification"
    elif pending:
        status = "indeterminate"
    elif mixed:
        status = "incompatible_currency"
    elif not potentially_dispatched:
        status = "no_dispatched_attempts"
    elif unpriced:
        status = "partial" if subtotal is not None else "unknown"
    else:
        status = "complete"

    return RequestCostSummary(
        accounting_id=identity, request_id=request.request_id, trace_id=request.trace_id, status=status,
        verification=cast(VerificationState, request.verification),
        currency=currency, known_subtotal=subtotal, total=subtotal if status == "complete" else None,
        generation_subtotal=generation, verification_subtotal=verification, by_purpose=by_purpose,
        counts=AttemptCounts(
            recorded=len(rows), potentially_dispatched=len(potentially_dispatched),
            completed=sum(call.status == "completed" for call, _ in active),
            failed=sum(call.status in ("provider_failure", "timeout", "cancelled", "incomplete") for call, _ in active),
            unpriced=unpriced, pending=pending,
        ),
        separate_charges=tuple(sorted(separate)), reasons=tuple(sorted(reasons)),
        reconciled_attempts=sum(fix is not None for _, fix, _ in rows),
        billing_observations=sum(billing is not None for _, _, billing in rows),
    )
