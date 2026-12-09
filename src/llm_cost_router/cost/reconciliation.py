"""Read-only ledger inspection and explicitly approved append-only reconciliation."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from typing import Annotated, Any, Literal, Self
from uuid import UUID, uuid4

from pydantic import AfterValidator, BaseModel, Field, TypeAdapter, ValidationError, model_validator
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from llm_cost_router.cost.aggregation import RequestCostSummary, summarize_snapshot
from llm_cost_router.cost.budget import sync_reservation
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger, lock_attempt, lock_request
from llm_cost_router.cost.ledger_evidence import (
    Amount, AttemptEvidence, ComponentSnapshot, Currency, EvidenceModel, safe_identifier,
)
from llm_cost_router.cost.money import sum_known_amounts, token_charge
from llm_cost_router.cost.pricing import Count, PricingContext, PricingRecord, PricingRegistry, UTCDateTime
from llm_cost_router.database.ledger_models import ProviderCall, ReconciliationRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.auth.audit import MutationAudit
from llm_cost_router.providers.interface import TokenUsage
from llm_cost_router.providers.usage import normalize_usage
from llm_cost_router.observability.telemetry import observed


def _safe(value: str) -> str:
    if safe_identifier(value) is None:
        raise ValueError("A safe source or identity label is required.")
    return value


Label = Annotated[str, Field(strict=True), AfterValidator(_safe)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ChargeScope = Literal["supported_token_charges", "provider_invoice_charge"]


class EvidenceOrigin(EvidenceModel):
    source: Label
    evidence_id: Label
    observed_at: UTCDateTime


class AttemptMatch(EvidenceOrigin):
    accounting_id: UUID
    provider: Label
    receipt: Label
    native_model: Label
    dispatched_at: UTCDateTime

    @model_validator(mode="after")
    def observation(self) -> Self:
        if self.observed_at < self.dispatched_at:
            raise ValueError("An observation cannot precede dispatch.")
        return self


class ExternalUsage(AttemptMatch):
    kind: Literal["external_usage"]
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None
    cached_read: Count | None = None
    cache_creation: Count | None = None
    cache_write_5m: Count | None = None
    cache_write_1h: Count | None = None
    thoughts: Count | None = None
    tool_prompt: Count | None = None

    @model_validator(mode="after")
    def validate_usage(self) -> Self:
        if self.input_tokens is None and self.output_tokens is None:
            raise ValueError("External usage requires a native input or output count.")
        allowed = {
            "openai": {"cached_read", "cache_creation"},
            "anthropic": {"cached_read", "cache_creation", "cache_write_5m", "cache_write_1h"},
            "gemini": {"cached_read", "thoughts", "tool_prompt"},
        }.get(self.provider)
        if allowed is None or any(
            getattr(self, name) is not None and name not in allowed
            for name in ("cached_read", "cache_creation", "cache_write_5m", "cache_write_1h", "thoughts", "tool_prompt")
        ):
            raise ValueError("Unsupported external usage category for this provider.")
        return self

    def normalized(self) -> TokenUsage:
        details: dict[str, Any]
        if self.provider == "openai":
            details = {"prompt_tokens_details": {"cached_tokens": self.cached_read, "cache_write_tokens": self.cache_creation}}
        elif self.provider == "anthropic":
            details = {
                "cache_read_input_tokens": self.cached_read, "cache_creation_input_tokens": self.cache_creation,
                "cache_creation": {"ephemeral_5m_input_tokens": self.cache_write_5m,
                                   "ephemeral_1h_input_tokens": self.cache_write_1h},
            }
        else:
            details = {"cached_content_token_count": self.cached_read, "thoughts_token_count": self.thoughts,
                       "tool_use_prompt_token_count": self.tool_prompt}
        return normalize_usage(self.provider, input_tokens=self.input_tokens, output_tokens=self.output_tokens,
                               reported_total=self.total_tokens, raw_usage=details)


class ExternalCharge(AttemptMatch):
    kind: Literal["external_charge"]
    amount: Amount
    currency: Currency
    scope: ChargeScope


class AggregateCharge(EvidenceOrigin):
    kind: Literal["aggregate_charge"]
    provider: Label
    interval_start: UTCDateTime
    interval_end: UTCDateTime
    amount: Amount
    currency: Currency
    scope: ChargeScope
    # This is an independently enumerated population, never inferred from dates.
    attempt_ids: Annotated[tuple[UUID, ...], Field(max_length=250)] = ()

    @model_validator(mode="after")
    def interval(self) -> Self:
        if self.interval_start >= self.interval_end or len(set(self.attempt_ids)) != len(self.attempt_ids):
            raise ValueError("Invalid billing interval or duplicate population members.")
        return self


class InternalReview(EvidenceOrigin):
    kind: Literal["recompute", "confirm_not_dispatched"]
    accounting_id: UUID
    attempt_id: UUID
    original_sha256: Digest


Evidence = Annotated[ExternalUsage | ExternalCharge | AggregateCharge | InternalReview, Field(discriminator="kind")]
evidence_input = TypeAdapter(Evidence)
MatchStatus = Literal[
    "matched", "unmatched", "ambiguous", "incompatible_currency", "incompatible_scope",
    "stale_evidence", "insufficient_evidence", "no_change", "duplicate", "conflicting_evidence",
]
Code = Literal[
    "prepared", "dispatch_indeterminate", "stale_prepared", "stale_dispatch", "stale_verification",
    "model_missing", "usage_missing", "pricing_unresolved", "partial_charges", "conflicting_usage",
    "component_mismatch", "subtotal_mismatch", "total_mismatch", "price_mismatch",
    "aggregate_mismatch", "mixed_currencies", "separate_charges", "invalid_stored_evidence",
]


class Discrepancy(BaseModel):
    code: Code
    classification: Literal["pending", "limitation", "contradiction"]
    attempt_id: UUID | None = None
    age_seconds: float | None = None


class Preview(BaseModel):
    evidence_id: str
    status: MatchStatus
    attempt_id: UUID | None = None
    original_sha256: str | None = None
    local_total: Decimal | None = None
    external_amount: Decimal | None = None
    effective_total: Decimal | None = None
    comparison: Literal["equal", "different", "not_comparable"] | None = None


def _comparison(local: Decimal | None, external: Decimal) -> Literal["equal", "different", "not_comparable"]:
    if local is None:
        return "not_comparable"
    return "equal" if local == external else "different"


def _utc(value: datetime) -> datetime:
    # SQLite drops stored zone offsets. This ledger always writes UTC timestamps.
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def fingerprint(call: ProviderCall) -> str:
    original = (str(call.id), call.provider, call.requested_model, call.status,
                _utc(call.dispatched_at).isoformat() if call.dispatched_at else None, call.evidence)
    return sha256(json.dumps(original, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _price_is_applicable(call: ProviderCall, evidence: AttemptEvidence) -> bool:
    price, at, context = evidence.price, evidence.pricing_at, evidence.context
    if not price or not at or not context or price.effective_from is None:
        return False
    size = context.prompt_tokens
    return (
        price.provider == call.provider and price.native_model == evidence.reported_model
        and price.conditions.dimensions == context.dimensions
        and context.execution == "cloud_api" and price.effective_from <= at
        and (price.effective_until is None or at < price.effective_until)
        and (evidence.currency is None or price.currency == evidence.currency)
        and (price.conditions.min_prompt_tokens is None or (size is not None and size >= price.conditions.min_prompt_tokens))
        and (price.conditions.max_prompt_tokens_exclusive is None
             or (size is not None and size < price.conditions.max_prompt_tokens_exclusive))
    )


def _audit_amounts(call: ProviderCall, evidence: AttemptEvidence) -> tuple[list[Code], tuple[ComponentSnapshot, ...]]:
    flags: list[Code] = []
    price = evidence.price
    if price is None:
        if evidence.components or (evidence.total is not None and evidence.charge_status not in ("local_no_api_charge", "calculated")):
            flags.append("price_mismatch")
        return flags, ()
    if not _price_is_applicable(call, evidence):
        return ["price_mismatch"], ()
    expected = []
    observed = {q.category: q.count for q in evidence.quantities}
    if (len({c.category for c in evidence.components}) != len(evidence.components)
            or any(q.category == "cache_write" for q in evidence.components)):
        return ["price_mismatch"], ()
    if any(observed.get(c.category) != c.tokens for c in evidence.components):
        return ["component_mismatch"], ()
    if any(count and key in {"standard_input", "standard_output", "cached_input", "cache_write_5m", "cache_write_1h"}
           and key not in {c.category for c in evidence.components} for key, count in observed.items()):
        return ["component_mismatch"], ()
    for component in evidence.components:
        rate = getattr(price.rates, component.category)
        if rate != component.rate_per_million:
            flags.append("price_mismatch")
        count = component.tokens
        amount = Decimal(0) if count == 0 else token_charge(count, rate) if count is not None and rate is not None else None
        if amount != component.amount:
            flags.append("component_mismatch")
        expected.append(ComponentSnapshot.model_validate({**component.model_dump(), "rate_per_million": rate, "amount": amount}))
    subtotal = sum_known_amounts(c.amount for c in expected)
    if subtotal != evidence.subtotal:
        flags.append("subtotal_mismatch")
    if evidence.total is not None and evidence.total != subtotal:
        flags.append("total_mismatch")
    return list(dict.fromkeys(flags)), tuple(expected)


def inspect_request(
    ledger: ProviderCallLedger, identity: UUID, *, now: datetime, stale_after: timedelta,
    expected: RequestCostSummary | None = None,
) -> tuple[Discrepancy, ...]:
    """Inspect a bounded request without changing any execution or money."""
    if now.utcoffset() is None or stale_after <= timedelta(0):
        raise ValueError("Inspection requires an aware clock and positive stale threshold.")
    snapshot = ledger.reconciled_snapshot(identity)
    if snapshot is None:
        return ()
    request, rows = snapshot
    items: list[Discrepancy] = []

    def flag(code: Code, classification: Literal["pending", "limitation", "contradiction"], call=None, age=None):
        items.append(Discrepancy(code=code, classification=classification, attempt_id=call.id if call else None, age_seconds=age))

    last = _utc(request.created_at)
    for call, adjustment, _ in rows:
        last = max(last, _utc(call.finalized_at or call.dispatched_at or call.created_at))
        if adjustment is not None and adjustment.effective is None:
            continue
        if call.status in ("prepared", "dispatched"):
            age = max(0.0, (now - _utc(call.dispatched_at or call.created_at)).total_seconds())
            flag("prepared" if call.status == "prepared" else "dispatch_indeterminate", "pending", call, age)
            if age >= stale_after.total_seconds():
                flag("stale_prepared" if call.status == "prepared" else "stale_dispatch", "pending", call, age)
            continue
        payload = adjustment.effective if adjustment is not None else call.evidence
        if call.status == "not_dispatched":
            continue
        if not payload:
            flag("invalid_stored_evidence", "contradiction", call)
            continue
        try:
            evidence = AttemptEvidence.model_validate(payload)
            codes, _ = _audit_amounts(call, evidence)
        except (ValidationError, ArithmeticError, TypeError, ValueError):
            flag("invalid_stored_evidence", "contradiction", call)
            continue
        for code in codes:
            flag(code, "contradiction", call)
        if evidence.reported_model is None:
            flag("model_missing", "limitation", call)
        if evidence.native_usage is None:
            flag("usage_missing", "limitation", call)
        if evidence.price is None and evidence.charge_status != "local_no_api_charge":
            flag("pricing_unresolved", "limitation", call)
        if evidence.total is None and evidence.subtotal is not None:
            flag("partial_charges", "limitation", call)
        if evidence.charge_status == "inconsistent_usage":
            flag("conflicting_usage", "contradiction", call)
        if evidence.separate_charges:
            flag("separate_charges", "limitation", call)

    if request.verification in ("scheduled", "running") and now - last >= stale_after:
        flag("stale_verification", "pending", age=(now - last).total_seconds())
    try:
        summary = summarize_snapshot(identity, snapshot)
    except ValidationError:
        return tuple(items)
    if summary.status == "incompatible_currency":
        flag("mixed_currencies", "contradiction")
    if expected is not None and expected.accounting_id == identity and (
        expected.status, expected.currency, expected.known_subtotal, expected.total
    ) != (summary.status, summary.currency, summary.known_subtotal, summary.total):
        flag("aggregate_mismatch", "contradiction")
    return tuple(items)


def _find(session: Session, evidence: ExternalUsage | ExternalCharge | InternalReview) -> list[ProviderCall]:
    if isinstance(evidence, InternalReview):
        row = session.scalar(select(ProviderCall).where(
            ProviderCall.request_id == evidence.accounting_id, ProviderCall.id == evidence.attempt_id,
        ))
        return [row] if row else []
    # Scope is a server-minted durable request, never a client correlation ID.
    # Fetch at most two exact candidates to preserve ambiguity without broad scans.
    rows = session.scalars(select(ProviderCall).where(
        ProviderCall.request_id == evidence.accounting_id, ProviderCall.provider == evidence.provider,
        ProviderCall.dispatched_at == evidence.dispatched_at,
        ProviderCall.evidence["provider_response_id"].as_string() == evidence.receipt,
        ProviderCall.evidence["reported_model"].as_string() == evidence.native_model,
    ).limit(2)).all()
    return list(rows)


def _calculate_external(call: ProviderCall, original: AttemptEvidence, supplied: ExternalUsage) -> AttemptEvidence | None:
    if not _price_is_applicable(call, original) or not original.price or not original.context or not original.pricing_at:
        return None
    price = PricingRecord.model_validate(original.price.model_dump())
    usage = supplied.normalized()
    context = PricingContext.model_validate({**original.context.model_dump(), "prompt_tokens": None})
    result = calculate_actual_cost(call.provider, call.requested_model, supplied.native_model, usage,
                                  registry=PricingRegistry(records=(price,)), context=context, started_at=original.pricing_at,
                                  returned_revision=price.revision, reported_provider=supplied.provider)
    if result.status != "calculated":
        return None
    recovered = AttemptEvidence.capture(
        original.status, result, usage, received_response=original.received_response,
        outcome=original.outcome, finish_reason=original.finish_reason, latency_ms=original.latency_ms,
        error_code=original.error_code, provider_response_id=original.provider_response_id,
    )
    if original.native_usage and recovered.native_usage:
        known = original.native_usage.model_dump(exclude_none=True, exclude={"total_source"})
        new = recovered.native_usage.model_dump()
        if any(new[k] != value for k, value in known.items()):
            return None
    counts = {q.category: q.count for q in recovered.quantities}
    if any(q.count is not None and counts.get(q.category) != q.count for q in original.quantities):
        return None
    if original.total is not None and original.total != recovered.total:
        return None
    return recovered


def _effective_evidence(session: Session, call: ProviderCall) -> AttemptEvidence | None:
    adjustment = session.scalar(select(ReconciliationRecord).where(
        ReconciliationRecord.attempt_id == call.id, ReconciliationRecord.slot == "accounting",
    ))
    payload = adjustment.effective if adjustment is not None else call.evidence
    return AttemptEvidence.model_validate(payload) if payload is not None else None


def _proposal(
    call: ProviderCall, evidence: ExternalUsage | ExternalCharge | InternalReview,
    current: AttemptEvidence | None,
) -> tuple[MatchStatus, AttemptEvidence | None]:
    if isinstance(evidence, InternalReview) and evidence.original_sha256 != fingerprint(call):
        return "stale_evidence", None
    if isinstance(evidence, InternalReview) and evidence.kind == "confirm_not_dispatched":
        return ("matched" if call.status == "prepared" and call.dispatched_at is None else "insufficient_evidence"), None
    if call.evidence is None:
        return "insufficient_evidence", None
    original = AttemptEvidence.model_validate(call.evidence)
    if isinstance(evidence, ExternalCharge):
        if current is None:
            return "insufficient_evidence", None
        currency = current.currency or (current.price.currency if current.price is not None else None)
        if currency is not None and currency != evidence.currency:
            return "incompatible_currency", None
        return "matched", None
    if isinstance(evidence, ExternalUsage):
        recovered = _calculate_external(call, original, evidence)
        if recovered is None:
            return "insufficient_evidence", None
        if original == recovered:
            return "no_change", None
        return "matched", recovered
    codes, expected = _audit_amounts(call, original)
    if not codes:
        return "no_change", None
    if not expected or "price_mismatch" in codes or original.charge_status not in ("calculated", "partial"):
        return "insufficient_evidence", None
    if original.charge_status == "calculated" and any(c.amount is None or c.quantity_is_partial for c in expected):
        return "insufficient_evidence", None
    subtotal = sum_known_amounts(c.amount for c in expected)
    corrected = AttemptEvidence.model_validate({
        **original.model_dump(), "components": expected, "subtotal": subtotal,
        "total": subtotal if original.charge_status == "calculated" and original.total is not None else None,
    })
    return "matched", corrected


def _aggregate_preview(session: Session, evidence: AggregateCharge, ledger: ProviderCallLedger) -> Preview:
    status: MatchStatus = "unmatched"
    total = None
    if evidence.scope != "supported_token_charges":
        status = "incompatible_scope"
    elif evidence.attempt_ids:
        rows = session.execute(
            select(ProviderCall, ReconciliationRecord)
            .outerjoin(ReconciliationRecord, (ReconciliationRecord.attempt_id == ProviderCall.id)
                       & (ReconciliationRecord.slot == "accounting"))
            .where(ProviderCall.id.in_(evidence.attempt_ids))
        ).all()
        for call, _ in rows:
            ledger.require_owner(session, call.request_id)
        if len(rows) == len(evidence.attempt_ids) and all(
            call.provider == evidence.provider and call.dispatched_at is not None
            and evidence.interval_start <= _utc(call.dispatched_at) < evidence.interval_end
            for call, _ in rows
        ):
            observed = [
                AttemptEvidence.model_validate(payload)
                for call, correction in rows
                if (payload := correction.effective if correction is not None else call.evidence) is not None
            ]
            if any(item.currency is not None and item.currency != evidence.currency for item in observed):
                status = "incompatible_currency"
            elif len(observed) == len(rows) and all(item.total is not None for item in observed):
                status = "matched"
                total = sum_known_amounts(item.total for item in observed)
            else:
                status = "insufficient_evidence"
    return Preview(evidence_id=evidence.evidence_id, status=status, local_total=total, external_amount=evidence.amount,
                   comparison=_comparison(total, evidence.amount))


def preview(ledger: ProviderCallLedger, evidence: Evidence) -> Preview:
    with get_db_session(ledger.sessions) as session:
        if isinstance(evidence, AggregateCharge):
            return _aggregate_preview(session, evidence, ledger)
        ledger.require_owner(session, evidence.accounting_id)
        previous = session.scalar(select(ReconciliationRecord).where(
            ReconciliationRecord.source == evidence.source, ReconciliationRecord.evidence_id == evidence.evidence_id,
        ))
        if previous is not None:
            parent = session.scalar(select(ProviderCall.request_id).where(ProviderCall.id == previous.attempt_id))
            if parent is None:
                raise LedgerConflict("Correction ownership is unavailable.")
            ledger.require_owner(session, parent)
            return Preview(
                evidence_id=evidence.evidence_id,
                status="duplicate" if previous.supplied == evidence.model_dump(mode="json") else "conflicting_evidence",
                attempt_id=previous.attempt_id,
            )
        rows = _find(session, evidence)
        if len(rows) != 1:
            return Preview(evidence_id=evidence.evidence_id, status="ambiguous" if rows else "unmatched")
        call = rows[0]
        local_evidence = _effective_evidence(session, call)
        status, effective = _proposal(call, evidence, local_evidence)
        local = local_evidence.total if local_evidence is not None else None
        if isinstance(evidence, ExternalCharge) and (
            evidence.scope != "supported_token_charges" or status != "matched"
        ):
            local = None
        return Preview(evidence_id=evidence.evidence_id, status=status, attempt_id=call.id,
                       original_sha256=fingerprint(call), local_total=local,
                       external_amount=evidence.amount if isinstance(evidence, ExternalCharge) else None,
                       effective_total=effective.total if effective else None,
                       comparison=_comparison(local, evidence.amount) if isinstance(evidence, ExternalCharge) else None)


@observed("finance.reconcile")
def apply_correction(ledger: ProviderCallLedger, evidence: Evidence, *, approved_by: str,
                     audit: MutationAudit | None = None) -> UUID:
    operator = _safe(approved_by)
    if isinstance(evidence, AggregateCharge):
        raise LedgerConflict("Aggregate billing evidence is comparison-only.")
    supplied = evidence.model_dump(mode="json")

    def previous(session: Session) -> ReconciliationRecord | None:
        return session.scalar(select(ReconciliationRecord).where(
            ReconciliationRecord.source == evidence.source, ReconciliationRecord.evidence_id == evidence.evidence_id,
        ).join(ProviderCall, ProviderCall.id == ReconciliationRecord.attempt_id)
            .where(ProviderCall.request_id == evidence.accounting_id))

    def reuse(row: ReconciliationRecord) -> UUID:
        if row.supplied != supplied:
            raise LedgerConflict("The evidence identifier is already bound to different evidence.")
        return row.id

    try:
        with get_db_session(ledger.sessions) as session:
            ledger.require_owner(session, evidence.accounting_id)
            old = previous(session)
            if old is not None:
                return reuse(old)
            lock_request(session, evidence.accounting_id)
            rows = _find(session, evidence)
            if len(rows) != 1:
                raise LedgerConflict("Correction requires one exact attempt match.")
            identity = rows[0].id
            lock_attempt(session, identity)
            old = previous(session)
            if old is not None:
                return reuse(old)
            session.expire_all()
            rows = _find(session, evidence)
            if len(rows) != 1 or rows[0].id != identity:
                raise LedgerConflict("The evidence match changed before application.")
            call = rows[0]
            current = _effective_evidence(session, call) if isinstance(evidence, ExternalCharge) else None
            status, effective = _proposal(call, evidence, current)
            if status != "matched":
                raise LedgerConflict("Evidence does not support an applicable correction.")
            correction_id = uuid4()
            session.add(ReconciliationRecord(
                id=correction_id, attempt_id=call.id, slot="billing" if isinstance(evidence, ExternalCharge) else "accounting",
                source=evidence.source, evidence_id=evidence.evidence_id, approved_by=operator, applied_at=datetime.now(UTC),
                original_sha256=fingerprint(call), supplied=supplied,
                effective=effective.model_dump(mode="json") if effective is not None else None,
            ))
            if not isinstance(evidence, ExternalCharge) and inspect(session.connection()).has_table("budget_reservations"):
                session.flush()
                sync_reservation(session, call.id, datetime.now(UTC), ledger.budgets)
            if audit is not None:
                audit(session, correction_id)
        return correction_id
    except IntegrityError:
        with get_db_session(ledger.sessions) as session:
            ledger.require_owner(session, evidence.accounting_id)
            old = previous(session)
            if old is not None:
                return reuse(old)
        raise LedgerConflict("A different correction already occupies this attempt and scope.") from None
