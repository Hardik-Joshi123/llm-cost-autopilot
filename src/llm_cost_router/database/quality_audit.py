"""Append bounded, controlled quality evidence to linked strict accounting records."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.cost.ledger import LedgerConflict, lock_request
from llm_cost_router.database.ledger_models import ProviderCall, QualityAuditRecord, RoutingDecisionRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.evaluation.contracts import Frozen
from llm_cost_router.evaluation.judge import JudgeStop, _check_payload
from llm_cost_router.verification.escalation import DeliveryState, EscalationDecision
from llm_cost_router.verification.replacement import ReplacementDecision
from llm_cost_router.verification.selective import VerificationDecision

MAX_AUDIT_BYTES = 65_536
Slot = Literal["original_evaluation", "alternative_evaluation", "authorization", "escalation", "selection", "delivery"]


class DeliveryReceipt(Frozen):
    state: DeliveryState
    status_code: int | None = None
    selection_id: UUID | None = None
    selected_attempt: UUID | None = None


Snapshot = VerificationDecision | EscalationDecision | ReplacementDecision | DeliveryReceipt


def _owned(session: Session, request_id: UUID, attempt_id: UUID) -> ProviderCall:
    row = session.get(ProviderCall, attempt_id)
    if row is None or row.request_id != request_id:
        raise LedgerConflict("Quality audit attempt is outside the request.")
    return row


def append_quality(
    sessions: sessionmaker[Session], request_id: UUID, attempt_id: UUID, slot: Slot, entry: Snapshot,
) -> UUID:
    data = entry.model_dump_json()
    if len(data.encode()) > MAX_AUDIT_BYTES:
        raise LedgerConflict("Quality audit record exceeds its size limit.")
    try:
        _check_payload(data)
    except JudgeStop:
        raise LedgerConflict("Quality audit record contains an unsafe value.") from None
    identity = entry.id if not isinstance(entry, DeliveryReceipt) else uuid4()
    with get_db_session(sessions) as session:
        lock_request(session, request_id)
        anchor = _owned(session, request_id, attempt_id)
        existing = {
            row.slot: row for row in session.scalars(select(QualityAuditRecord).where(QualityAuditRecord.request_id == request_id))
        }
        if slot in existing:
            previous = existing[slot]
            if previous.attempt_id == attempt_id and previous.id == identity and previous.payload == entry.model_dump(mode="json"):
                return previous.id
            raise LedgerConflict("Conflicting quality audit evidence already exists.")
        related = None
        method = None
        if isinstance(entry, VerificationDecision) and slot in ("original_evaluation", "alternative_evaluation"):
            required_purpose = "original" if slot == "original_evaluation" else "escalation"
            if anchor.purpose != required_purpose or entry.accounting_id != request_id or entry.foreground_attempt != attempt_id:
                raise LedgerConflict("Quality evaluation is associated with the wrong attempt.")
            if entry.evaluated_model and (
                (entry.evaluated_model.provider, entry.evaluated_model.native_model)
                != (anchor.provider, (anchor.evidence or {}).get("reported_model"))
            ):
                raise LedgerConflict("Quality evaluation reports a different model.")
            if entry.judge:
                previous_id = attempt_id
                for purpose, linked in (("reference", entry.judge.reference_attempt), ("judge", entry.judge.judge_attempt)):
                    if linked is not None:
                        call = _owned(session, request_id, linked)
                        if call.purpose != purpose or call.predecessor_id != previous_id:
                            raise LedgerConflict("Judge or reference evidence has the wrong evaluated predecessor.")
                        previous_id = linked
                method = entry.judge.evaluator.id
            elif entry.local:
                method = entry.local.evaluator.id
        elif isinstance(entry, EscalationDecision) and slot in ("authorization", "escalation"):
            original = existing.get("original_evaluation")
            if (entry.accounting_id != request_id or entry.original.attempt_id != attempt_id or anchor.purpose != "original"
                    or original is None or entry.quality.model_dump(mode="json") != original.payload.get("quality")):
                raise LedgerConflict("Escalation lacks the linked original evaluation.")
            if slot == "authorization" and (entry.state != "planned" or not entry.target or entry.attempt_id is not None):
                raise LedgerConflict("Only a selected deployment can authorize recovery.")
            if entry.attempt_id is not None:
                other = _owned(session, request_id, entry.attempt_id)
                if other.predecessor_id != attempt_id or other.purpose != "escalation":
                    raise LedgerConflict("Escalation evidence does not match the attempt chain.")
                related = other.id
            # The authorization and terminal projection have distinct record identities.
            if slot == "escalation" and "authorization" in existing:
                if existing["authorization"].id != entry.id:
                    raise LedgerConflict("Terminal escalation differs from the authorized decision.")
                identity = uuid4()
        elif isinstance(entry, ReplacementDecision) and slot == "selection":
            original = existing.get("original_evaluation")
            alternative = existing.get("alternative_evaluation")
            if (anchor.purpose != "original" or entry.original.attempt_id != attempt_id
                    or original is None or original.id != entry.original_evaluation
                    or original.payload["quality"] != entry.original_quality.model_dump(mode="json")):
                raise LedgerConflict("Response selection needs its original evaluation.")
            if entry.alternative:
                other = _owned(session, request_id, entry.alternative.attempt_id)
                if (other.purpose != "escalation" or other.predecessor_id != attempt_id or alternative is None
                        or alternative.id != entry.alternative_evaluation or entry.alternative_quality is None
                        or alternative.payload["quality"] != entry.alternative_quality.model_dump(mode="json")):
                    raise LedgerConflict("Response selection needs its linked alternative evaluation.")
                related = other.id
            if entry.selected and entry.selected not in (entry.original, entry.alternative):
                raise LedgerConflict("Selection references a different response.")
        elif isinstance(entry, DeliveryReceipt) and slot == "delivery":
            selection = existing.get("selection")
            if anchor.purpose != "original":
                raise LedgerConflict("Delivery must be anchored to the original attempt.")
            if entry.selection_id:
                if selection is None or entry.selection_id != selection.id:
                    raise LedgerConflict("Delivery does not match the recorded selection.")
                selected = selection.payload.get("selected")
                expected = UUID(selected["attempt_id"]) if selected else None
                if expected != entry.selected_attempt:
                    raise LedgerConflict("Delivery does not match the selected attempt.")
            elif entry.selected_attempt not in (None, attempt_id) or selection is not None:
                raise LedgerConflict("Delivery lacks the required selection link.")
            related = entry.selected_attempt
        else:
            raise LedgerConflict("Invalid quality audit slot and record pairing.")
        routing = session.scalar(select(RoutingDecisionRecord.id).where(RoutingDecisionRecord.accounting_id == request_id))
        session.add(QualityAuditRecord(
            id=identity, request_id=request_id, attempt_id=attempt_id, related_attempt_id=related,
            routing_decision_id=routing, slot=slot, provider=anchor.provider, native_model=anchor.requested_model,
            method=method, created_at=datetime.now(UTC), payload=entry.model_dump(mode="json"),
        ))
    return identity


def load_quality(sessions: sessionmaker[Session], request_id: UUID) -> tuple[QualityAuditRecord, ...]:
    with get_db_session(sessions) as session:
        return tuple(session.scalars(select(QualityAuditRecord).where(QualityAuditRecord.request_id == request_id)
                                     .order_by(QualityAuditRecord.created_at, QualityAuditRecord.slot)))


def check_quality_schema(sessions: sessionmaker[Session]) -> None:
    with get_db_session(sessions) as session:
        session.execute(select(QualityAuditRecord).limit(0))
