"""Private original-attempt decision persistence within the ledger transaction."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall, RoutingDecisionRecord
from llm_cost_router.database.session import get_db_session
from llm_cost_router.router.decision import RoutingDecision

MAX_SNAPSHOT_BYTES = 262_144


def persist_decision(
    session: Session, accounting_id: UUID, attempt_id: UUID, decision: RoutingDecision,
) -> None:
    parent = session.get(AccountingRequest, accounting_id)
    attempt = session.get(ProviderCall, attempt_id)
    target = decision.execution_target
    if (
        parent is None or attempt is None or target is None or attempt.request_id != accounting_id
        or attempt.purpose != "original" or attempt.status != "prepared"
        or (parent.request_id, parent.trace_id) != (decision.request_id, decision.trace_id)
        or (attempt.provider, attempt.requested_model) != (target.identity.provider, target.identity.native_model)
    ):
        raise LedgerConflict("Routing decision does not match the original attempt.")
    try:
        bound = decision.bind(accounting_id, attempt_id)
        if len(bound.model_dump_json().encode("utf-8")) > MAX_SNAPSHOT_BYTES:
            raise ValueError("Decision snapshot exceeds its size limit.")
    except ValueError:
        raise LedgerConflict("Routing decision evidence is invalid.") from None
    session.add(RoutingDecisionRecord(
        id=bound.id, accounting_id=accounting_id, attempt_id=attempt_id, at=bound.at, mode=bound.mode,
        fingerprint=bound.ranking.fingerprint if bound.ranking else None, payload=bound.model_dump(mode="json"),
    ))


def load_decision(sessions: sessionmaker[Session], accounting_id: UUID) -> RoutingDecision | None:
    """Internal lookup by server accounting identity."""
    with get_db_session(sessions) as session:
        row = session.scalar(select(RoutingDecisionRecord).where(RoutingDecisionRecord.accounting_id == accounting_id))
        return RoutingDecision.model_validate(row.payload) if row is not None else None
