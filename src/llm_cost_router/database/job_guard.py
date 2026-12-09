"""Ownership guard used inside the actual provider preparation/dispatch transactions."""

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid5

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.idempotency_models import LogicalStep


@dataclass(frozen=True)
class ClaimToken:
    job: UUID
    owner: UUID
    guarded: bool = False


active_claim: ContextVar[ClaimToken | None] = ContextVar("background_verification_claim", default=None)


def verify_owner(
    session: Session, request: UUID, purpose: str, predecessor: UUID | None, *, preparing: bool,
    attempt_id: UUID | None = None,
) -> None:
    claim = active_claim.get()
    if claim is None:
        return
    from llm_cost_router.cost.ledger import LedgerConflict

    answer = session.execute(update(BackgroundJob).where(
        BackgroundJob.id == claim.job, BackgroundJob.request_id == request, BackgroundJob.token == claim.owner,
        BackgroundJob.state == "running", BackgroundJob.lease_until > datetime.now(UTC),
    ).values(publication_attempts=BackgroundJob.publication_attempts).returning(BackgroundJob.answer_attempt_id)).scalar_one_or_none()
    if answer is None or purpose not in ("reference", "judge"):
        raise LedgerConflict("Verification job no longer owns dispatch authority.")
    if preparing:
        if session.scalar(select(ProviderCall.id).where(ProviderCall.request_id == request, ProviderCall.purpose == purpose)) is not None:
            raise LedgerConflict("A provider step already exists for this verification job.")
    if purpose == "judge":
        reference = session.scalar(select(ProviderCall).where(ProviderCall.request_id == request, ProviderCall.purpose == "reference"))
        if reference is not None:
            if reference.status != "completed":
                raise LedgerConflict("The reference operation did not complete.")
            answer = reference.id
    if predecessor != answer:
        raise LedgerConflict("Verification is linked to the wrong answer or reference.")
    if claim.guarded and not preparing:
        step = session.get(LogicalStep, uuid5(claim.job, purpose))
        if step is None or step.attempt_id != attempt_id or step.owner != claim.owner:
            raise LedgerConflict("Dispatch is not authorized by the durable logical step.")


def add_logical_step(session: Session, request: UUID, purpose: str, attempt: UUID) -> None:
    claim = active_claim.get()
    if claim is not None and claim.guarded:
        session.flush()
        session.add(LogicalStep(id=uuid5(claim.job, purpose), job_id=claim.job, request_id=request,
                                purpose=purpose, attempt_id=attempt, owner=claim.owner))
