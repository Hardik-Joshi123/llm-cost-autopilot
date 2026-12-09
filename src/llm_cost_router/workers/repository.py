"""Atomic durable scheduling, publication bookkeeping and irreversible claims."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID, uuid4

from sqlalchemy import select, update

from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger, lock_request
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.job_guard import ClaimToken
from llm_cost_router.database.idempotency_models import JobCheckpoint, LogicalStep
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall
from llm_cost_router.database.session import get_db_session
from llm_cost_router.verification.selective import VerificationDecision
from llm_cost_router.observability.telemetry import observed

QUEUE_STATES = ("pending", "published")
MAX_PUBLICATION_ATTEMPTS = 12


@dataclass(frozen=True)
class ClaimedJob:
    token: ClaimToken
    request_id: UUID
    answer_id: UUID
    policy_id: str
    fingerprint: str
    execution_seconds: float
    payload: bytes | None = field(repr=False)


class Jobs:
    def __init__(self, ledger: ProviderCallLedger, *, guarded: bool = False,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.ledger = ledger
        self.clock = clock
        self.guarded = guarded

    def _scope(self):
        ownership = select(RequestOwner.request_id).where(RequestOwner.request_id == BackgroundJob.request_id)
        authority = self.ledger.tenant
        if authority is None:
            return ~ownership.exists()
        if authority.actor:
            actor = authority.actor
            return ownership.where(RequestOwner.organization_id == actor.organization, RequestOwner.project_id == actor.project,
                                   RequestOwner.principal_id == actor.principal).exists()
        return (BackgroundJob.id == authority.worker_job) & ownership.where(RequestOwner.request_id == authority.worker_request,
                               RequestOwner.organization_id == authority.worker_org,
                               RequestOwner.project_id == authority.worker_project).exists()

    @observed("worker.schedule", lambda _: "scheduled")
    def schedule(
        self, identity: UUID, request: UUID, answer: UUID, legacy_row: int | None, *, policy_id: str,
        fingerprint: str, payload: bytes, queue_seconds: int, execution_seconds: float,
    ) -> None:
        now = self.clock()
        if not 30 <= queue_seconds <= 3600 or not 0 < execution_seconds <= 600 or not payload or len(payload) > 90112:
            raise ValueError("Invalid durable verification bounds.")
        with get_db_session(self.ledger.sessions) as session:
            self.ledger.require_owner(session, request, execution=True)
            lock_request(session, request)
            attempt = session.get(ProviderCall, answer)
            if (attempt is None or attempt.request_id != request or attempt.purpose not in ("original", "retry", "fallback")
                    or attempt.status != "completed" or (attempt.evidence or {}).get("outcome") != "completed"):
                raise LedgerConflict("Durable verification requires the actual completed answer attempt.")
            changed = session.execute(update(AccountingRequest).where(
                AccountingRequest.id == request, AccountingRequest.foreground_closed.is_(False),
            ).values(foreground_closed=True, verification="scheduled", legacy_row_id=legacy_row).returning(AccountingRequest.id))
            if changed.scalar_one_or_none() is None:
                raise LedgerConflict("The request already resolved its scheduling boundary.")
            session.add(BackgroundJob(id=identity, request_id=request, answer_attempt_id=answer, state="pending",
                                      policy_id=policy_id, policy_fingerprint=fingerprint, payload=payload,
                                      created_at=now, expires_at=now + timedelta(seconds=queue_seconds),
                                      execution_seconds=execution_seconds))

    def reject(self, request: UUID, legacy_row: int | None) -> None:
        with get_db_session(self.ledger.sessions) as session:
            self.ledger.require_owner(session, request)
            changed = session.execute(update(AccountingRequest).where(
                AccountingRequest.id == request, AccountingRequest.foreground_closed.is_(False),
            ).values(foreground_closed=True, verification="failed", legacy_row_id=legacy_row).returning(AccountingRequest.id))
            if changed.scalar_one_or_none() is None:
                raise LedgerConflict("The request already resolved its scheduling boundary.")

    def publishing(self, identity: UUID) -> bool:
        with get_db_session(self.ledger.sessions) as session:
            return session.execute(update(BackgroundJob).where(
                BackgroundJob.id == identity, self._scope(), BackgroundJob.state.in_(QUEUE_STATES),
                BackgroundJob.expires_at > self.clock(), BackgroundJob.publication_attempts < MAX_PUBLICATION_ATTEMPTS,
            ).values(publication_attempts=BackgroundJob.publication_attempts + 1).returning(BackgroundJob.id)).scalar_one_or_none() is not None

    def published(self, identity: UUID) -> None:
        with get_db_session(self.ledger.sessions) as session:
            session.execute(update(BackgroundJob).where(BackgroundJob.id == identity, self._scope(), BackgroundJob.state == "pending")
                            .values(state="published", published_at=self.clock(), reason=None))

    def publication_failed(self, identity: UUID) -> None:
        with get_db_session(self.ledger.sessions) as session:
            session.execute(update(BackgroundJob).where(BackgroundJob.id == identity, self._scope(), BackgroundJob.state == "pending")
                            .values(reason="publication_unconfirmed"))

    def pending(self, limit: int = 20, *, include_published: bool = False) -> tuple[UUID, ...]:
        states = QUEUE_STATES if include_published else ("pending",)
        with get_db_session(self.ledger.sessions) as session:
            return tuple(session.scalars(select(BackgroundJob.id).where(
                self._scope(), BackgroundJob.state.in_(states), BackgroundJob.expires_at > self.clock(),
                BackgroundJob.publication_attempts < MAX_PUBLICATION_ATTEMPTS,
            ).order_by(BackgroundJob.created_at).limit(min(max(limit, 1), 100))))

    @observed("worker.claim", lambda value: "claimed" if value else "suppressed")
    def claim(self, identity: UUID) -> ClaimedJob | None:
        if self.ledger.tenant is not None and self.ledger.tenant.actor is not None:
            return None
        now = self.clock()
        token = ClaimToken(identity, uuid4(), self.guarded)
        with get_db_session(self.ledger.sessions) as session:
            # Claim with one conditional UPDATE, then change verification in
            # the same commit. Queue expiration is distinct from worker time.
            row = session.execute(update(BackgroundJob).where(
                BackgroundJob.id == identity, self._scope(), BackgroundJob.state.in_(QUEUE_STATES), BackgroundJob.expires_at > now,
            ).values(state="running", token=token.owner, claimed_at=now, reason=None, lease_until=now + timedelta(seconds=630))
                .returning(BackgroundJob)).scalar_one_or_none()
            if row is None:
                return None
            # The execution and cleanup grace are finite even if delivery is repeated.
            row.lease_until = now + timedelta(seconds=row.execution_seconds + 30)
            self._verification(session, row.request_id, "scheduled", "running")
            return ClaimedJob(token, row.request_id, row.answer_attempt_id, row.policy_id, row.policy_fingerprint,
                              row.execution_seconds, row.payload)

    def recover_unstarted(self, identity: UUID) -> bool:
        """Fence an expired pre-preparation owner once, without resetting queue age."""
        if not self.guarded:
            return False
        now = self.clock()
        with get_db_session(self.ledger.sessions) as session:
            row = session.execute(update(BackgroundJob).where(
                BackgroundJob.id == identity, self._scope(), BackgroundJob.state == "running", BackgroundJob.lease_until <= now,
                BackgroundJob.expires_at > now, BackgroundJob.payload.is_not(None),
            ).values(publication_attempts=BackgroundJob.publication_attempts).returning(BackgroundJob)).scalar_one_or_none()
            if row is None or row.publication_attempts >= MAX_PUBLICATION_ATTEMPTS or session.get(JobCheckpoint, identity):
                return False
            if session.scalar(select(ProviderCall.id).where(
                ProviderCall.request_id == row.request_id, ProviderCall.purpose.in_(("reference", "judge", "verification")),
            ).limit(1)) is not None:
                return False
            expiry = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=UTC)
            row.execution_seconds = min(row.execution_seconds, (expiry - now).total_seconds())
            row.state, row.reason = "pending", "fenced_unstarted_recovery"
            row.token = row.lease_until = None
            session.add(JobCheckpoint(job_id=identity, resumed=True))
            self._verification(session, row.request_id, "running", "scheduled")
            return True

    def checkpoint(self, job: ClaimedJob, reason: str, result: VerificationDecision) -> bool:
        if (result.accounting_id, result.foreground_attempt, result.fingerprint) != (job.request_id, job.answer_id, job.fingerprint):
            raise LedgerConflict("Verification result belongs to a different job.")
        raw = result.model_dump_json()
        from llm_cost_router.evaluation.judge import _check_payload
        if len(raw.encode()) > 65536:
            raise LedgerConflict("Verification checkpoint exceeds its size limit.")
        _check_payload(raw)
        digest = sha256(raw.encode()).hexdigest()
        now = self.clock()
        with get_db_session(self.ledger.sessions) as session:
            owned = session.execute(update(BackgroundJob).where(
                BackgroundJob.id == job.token.job, self._scope(), BackgroundJob.state == "running", BackgroundJob.token == job.token.owner,
                BackgroundJob.lease_until > now,
            ).values(publication_attempts=BackgroundJob.publication_attempts).returning(BackgroundJob.id)).scalar_one_or_none()
            saved = session.scalar(select(JobCheckpoint).join(BackgroundJob, BackgroundJob.id == JobCheckpoint.job_id)
                                   .where(JobCheckpoint.job_id == job.token.job, self._scope()))
            if saved is not None and saved.digest is not None:
                if (saved.digest, saved.owner, saved.reason) != (digest, job.token.owner, reason):
                    raise LedgerConflict("Conflicting verification checkpoint.")
                return True
            if owned is None:
                return False
            if saved is None:
                saved = JobCheckpoint(job_id=job.token.job)
                session.add(saved)
            saved.owner, saved.digest, saved.reason = job.token.owner, digest, reason
            saved.result = result.model_dump(mode="json")
            return True

    @staticmethod
    def _valid_checkpoint(row: BackgroundJob, saved: JobCheckpoint | None) -> bool:
        if saved is None or saved.owner != row.token or saved.result is None:
            return False
        try:
            decision = VerificationDecision.model_validate(saved.result)
            return (
                (decision.accounting_id, decision.foreground_attempt, decision.fingerprint)
                == (row.request_id, row.answer_attempt_id, row.policy_fingerprint)
                and decision.status in ("completed", "failed", "cancelled")
                and sha256(decision.model_dump_json().encode()).hexdigest() == saved.digest
            )
        except ValueError:
            return False

    @staticmethod
    def _verification(session, request: UUID, old: str, new: str) -> None:
        changed = session.execute(update(AccountingRequest).where(
            AccountingRequest.id == request, AccountingRequest.verification == old, AccountingRequest.foreground_closed.is_(True),
        ).values(verification=new).returning(AccountingRequest.id)).scalar_one_or_none()
        if changed is None:
            raise LedgerConflict("Background request verification state changed.")

    @observed("worker.finalize", lambda value: "accepted" if value else "stale")
    def finish(self, job: ClaimedJob, *, reason: str, result: VerificationDecision | None = None) -> bool:
        state = "completed" if result is not None and result.status == "completed" else "failed"
        if result is not None:
            if (result.accounting_id, result.foreground_attempt, result.fingerprint) != (job.request_id, job.answer_id, job.fingerprint):
                raise LedgerConflict("Verification result belongs to a different job.")
            from llm_cost_router.evaluation.judge import JudgeStop, _check_payload
            try:
                encoded = result.model_dump_json()
                if len(encoded.encode()) > 65536:
                    raise ValueError("Audit exceeds its size limit.")
                _check_payload(encoded)
            except (JudgeStop, ValueError):
                state, reason, result = "failed", "unsafe_result", None
        now = self.clock()
        if self.guarded and result is not None and not self.checkpoint(job, reason, result):
            return False
        with get_db_session(self.ledger.sessions) as session:
            authority = update(BackgroundJob).where(
                BackgroundJob.id == job.token.job, self._scope(), BackgroundJob.state == "running", BackgroundJob.token == job.token.owner,
                BackgroundJob.lease_until > now,
            )
            row = session.execute(authority.values(publication_attempts=BackgroundJob.publication_attempts)
                                  .returning(BackgroundJob)).scalar_one_or_none()
            if row is None:
                if self.guarded and result is not None:
                    terminal = session.scalar(select(BackgroundJob).where(BackgroundJob.id == job.token.job, self._scope()))
                    return terminal is not None and terminal.state in ("completed", "failed") and terminal.result == result.model_dump(mode="json")
                return False
            unresolved = session.scalar(select(ProviderCall.id).where(
                ProviderCall.request_id == job.request_id, ProviderCall.purpose.in_(("reference", "judge")),
                ProviderCall.status == "dispatched",
            ).limit(1))
            if unresolved is not None:
                state, reason = "reconciliation_required", "unsettled_provider_dispatch"
            if reason == "key_version_unavailable":
                state = "reconciliation_required"
            row.state, row.reason, row.completed_at = state, reason, now
            row.token = row.lease_until = None
            if reason != "key_version_unavailable":
                row.payload = None
            row.result = result.model_dump(mode="json") if result is not None else None
            self._verification(session, job.request_id, "running", "completed" if state == "completed" else "failed")
            return True

    def status(self, identity: UUID) -> dict[str, object] | None:
        with get_db_session(self.ledger.sessions) as session:
            row = session.scalar(select(BackgroundJob).where(BackgroundJob.id == identity, self._scope()))
            if row is None:
                return None
            result = {key: getattr(row, key) for key in (
                "id", "request_id", "answer_attempt_id", "state", "reason", "policy_id", "policy_fingerprint",
                "created_at", "published_at", "claimed_at", "expires_at", "completed_at", "publication_attempts", "result",
            )}
            if self.guarded:
                steps = session.execute(select(LogicalStep, ProviderCall).join(
                    ProviderCall, LogicalStep.attempt_id == ProviderCall.id,
                ).where(LogicalStep.job_id == identity).order_by(ProviderCall.sequence)).all()
                result["steps"] = [{"id": step.id, "purpose": step.purpose, "attempt_id": step.attempt_id,
                                    "provider": call.provider, "model": call.requested_model, "predecessor": call.predecessor_id,
                                    "state": call.status} for step, call in steps]
            return result

    def reap(self, limit: int = 20) -> dict[str, int]:
        """Observed expiration never automatically reauthorizes a provider call."""
        now = self.clock()
        counts: dict[str, int] = {}
        with get_db_session(self.ledger.sessions) as session:
            due = ((BackgroundJob.state.in_(QUEUE_STATES) & (BackgroundJob.expires_at <= now))
                   | ((BackgroundJob.state == "running") & (BackgroundJob.lease_until <= now)))
            ids = list(session.scalars(select(BackgroundJob.id).where(due, self._scope()).order_by(BackgroundJob.created_at)
                                       .limit(min(max(limit, 1), 100))))
            for identity in ids:
                row = session.execute(update(BackgroundJob).where(BackgroundJob.id == identity, due, self._scope())
                                      .values(publication_attempts=BackgroundJob.publication_attempts)
                                      .returning(BackgroundJob)).scalar_one_or_none()
                if row is None:
                    continue
                old = "running" if row.state == "running" else "scheduled"
                saved = session.get(JobCheckpoint, identity) if self.guarded else None
                unresolved = session.scalar(select(ProviderCall.id).where(
                    ProviderCall.request_id == row.request_id, ProviderCall.purpose.in_(("reference", "judge")),
                    ProviderCall.status.in_(("prepared", "dispatched")),
                ).limit(1)) if saved and saved.result else None
                dispatched = session.scalar(select(ProviderCall.id).where(
                    ProviderCall.request_id == row.request_id, ProviderCall.purpose.in_(("reference", "judge")),
                    ProviderCall.dispatched_at.is_not(None),
                ).limit(1))
                prepared = session.scalar(select(ProviderCall.id).where(
                    ProviderCall.request_id == row.request_id, ProviderCall.purpose.in_(("reference", "judge")),
                ).limit(1))
                if old == "running" and saved and saved.result and self._valid_checkpoint(row, saved) and unresolved is None:
                    row.result = saved.result
                    row.state = "completed" if saved.result.get("status") == "completed" else "failed"
                    row.reason = saved.reason
                elif old == "scheduled":
                    row.state = "expired"
                    row.reason = "queue_expired"
                else:
                    row.state = "reconciliation_required" if dispatched else "interrupted"
                    row.reason = ("dispatch_evidence_present" if dispatched else "prepared_only" if prepared else "no_preparation")
                row.token = row.lease_until = row.payload = None
                row.completed_at = now
                self._verification(session, row.request_id, old, "completed" if row.state == "completed" else "failed")
                counts[row.state] = counts.get(row.state, 0) + 1
        return counts
