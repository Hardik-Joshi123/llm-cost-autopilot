"""Append-only security event service and explicit bounded audit retention."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from typing import Annotated, Literal, TYPE_CHECKING
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import and_, delete, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.core.request_context import current_request
from llm_cost_router.database.security_models import SecurityEvent
from llm_cost_router.database.session import get_db_session
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.telemetry import observe as observe_operation, observed

if TYPE_CHECKING:
    from llm_cost_router.auth.identity import RequestPrincipal

logger = get_logger("auth.audit")


class Event(StrEnum):
    AUTHENTICATED = "authentication_accepted"
    AUTH_DENIED = "authentication_denied"
    AUTH_UNAVAILABLE = "authentication_unavailable"
    PERMISSION_DENIED = "permission_denied"
    OBJECT_DENIED = "object_access_denied"
    QUOTA_DENIED = "rate_limit_denied"
    QUOTA_UNAVAILABLE = "rate_limit_unavailable"
    REPLAY = "replay_access"
    KEY_ISSUED = "credential_issued"
    KEY_REVOKED = "credential_revoked"
    KEY_DISABLED = "credential_disabled"
    MEMBER_CHANGED = "membership_changed"
    PROJECT_ROLE_CHANGED = "project_role_changed"
    PROJECT_CREATED = "project_created"
    PROJECT_STATUS = "project_status_changed"
    ORGANIZATION_STATUS = "organization_status_changed"
    BOOTSTRAP = "organization_bootstrapped"
    BUDGET_CREATED = "budget_created"
    BUDGET_PERIOD = "budget_period_created"
    BUDGET_REVISED = "budget_capacity_changed"
    BUDGET_RECONCILED = "budget_reconciled"
    POLICY_REGISTERED = "policy_registered"
    POLICY_APPROVED = "policy_approved"
    POLICY_ACTIVATED = "policy_activated"
    POLICY_ROLLED_BACK = "policy_rolled_back"
    EXPERIMENT_REGISTERED = "experiment_registered"
    EXPERIMENT_STARTED = "experiment_started"
    EXPERIMENT_STOPPED = "experiment_stopped"
    WORKER_PAYLOAD_DENIED = "worker_payload_denied"
    WORKER_TENANT_DENIED = "worker_tenant_denied"
    WORKER_OWNERSHIP_DENIED = "worker_ownership_denied"
    WORKER_FINISHED = "worker_job_finished"
    KEY_READINESS = "key_rotation_readiness"
    KEY_RETIREMENT_DENIED = "key_retirement_denied"
    RETENTION = "audit_retention_executed"


Result = Literal["denied", "unavailable", "authorized", "completed"]
Actor = Literal["anonymous", "credential", "operator", "worker"]
MutationAudit = Callable[[Session, UUID], None]


def append(
    session: Session,
    event: Event,
    result: Result,
    *,
    actor: "RequestPrincipal | None" = None,
    kind: Actor = "anonymous",
    organization: UUID | None = None,
    project: UUID | None = None,
    target: UUID | None = None,
    request: UUID | None = None,
    job: UUID | None = None,
    count: int | None = None,
) -> UUID:
    if not isinstance(event, Event):
        raise ValueError("Unsupported security event.")
    context = current_request.get()
    digest = sha256(context.request_id.encode()).hexdigest() if context else None
    identity = uuid4()
    session.add(SecurityEvent(
        id=identity, version=1, at=datetime.now(UTC), event=event.value, result=result,
        actor_type="credential" if actor else kind,
        organization_id=actor.organization if actor else organization,
        project_id=project or (actor.project if actor else None),
        principal_id=actor.principal if actor else None, credential_id=actor.credential if actor else None,
        target_id=target, request_id=request, job_id=job, correlation_digest=digest, removed_count=count,
    ))
    return identity


class SecurityAudit:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    def check_schema(self) -> None:
        with get_db_session(self.sessions) as session:
            session.execute(select(SecurityEvent.id).limit(0))

    def observe(self, event: Event, result: Result, **identity) -> None:
        """A failed observational write keeps the original decision in force."""
        try:
            with observe_operation("security.audit"):
                with get_db_session(self.sessions) as session:
                    append(session, event, result, **identity)
        except SQLAlchemyError:
            logger.warning("Security audit projection unavailable", extra={"audit_event": event.value})

    def inspect(self, identity, actor: "RequestPrincipal", *, limit: int = 100,
                cursor: tuple[datetime, UUID] | None = None, event: Event | None = None) -> tuple[SecurityEvent, ...]:
        from llm_cost_router.auth.permissions import Permission

        if not 1 <= limit <= 200 or cursor and cursor[0].utcoffset() is None:
            raise ValueError("Invalid audit page.")
        with get_db_session(self.sessions) as session:
            verified = identity.current(session, actor, Permission.AUDIT_READ)
            query = select(SecurityEvent).where(SecurityEvent.organization_id == verified.organization)
            if verified.project is not None:
                query = query.where(SecurityEvent.project_id == verified.project)
            if cursor:
                now, last = cursor
                query = query.where(or_(SecurityEvent.at < now, and_(SecurityEvent.at == now, SecurityEvent.id < last)))
            if event:
                query = query.where(SecurityEvent.event == event.value)
            return tuple(session.scalars(query.order_by(SecurityEvent.at.desc(), SecurityEvent.id.desc()).limit(limit)))

    def inspect_system(self, *, limit: int = 100) -> tuple[SecurityEvent, ...]:
        """Operator-only inspection of unscoped events from a trusted process."""
        if not 1 <= limit <= 200:
            raise ValueError("Invalid audit page.")
        with get_db_session(self.sessions) as session:
            return tuple(session.scalars(select(SecurityEvent).where(SecurityEvent.organization_id.is_(None))
                                         .order_by(SecurityEvent.at.desc(), SecurityEvent.id.desc()).limit(limit)))


EXPIRABLE = frozenset({Event.AUTHENTICATED, Event.AUTH_DENIED, Event.QUOTA_DENIED, Event.REPLAY})


class RetentionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
    days: Annotated[int, Field(ge=1, le=3650)]
    batch: Annotated[int, Field(ge=1, le=1000)]
    events: Annotated[tuple[Event, ...], Field(min_length=1, max_length=4)]

    @model_validator(mode="after")
    def validate_events(self):
        if not set(self.events) <= EXPIRABLE or len(set(self.events)) != len(self.events):
            raise ValueError("Retention includes unavailable or duplicate event categories.")
        return self


@dataclass(frozen=True)
class RetentionResult:
    cutoff: datetime
    candidates: int
    more: bool
    removed: int


@observed("security.retention")
def retain(audit: SecurityAudit, policy: RetentionPolicy, before: datetime, *, execute: bool = False,
           clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> RetentionResult:
    """Trusted platform operator operation. Deletes only eligible audit events."""
    if before.utcoffset() is None or before > clock() - timedelta(days=policy.days):
        raise ValueError("Retention cutoff is too recent or lacks a time zone.")
    cutoff = before.astimezone(UTC)
    eligible = (SecurityEvent.at < cutoff, SecurityEvent.event.in_([e.value for e in policy.events]))
    with get_db_session(audit.sessions) as session:
        ids = tuple(session.scalars(select(SecurityEvent.id).where(*eligible)
                                    .order_by(SecurityEvent.at, SecurityEvent.id).limit(policy.batch + 1)))
        removed = 0
        if execute:
            deleted = session.scalars(delete(SecurityEvent).where(*eligible, SecurityEvent.id.in_(ids[:policy.batch]))
                                      .returning(SecurityEvent.id)).all()
            removed = len(deleted)
            append(session, Event.RETENTION, "completed", kind="operator", count=removed)
        return RetentionResult(cutoff, min(len(ids), policy.batch), len(ids) > policy.batch, removed)
