"""Durable platform credential verification and narrowly scoped identity administration."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from hmac import compare_digest
import re
from secrets import token_urlsafe
from typing import Literal
from uuid import UUID, uuid4

from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.auth.permissions import (
    ORG_ONLY, ROLES, AccessDenied, AuthenticationRequired, IdentityUnavailable, OwnedResourceUnavailable,
    Permission as P, ProjectAssignment, Role,
)
from llm_cost_router.database.identity_models import ApiCredential, Membership, Organization, Principal, Project, ProjectRole
from llm_cost_router.database.session import get_db_session
from llm_cost_router.auth.audit import Event, SecurityAudit, append
from llm_cost_router.observability.telemetry import observed

_TOKEN = re.compile(r"llm22_([0-9a-f]{32})_[A-Za-z0-9_-]{43}", re.ASCII)
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9 ._-]{0,79}", re.ASCII)
_DOMAIN = b"llm-cost-router/api-credential/sha256-v1\0"
_DUMMY = "0" * 64


def _name(value: str) -> str:
    if not _NAME.fullmatch(value) or "llm22_" in value:
        raise ValueError("Invalid identity display name.")
    return value


def project_scope(project: UUID) -> str:
    return "tenant-" + project.hex


def _digest(value: str) -> str:
    return sha256(_DOMAIN + value.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class RequestPrincipal:
    organization: UUID
    project: UUID | None
    principal: UUID
    credential: UUID
    membership: UUID
    organization_role: str
    project_role: str | None
    permissions: frozenset[P]
    restrictions: frozenset[P]
    authenticated_at: datetime

    def require(self, permission: P, *, project: bool = False) -> None:
        if permission not in self.permissions or project and self.project is None:
            raise AccessDenied()

    @property
    def scope(self) -> str:
        if self.project is None:
            raise AccessDenied()
        return project_scope(self.project)

    @property
    def replay_scope(self) -> str:
        if self.project is None:
            raise AccessDenied()
        return sha256(f"tenant-replay-v1/{self.organization}/{self.project}/{self.principal}".encode()).hexdigest()


@dataclass(frozen=True)
class IssuedCredential:
    id: UUID
    expires_at: datetime
    token: SecretStr = field(repr=False)


def lock_organization(session: Session, organization: UUID) -> None:
    # Serialize membership/credential changes with final admission using the
    # same database row on SQLite and PostgreSQL.
    if session.scalar(update(Organization).where(Organization.id == organization)
                      .values(active=Organization.active).returning(Organization.id)) is None:
        raise AuthenticationRequired()


def active_project(session: Session, organization: UUID, project: UUID) -> None:
    match = session.scalar(select(Project.id).join(Organization, Project.organization_id == Organization.id).where(
        Organization.id == organization, Organization.active.is_(True), Project.id == project, Project.active.is_(True),
    ))
    if match is None:
        raise AccessDenied()


class IdentityStore:
    def __init__(self, sessions: sessionmaker[Session], *, audit_enabled: bool | None = None) -> None:
        if audit_enabled is None:
            from llm_cost_router.settings import get_settings

            cfg = get_settings()
            audit_enabled = cfg.security_audit_enabled or cfg.is_production
        self.sessions = sessions
        self.audit_enabled = audit_enabled

    def _record(self, session: Session, event: Event, actor: RequestPrincipal, target: UUID,
                *, project: UUID | None = None) -> None:
        if self.audit_enabled:
            append(session, event, "completed", actor=actor, target=target, project=project)

    @contextmanager
    def _administration(self, actor: RequestPrincipal) -> Iterator[Session]:
        try:
            with get_db_session(self.sessions) as session:
                yield session
        except (AccessDenied, OwnedResourceUnavailable, AuthenticationRequired) as error:
            if self.audit_enabled:
                event = Event.OBJECT_DENIED if isinstance(error, OwnedResourceUnavailable) else Event.PERMISSION_DENIED
                SecurityAudit(self.sessions).observe(event, "denied", actor=actor)
            raise

    @staticmethod
    def _rights(session: Session, organization: UUID, principal: UUID, project: UUID | None) -> tuple[Membership, str | None, frozenset[P]]:
        matched = session.execute(select(Membership, Principal).join(Principal, Principal.id == Membership.principal_id)
            .join(Organization, Organization.id == Membership.organization_id).where(
                Membership.organization_id == organization, Membership.principal_id == principal, Membership.active.is_(True),
                Organization.active.is_(True), Principal.active.is_(True),
            )).one_or_none()
        if matched is None:
            raise AuthenticationRequired()
        member, identity = matched
        rights = ROLES.get(member.role, frozenset())
        project_role = None
        if project is not None:
            active_project(session, organization, project)
            assigned = session.scalar(select(ProjectRole).where(ProjectRole.organization_id == organization,
                                      ProjectRole.project_id == project, ProjectRole.principal_id == principal))
            if assigned is None and member.role not in ("owner", "administrator"):
                raise AccessDenied()
            if assigned is not None:
                if not assigned.active:
                    raise AccessDenied()
                project_role = assigned.role
                rights &= ROLES.get(assigned.role, frozenset())
            rights -= ORG_ONLY
        if identity.kind == "service":
            rights &= ROLES["service"]
        return member, project_role, rights

    def _context(self, session: Session, row: ApiCredential | None, selected: UUID | None, now: datetime) -> RequestPrincipal:
        if (row is None or not row.enabled or row.revoked_at is not None
                or (row.expires_at if row.expires_at.tzinfo is not None else row.expires_at.replace(tzinfo=UTC)) <= now
                or row.verifier_version != "sha256-v1"):
            raise AuthenticationRequired()
        if row.project_id is not None and selected is not None and selected != row.project_id:
            raise AccessDenied()
        project = row.project_id or selected
        member, project_role, rights = self._rights(session, row.organization_id, row.principal_id, project)
        try:
            restrictions = frozenset(P(p) for p in row.permissions)
        except (TypeError, ValueError):
            raise AuthenticationRequired() from None
        return RequestPrincipal(row.organization_id, project, row.principal_id, row.id, member.id, member.role,
                                project_role, rights & restrictions, restrictions, now)

    def authenticate(self, token: str, project: UUID | None = None) -> RequestPrincipal:
        match = _TOKEN.fullmatch(token) if len(token) == 82 else None
        if match is None:
            raise AuthenticationRequired()
        try:
            with get_db_session(self.sessions) as session:
                row = session.get(ApiCredential, UUID(hex=match[1]))
                verified = compare_digest(_digest(token), row.verifier if row is not None else _DUMMY)
                if not verified:
                    raise AuthenticationRequired()
                return self._context(session, row, project, datetime.now(UTC))
        except SQLAlchemyError:
            raise IdentityUnavailable() from None

    @observed("auth.revalidate")
    def current(self, session: Session, actor: RequestPrincipal, permission: P, *, fence: bool = False) -> RequestPrincipal:
        if fence:
            lock_organization(session, actor.organization)
        verified = self._context(session, session.get(ApiCredential, actor.credential), actor.project, datetime.now(UTC))
        if (verified.organization, verified.project, verified.principal, verified.membership) != (
            actor.organization, actor.project, actor.principal, actor.membership,
        ):
            raise AccessDenied()
        verified.require(permission)
        return verified

    def check(self, actor: RequestPrincipal, permission: P) -> RequestPrincipal:
        try:
            with get_db_session(self.sessions) as session:
                return self.current(session, actor, permission)
        except SQLAlchemyError:
            raise IdentityUnavailable() from None

    def bootstrap(self, organization: str, owner: str, *, key_hours: int = 24) -> tuple[UUID, UUID, IssuedCredential]:
        """Trusted database operator entry point. There is no HTTP bootstrap route."""
        now = datetime.now(UTC)
        org, principal = uuid4(), uuid4()
        with get_db_session(self.sessions) as session:
            session.add_all((Organization(id=org, name=_name(organization), active=True, created_at=now),
                             Principal(id=principal, name=_name(owner), kind="human", active=True, created_at=now)))
            session.flush()
            session.add(Membership(id=uuid4(), organization_id=org, principal_id=principal, role="owner", active=True, created_at=now))
            session.flush()
            credential = self._issue(session, org, principal, None, principal, "bootstrap", frozenset(P), key_hours)
            if self.audit_enabled:
                append(session, Event.BOOTSTRAP, "completed", kind="operator", organization=org, target=credential.id)
        return org, principal, credential

    @staticmethod
    def _issue(session: Session, organization: UUID, principal: UUID, project: UUID | None, creator: UUID,
               name: str, permissions: frozenset[P], hours: int) -> IssuedCredential:
        if not 1 <= hours <= 24 * 366 or not permissions or not all(isinstance(p, P) for p in permissions):
            raise ValueError("Credentials require explicit permissions and bounded expiry.")
        identity, now = uuid4(), datetime.now(UTC)
        token = f"llm22_{identity.hex}_{token_urlsafe(32)}"
        expires = now + timedelta(hours=hours)
        session.add(ApiCredential(id=identity, organization_id=organization, principal_id=principal,
                                  project_id=project, creator_id=creator, name=_name(name), verifier=_digest(token),
                                  verifier_version="sha256-v1", permissions=sorted(p.value for p in permissions),
                                  enabled=True, created_at=now, expires_at=expires))
        return IssuedCredential(identity, expires, SecretStr(token))

    def issue(self, actor: RequestPrincipal, principal: UUID, *, project: UUID | None, name: str,
              permissions: frozenset[P], hours: int = 24) -> IssuedCredential:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.KEY_CREATE, fence=True)
            if issuer.project is not None and issuer.project != project:
                raise AccessDenied()
            target, _, allowed = self._rights(session, issuer.organization, principal, project)
            if (principal != issuer.principal and target.role in ("administrator", "owner")
                    and (issuer.organization_role != "owner" or issuer.project is not None)):
                raise AccessDenied()
            if not permissions <= (allowed & issuer.permissions):
                raise AccessDenied()
            issued = self._issue(session, issuer.organization, principal, project, issuer.principal, name, permissions, hours)
            self._record(session, Event.KEY_ISSUED, issuer, issued.id, project=project)
            return issued

    def credentials(self, actor: RequestPrincipal, *, limit: int = 50) -> tuple[dict[str, object], ...]:
        if not 1 <= limit <= 200:
            raise ValueError("Bounded credential inspection is required.")
        with get_db_session(self.sessions) as session:
            issuer = self.current(session, actor, P.KEY_READ)
            query = select(ApiCredential).where(ApiCredential.organization_id == issuer.organization)
            if issuer.project:
                query = query.where(ApiCredential.project_id == issuer.project)
            return tuple({"id": row.id, "principal": row.principal_id, "project": row.project_id, "name": row.name,
                          "enabled": row.enabled, "expires": row.expires_at, "revoked": row.revoked_at}
                         for row in session.scalars(query.order_by(ApiCredential.created_at, ApiCredential.id).limit(limit)))

    def provision_audit_reader(self, actor: RequestPrincipal, *, project: UUID | None = None,
                               hours: int = 24) -> IssuedCredential:
        """Local operator entry point for owners whose credentials predate audit:read."""
        with self._administration(actor) as session:
            owner = self.current(session, actor, P.KEY_CREATE, fence=True)
            if not self.audit_enabled or owner.project is not None or owner.organization_role != "owner":
                raise AccessDenied()
            _, _, permissions = self._rights(session, owner.organization, owner.principal, project)
            if P.AUDIT_READ not in permissions:
                raise AccessDenied()
            issued = self._issue(session, owner.organization, owner.principal, project, owner.principal,
                                 "audit reader", frozenset({P.AUDIT_READ}), hours)
            self._record(session, Event.KEY_ISSUED, owner, issued.id, project=project)
            return issued

    def credential_status(self, actor: RequestPrincipal, identity: UUID, *, revoke: bool = True) -> None:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.KEY_REVOKE, fence=True)
            query = select(ApiCredential).where(ApiCredential.organization_id == issuer.organization, ApiCredential.id == identity)
            if issuer.project:
                query = query.where(ApiCredential.project_id == issuer.project)
            row = session.scalar(query)
            if row is None:
                raise OwnedResourceUnavailable()
            target = session.scalar(select(Membership.role).where(Membership.organization_id == row.organization_id,
                                                                  Membership.principal_id == row.principal_id))
            if target in ("administrator", "owner") and issuer.organization_role != "owner" and issuer.principal != row.principal_id:
                raise AccessDenied()
            changed = row.enabled or revoke and row.revoked_at is None
            row.enabled = False
            if revoke and row.revoked_at is None:
                row.revoked_at = datetime.now(UTC)
            if changed:
                self._record(session, Event.KEY_REVOKED if revoke else Event.KEY_DISABLED, issuer, identity, project=row.project_id)

    def add_project(self, actor: RequestPrincipal, name: str) -> UUID:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.PROJECT_MANAGE, fence=True)
            identity = uuid4()
            session.add(Project(id=identity, organization_id=issuer.organization, name=_name(name), active=True, created_at=datetime.now(UTC)))
            self._record(session, Event.PROJECT_CREATED, issuer, identity, project=identity)
            return identity

    def project_status(self, actor: RequestPrincipal, project: UUID, *, active: bool) -> None:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.PROJECT_MANAGE, fence=True)
            row = session.scalar(select(Project).where(Project.id == project, Project.organization_id == issuer.organization))
            if row is None:
                raise OwnedResourceUnavailable()
            if row.active != active:
                row.active = active
                self._record(session, Event.PROJECT_STATUS, issuer, project, project=project)

    def suspend_organization(self, actor: RequestPrincipal) -> None:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.ORGANIZATION, fence=True)
            row = session.get(Organization, issuer.organization)
            assert row is not None
            if row.active:
                row.active = False
                self._record(session, Event.ORGANIZATION_STATUS, issuer, row.id)

    def add_principal(self, actor: RequestPrincipal, name: str, *, kind: Literal["human", "service"], role: Role) -> UUID:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.MEMBER_MANAGE, fence=True)
            self._grant(issuer, role, kind)
            principal, now = uuid4(), datetime.now(UTC)
            session.add(Principal(id=principal, name=_name(name), kind=kind, active=True, created_at=now))
            session.flush()
            session.add(Membership(id=uuid4(), organization_id=issuer.organization, principal_id=principal,
                                   role=role, active=True, created_at=now))
            self._record(session, Event.MEMBER_CHANGED, issuer, principal)
            return principal

    @staticmethod
    def _grant(issuer: RequestPrincipal, role: str, kind: str) -> None:
        if (role not in ROLES or kind not in ("human", "service") or kind == "service" and role != "service"
                or role in ("owner", "administrator") and issuer.organization_role != "owner"
                or not ROLES[role] <= issuer.permissions):
            raise AccessDenied()

    def membership(self, actor: RequestPrincipal, principal: UUID, *, role: Role, active: bool) -> None:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.MEMBER_MANAGE, fence=True)
            row = session.scalar(select(Membership).where(Membership.organization_id == issuer.organization,
                                                         Membership.principal_id == principal))
            target = session.get(Principal, principal)
            if row is None or target is None:
                raise OwnedResourceUnavailable()
            if row.role in ("owner", "administrator") and issuer.organization_role != "owner":
                raise AccessDenied()
            self._grant(issuer, role, target.kind)
            if row.role == "owner" and row.active and (role != "owner" or not active):
                other = session.scalar(select(Membership.id).join(Principal, Principal.id == Membership.principal_id).where(
                    Membership.organization_id == issuer.organization, Membership.role == "owner", Membership.id != row.id,
                    Membership.active.is_(True), Principal.active.is_(True),
                ).limit(1))
                if other is None:
                    raise AccessDenied()
            if (row.role, row.active) != (role, active):
                row.role, row.active = role, active
                self._record(session, Event.MEMBER_CHANGED, issuer, principal)

    def assign_project(self, actor: RequestPrincipal, principal: UUID, project: UUID, *,
                       role: ProjectAssignment, active: bool = True) -> None:
        with self._administration(actor) as session:
            issuer = self.current(session, actor, P.PROJECT_MANAGE, fence=True)
            active_project(session, issuer.organization, project)
            target = session.get(Principal, principal)
            member = session.scalar(select(Membership).where(Membership.organization_id == issuer.organization,
                                                             Membership.principal_id == principal, Membership.active.is_(True)))
            if target is None or member is None:
                raise OwnedResourceUnavailable()
            if role == "owner" or (member.role in ("owner", "administrator") and issuer.organization_role != "owner"):
                raise AccessDenied()
            self._grant(issuer, role, target.kind)
            row = session.get(ProjectRole, (project, principal))
            if row is None:
                session.add(ProjectRole(organization_id=issuer.organization, project_id=project, principal_id=principal,
                                        role=role, active=active, created_at=datetime.now(UTC)))
            elif (row.role, row.active) == (role, active):
                return
            else:
                row.role, row.active = role, active
            self._record(session, Event.PROJECT_ROLE_CHANGED, issuer, principal, project=project)
