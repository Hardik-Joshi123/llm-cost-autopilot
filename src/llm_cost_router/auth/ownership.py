"""Request and reservation ownership checks shared by gateway and workers."""

from dataclasses import dataclass
from sqlite3 import OperationalError as SQLiteOperationalError
from uuid import UUID

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from llm_cost_router.auth.identity import IdentityStore, RequestPrincipal, active_project, lock_organization, project_scope
from llm_cost_router.auth.permissions import AccessDenied, OwnedResourceUnavailable, Permission
from llm_cost_router.database.identity_models import RequestOwner


@dataclass(frozen=True)
class LedgerAuthority:
    """User authority is request-local. Worker authority is limited to one durable request."""

    identity: IdentityStore
    actor: RequestPrincipal | None = None
    worker_job: UUID | None = None
    worker_request: UUID | None = None
    worker_org: UUID | None = None
    worker_project: UUID | None = None

    @property
    def scope(self) -> str:
        if self.actor is not None:
            return self.actor.scope
        if self.worker_project is None:
            raise AccessDenied()
        return project_scope(self.worker_project)

    def record(self, session: Session, request: UUID) -> None:
        if self.actor is None or self.actor.project is None:
            raise AccessDenied()
        actor = self.identity.current(session, self.actor, Permission.INFERENCE, fence=True)
        session.add(RequestOwner(request_id=request, organization_id=actor.organization, project_id=self.actor.project,
                                 principal_id=actor.principal, credential_id=actor.credential))

    def check(self, session: Session, row: RequestOwner, *, execution: bool) -> None:
        if self.actor is not None:
            if (row.organization_id, row.project_id, row.principal_id) != (
                self.actor.organization, self.actor.project, self.actor.principal,
            ):
                raise OwnedResourceUnavailable()
            if execution:
                if row.credential_id != self.actor.credential:
                    raise AccessDenied()
                self.identity.current(session, self.actor, Permission.INFERENCE, fence=True)
        else:
            if (row.request_id, row.organization_id, row.project_id) != (self.worker_request, self.worker_org, self.worker_project):
                raise OwnedResourceUnavailable()
            if execution:
                lock_organization(session, row.organization_id)
                active_project(session, row.organization_id, row.project_id)


def _find_owner(session: Session, request: UUID, *, legacy: bool) -> RequestOwner | None:
    try:
        return session.get(RequestOwner, request)
    except OperationalError as error:
        # An older disposable SQLite migration can only contain unowned rows.
        # Revision 012 refuses to remove its schema once ownership data exists.
        if (legacy and isinstance(error.orig, SQLiteOperationalError)
                and str(error.orig) == f"no such table: {RequestOwner.__tablename__}"):
            return None
        raise


def require_request(session: Session, request: UUID, authority: LedgerAuthority | None, *, execution: bool = False) -> None:
    row = _find_owner(session, request, legacy=authority is None)
    if row is None:
        if authority is not None:
            raise OwnedResourceUnavailable()
        return
    if authority is None:
        raise AccessDenied()
    authority.check(session, row, execution=execution)


def require_project_scope(session: Session, request: UUID, scope: str) -> None:
    tenant_scope = is_project_scope(scope)
    row = _find_owner(session, request, legacy=not tenant_scope)
    if row is not None:
        if project_scope(row.project_id) != scope:
            raise AccessDenied()
    elif tenant_scope:
        raise AccessDenied()


def is_project_scope(scope: str) -> bool:
    if not scope.startswith("tenant-") or len(scope) != 39:
        return False
    try:
        return project_scope(UUID(hex=scope[7:])) == scope
    except ValueError:
        return False
