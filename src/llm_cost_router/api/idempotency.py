"""Scoped unary replay with one accounting request and no automatic key reuse."""

import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hmac
import json
import re
from uuid import UUID, uuid4

from anyio import CancelScope
from cryptography.fernet import Fernet, InvalidToken
from fastapi import Request
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from llm_cost_router.api.schemas import CompletionRequest, CompletionResponse
from llm_cost_router.observability.telemetry import correlate, observe
from llm_cost_router.auth.permissions import Permission
from llm_cost_router.auth.audit import Event
from llm_cost_router.auth.secrets import PayloadEncryption
from llm_cost_router.core.exceptions import ApplicationError
from llm_cost_router.cost.ledger import ProviderCallLedger, lock_request
from llm_cost_router.database.idempotency_models import ReplayAuthority, RequestReplay
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.ledger_models import AccountingRequest, ProviderCall
from llm_cost_router.database.session import get_db_session

_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._~-]{0,127}\Z")
_MAX_BODY = 256 * 1024
_HEADERS = frozenset(("x-quality-status", "x-quality-recovery", "x-original-model", "x-accounting-id"))
_VERSION = "completion-json-v1"


class IdempotencyError(ApplicationError):
    http_status = 409
    error_code = "IDEMPOTENCY_CONFLICT"
    default_client_detail = "The idempotent operation cannot be replayed."


class IdempotencyBadRequest(IdempotencyError):
    http_status = 400
    default_client_detail = "The idempotency key or request mode is unsupported."


class IdempotencyUnavailable(IdempotencyError):
    http_status = 503
    error_code = "IDEMPOTENCY_UNAVAILABLE"
    default_client_detail = "Idempotent execution is currently unavailable."


@dataclass(frozen=True)
class Claim:
    id: UUID
    owner: UUID
    request_id: UUID
    scope: str
    fingerprint: str

    def binding(self) -> list[str]:
        return [str(self.id), str(self.request_id), self.scope, self.fingerprint, _VERSION]


@dataclass(frozen=True)
class Replay:
    claim: Claim
    ciphertext: bytes


class RequestIdempotency:
    def __init__(self, ledger: ProviderCallLedger, key: SecretStr | None, mode: str, scope: str | None, retention_seconds: int,
                 *, clock: Callable[[], datetime] = lambda: datetime.now(UTC), encryption: PayloadEncryption | None = None):
        try:
            if key is None or mode not in ("trusted_scope", "isolated") or mode == "isolated" and (scope is None or not _KEY.fullmatch(scope)):
                raise ValueError
            encoded = key.get_secret_value().encode("ascii")
            self.cipher = encryption or Fernet(encoded)
            self.mac_key = hmac.digest(base64.urlsafe_b64decode(encoded), b"request-idempotency-v1", "sha256")
        except (ValueError, UnicodeError):
            raise ValueError("Invalid request idempotency key or scope configuration.") from None
        self.ledger, self.mode, self.isolation, self.retention_seconds, self.clock = ledger, mode, scope, retention_seconds, clock

    def digest(self, purpose: str, value: str) -> str:
        return hmac.digest(self.mac_key, (purpose + "\x00" + value).encode("utf-8"), "sha256").hex()

    def fingerprint(self, body: CompletionRequest) -> str:
        semantic = json.dumps(body.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return self.digest(_VERSION, semantic)

    def verify_key(self) -> None:
        signature = self.digest("authority", _VERSION)
        try:
            with get_db_session(self.ledger.sessions) as session:
                if session.get(ReplayAuthority, _VERSION) is None:
                    session.add(ReplayAuthority(id=_VERSION, key_fingerprint=signature))
        except IntegrityError:
            pass
        with get_db_session(self.ledger.sessions) as session:
            configured = session.get(ReplayAuthority, _VERSION)
            if configured is None or not hmac.compare_digest(configured.key_fingerprint, signature):
                raise IdempotencyUnavailable("The replay authority key is incompatible.")

    def claim(self, scope: str, key: str, body: CompletionRequest, correlation: str, trace: str) -> Claim | Replay:
        self.verify_key()
        scoped, digested = self.digest("scope", scope), self.digest("key", key)
        now, fingerprint = self.clock(), self.fingerprint(body)
        candidate = Claim(uuid4(), uuid4(), uuid4(), scoped, fingerprint)
        try:
            with get_db_session(self.ledger.sessions) as session:
                self.ledger.create_in(session, candidate.request_id, correlation, trace, now)
                session.flush()
                session.add(RequestReplay(id=candidate.id, owner=candidate.owner, request_id=candidate.request_id,
                                          scope_digest=scoped, key_digest=digested, fingerprint=fingerprint, state="running",
                                          created_at=now, updated_at=now, expires_at=now + timedelta(seconds=self.retention_seconds)))
                session.flush()
            return candidate
        except IntegrityError:
            with get_db_session(self.ledger.sessions) as session:
                row = session.scalar(select(RequestReplay).where(RequestReplay.scope_digest == scoped, RequestReplay.key_digest == digested))
                if row is None:
                    raise IdempotencyUnavailable("The durable claim could not be established.") from None
                self.ledger.require_owner(session, row.request_id)
                if not hmac.compare_digest(row.fingerprint, fingerprint) or row.version != _VERSION:
                    raise IdempotencyError("Different request for key.", error_code="IDEMPOTENCY_CONFLICT") from None
                if row.state != "completed":
                    code = {"running": "IDEMPOTENCY_IN_PROGRESS", "failed": "IDEMPOTENCY_FAILED",
                            "reconciliation_required": "IDEMPOTENCY_RECONCILIATION_REQUIRED"}[row.state]
                    expiry = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=UTC)
                    if row.state == "running" and expiry <= now and session.scalar(select(ProviderCall.id).where(
                        ProviderCall.request_id == row.request_id, ProviderCall.dispatched_at.is_not(None),
                        ProviderCall.status != "not_dispatched",
                    ).limit(1)) is not None:
                        code = "IDEMPOTENCY_RECONCILIATION_REQUIRED"
                    raise IdempotencyError("The operation cannot be repeated.", error_code=code) from None
                expiry = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=UTC)
                if row.ciphertext is None or expiry <= now:
                    raise IdempotencyError("Replay content unavailable.", error_code="IDEMPOTENCY_REPLAY_UNAVAILABLE") from None
                return Replay(Claim(row.id, row.owner, row.request_id, scoped, fingerprint), row.ciphertext)

    def result(self, claim: Claim, response: CompletionResponse, headers: dict) -> None:
        hints = {k: v for k, v in headers.items() if k in _HEADERS}
        raw = json.dumps([claim.binding(), response.model_dump(mode="json"), hints], ensure_ascii=True).encode()
        ciphertext = self.cipher.encrypt(raw) if len(raw) <= _MAX_BODY else None
        now = self.clock()
        with get_db_session(self.ledger.sessions) as session:
            self.ledger.require_owner(session, claim.request_id)
            parent = session.get(AccountingRequest, claim.request_id)
            unsettled = session.scalar(select(ProviderCall.id).where(
                ProviderCall.request_id == claim.request_id, ProviderCall.purpose.in_(("original", "retry", "fallback", "escalation")),
                ProviderCall.status.in_(("prepared", "dispatched")),
            ).limit(1))
            if parent is None or not parent.foreground_closed or unsettled is not None:
                raise IdempotencyUnavailable("The foreground has unresolved financial evidence.")
            outcome = session.execute(update(RequestReplay).where(
                RequestReplay.id == claim.id, RequestReplay.owner == claim.owner, RequestReplay.state == "running",
            ).values(state="completed", status=200, ciphertext=ciphertext, updated_at=now,
                     expires_at=now + timedelta(seconds=self.retention_seconds)).returning(RequestReplay.id)).scalar_one_or_none()
            if outcome is None:
                raise IdempotencyUnavailable("Claim ownership was lost.")

    def fail(self, claim: Claim, error: BaseException) -> None:
        with get_db_session(self.ledger.sessions) as session:
            self.ledger.require_owner(session, claim.request_id)
            lock_request(session, claim.request_id)
            possible = session.scalar(select(ProviderCall.id).where(
                ProviderCall.request_id == claim.request_id, ProviderCall.dispatched_at.is_not(None),
                ProviderCall.status != "not_dispatched",
            ).limit(1))
            session.execute(update(RequestReplay).where(
                RequestReplay.id == claim.id, RequestReplay.owner == claim.owner, RequestReplay.state == "running",
            ).values(state="reconciliation_required" if possible else "failed", updated_at=self.clock(),
                     reason=error.error_code if isinstance(error, ApplicationError) else "EXECUTION_INTERRUPTED"))
            session.execute(update(AccountingRequest).where(
                AccountingRequest.id == claim.request_id, AccountingRequest.foreground_closed.is_(False),
            ).values(foreground_closed=True))

    def purge(self, limit: int = 20) -> int:
        with get_db_session(self.ledger.sessions) as session:
            authority = self.ledger.tenant
            owner = select(RequestOwner.request_id).where(RequestOwner.request_id == RequestReplay.request_id)
            if authority is None:
                owned = ~owner.exists()
            elif authority.actor is not None:
                actor = authority.actor
                authority.identity.current(session, actor, Permission.INFERENCE)
                owned = owner.where(RequestOwner.organization_id == actor.organization, RequestOwner.project_id == actor.project,
                                    RequestOwner.principal_id == actor.principal).exists()
            else:
                return 0
            ids = tuple(session.scalars(select(RequestReplay.id).where(
                RequestReplay.state == "completed", RequestReplay.expires_at <= self.clock(), RequestReplay.ciphertext.is_not(None),
                owned,
            ).order_by(RequestReplay.expires_at).limit(min(max(limit, 1), 100))))
            return len(session.execute(update(RequestReplay).where(RequestReplay.id.in_(ids))
                                       .values(ciphertext=None).returning(RequestReplay.id)).all())

    def decrypt(self, replay: Replay) -> tuple[dict, dict]:
        try:
            raw = self.cipher.decrypt(replay.ciphertext)
            if len(raw) > _MAX_BODY:
                raise ValueError
            binding, body, headers = json.loads(raw)
            if binding != replay.claim.binding():
                raise ValueError
            return CompletionResponse.model_validate(body).model_dump(mode="json"), {k: v for k, v in headers.items() if k in _HEADERS}
        except (InvalidToken, ValueError, TypeError, AttributeError):
            raise IdempotencyError("Replay content unavailable.", error_code="IDEMPOTENCY_REPLAY_UNAVAILABLE") from None

    async def execute(
        self, request: Request, body: CompletionRequest, keys: list[str], run: Callable[[], Awaitable[CompletionResponse]],
    ) -> CompletionResponse | JSONResponse:
        if len(keys) != 1 or not _KEY.fullmatch(keys[0]) or body.stream:
            raise IdempotencyBadRequest("Invalid idempotency key or streaming request.", error_code="IDEMPOTENCY_UNSUPPORTED")
        tenant = self.ledger.tenant
        scope = tenant.actor.replay_scope if tenant and tenant.actor else (
            self.isolation if self.mode == "isolated" else request.scope.get("llm_trusted_caller")
        )
        if not isinstance(scope, str) or not _KEY.fullmatch(scope):
            raise IdempotencyBadRequest("No trusted scope.", error_code="IDEMPOTENCY_SCOPE_REQUIRED")
        context = request.state.request_context
        try:
            with CancelScope(shield=True):
                with observe("replay.claim") as claim:
                    try:
                        decision = await run_in_threadpool(self.claim, scope, keys[0], body, context.request_id, context.trace_id)
                    except IdempotencyError as error:
                        claim.result = {"IDEMPOTENCY_CONFLICT": "conflict", "IDEMPOTENCY_IN_PROGRESS": "in_progress",
                                        "IDEMPOTENCY_RECONCILIATION_REQUIRED": "ambiguous",
                                        "IDEMPOTENCY_REPLAY_UNAVAILABLE": "expired"}.get(error.error_code, "error")
                        raise
                    claim.result = "replay" if isinstance(decision, Replay) else "new"
        except SQLAlchemyError:
            raise IdempotencyUnavailable("The durable claim storage is unavailable.") from None
        if isinstance(decision, Replay):
            if tenant is not None and tenant.actor is not None:
                from llm_cost_router.auth.permissions import Permission
                await run_in_threadpool(tenant.identity.check, tenant.actor, Permission.INFERENCE)
            payload, headers = self.decrypt(decision)
            request.state.replayed_accounting_id = decision.claim.request_id
            correlate(accounting=decision.claim.request_id)
            runtime = getattr(request.app.state, "tenant_runtime", None)
            if runtime is not None and runtime.audit is not None and tenant is not None:
                await run_in_threadpool(runtime.audit.observe, Event.REPLAY, "authorized",
                                        actor=tenant.actor, request=decision.claim.request_id)
            return JSONResponse(payload, headers={**headers, "Idempotency-Replayed": "true"})
        request.state.claimed_accounting_id = decision.request_id
        try:
            response = await run()
            with CancelScope(shield=True):
                await run_in_threadpool(self.result, decision, response, getattr(request.state, "quality_headers", {}))
            return response
        except BaseException as error:
            with CancelScope(shield=True):
                try:
                    await run_in_threadpool(self.fail, decision, error)
                except SQLAlchemyError:
                    # Leave a durable running tombstone and never issue another claim.
                    pass
            if isinstance(error, SQLAlchemyError):
                raise IdempotencyUnavailable("Replay settlement unavailable.") from None
            raise
