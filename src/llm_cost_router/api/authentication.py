"""Authenticate and authorize known routes before parsing protected request bodies."""

import re
from urllib.parse import parse_qsl
from uuid import UUID

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from llm_cost_router.api.errors import create_problem_response
from llm_cost_router.auth.audit import Event, Result
from llm_cost_router.auth.permissions import (
    AccessDenied, AuthenticationRequired, IdentityUnavailable, OwnedResourceUnavailable, Permission as P,
)
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.auth.rate_limit import RateLimitUnavailable, Route, TooManyRequests
from llm_cost_router.core.exceptions import ApplicationError
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.telemetry import observe

logger = get_logger("api.security")
ROUTES: dict[tuple[str, str], tuple[P | None, bool]] = {
    ("POST", "/v1/completions"): (P.INFERENCE, True),
    ("GET", "/v1/models"): (P.MODELS, False),
    ("GET", "/v1/usage"): (P.USAGE, False),
    ("GET", "/v1/stats"): (P.USAGE, True),
    ("GET", "/openapi.json"): (P.MODELS, False),
    ("GET", "/v1/session"): (None, False),
    ("GET", "/v1/projects"): (None, False),
    ("GET", "/v1/console/cost"): (P.USAGE, True),
    ("GET", "/v1/console/requests"): (P.USAGE, True),
    ("GET", "/v1/console/routing"): (P.LEARNING, True),
    ("GET", "/v1/console/diagnostics"): (P.LEARNING, True),
    ("GET", "/v1/console/quality"): (P.QUALITY, True),
    ("GET", "/v1/console/budgets"): (P.BUDGET_READ, True),
    ("GET", "/v1/console/providers"): (P.MODELS, True),
    ("GET", "/v1/console/policies"): (P.POLICY_READ, True),
    ("GET", "/v1/console/experiment"): (P.EXPERIMENT_READ, True),
    ("GET", "/v1/console/audit"): (P.AUDIT_READ, True),
}
_UUID_PATH = re.compile(r"^/v1/requests/[a-fA-F0-9-]{36}(/feedback)?$")


def _credential(headers: Headers, query: bytes) -> tuple[str, UUID | None]:
    values = headers.getlist("authorization")
    if len(values) != 1 or len(values[0]) > 100 or headers.getlist("x-api-key") or len(query) > 8192:
        raise AuthenticationRequired()
    # Credentials in URLs are unsupported, including percent-encoded field names.
    try:
        query_keys = parse_qsl(query.decode("ascii"), keep_blank_values=True, max_num_fields=64)
    except (UnicodeError, ValueError):
        raise AuthenticationRequired() from None
    prohibited = {"api_key", "apikey", "key", "access_token", "token", "authorization", "x-api-key"}
    if any(name.casefold() in prohibited for name, _ in query_keys):
        raise AuthenticationRequired()
    scheme, separator, token = values[0].partition(" ")
    if not separator or scheme.casefold() != "bearer":
        raise AuthenticationRequired()
    projects = headers.getlist("x-project-id")
    if headers.getlist("x-organization-id") or len(projects) > 1 or (projects and len(projects[0]) != 36):
        raise AccessDenied()
    try:
        return token, UUID(projects[0]) if projects else None
    except ValueError:
        raise AccessDenied() from None


class AuthenticationMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        app_state = scope["app"].state
        runtime: TenantRuntime | None = getattr(app_state, "tenant_runtime", None)
        if runtime is None:
            if getattr(app_state, "tenant_required", False):
                await self._deny(IdentityUnavailable(), receive, send, scope)
                return
            await self.app(scope, receive, send)
            return
        actor = None
        try:
            headers = Headers(scope=scope)
            quota = getattr(app_state, "request_quota", None)
            if quota is not None:
                forwarded = "x-forwarded-for" in headers or "forwarded" in headers
                with observe("quota.ingress"):
                    await run_in_threadpool(quota.ingress, None if forwarded else scope.get("client"))
            with observe("auth.verify"):
                raw, project = _credential(headers, scope.get("query_string", b""))
                actor = await run_in_threadpool(runtime.identity.authenticate, raw, project)
            method, path = scope["method"], scope["path"]
            required = ROUTES.get((method, path))
            request_match = _UUID_PATH.fullmatch(path)
            if required is None and request_match:
                if method == "GET" and request_match[1] is None:
                    required = (P.OWN_REQUEST if P.USAGE not in actor.permissions else P.USAGE, True)
                elif method == "POST" and request_match[1] is not None:
                    required = (P.FEEDBACK, True)
            if required is None and (method, path) == ("GET", "/v1/console/request"):
                required = (P.USAGE if P.USAGE in actor.permissions else P.OWN_REQUEST, True)
            with observe("auth.authorize"):
                if required is None:
                    raise OwnedResourceUnavailable()
                if required[0] is not None:
                    actor.require(required[0], project=required[1])
            if quota is not None:
                route: Route = "inference" if required[0] == P.INFERENCE else "feedback" if required[0] == P.FEEDBACK else "read"
                with observe("quota.project"):
                    await run_in_threadpool(quota.authenticated, actor, route)
        except ApplicationError as error:
            if runtime.audit is not None:
                events: dict[type[ApplicationError], tuple[Event, Result]] = {
                    AuthenticationRequired: (Event.AUTH_DENIED, "denied"),
                    IdentityUnavailable: (Event.AUTH_UNAVAILABLE, "unavailable"),
                    OwnedResourceUnavailable: (Event.OBJECT_DENIED, "denied"),
                    TooManyRequests: (Event.QUOTA_DENIED, "denied"),
                    RateLimitUnavailable: (Event.QUOTA_UNAVAILABLE, "unavailable"),
                }
                event, result = events.get(type(error), (Event.PERMISSION_DENIED, "denied"))
                await run_in_threadpool(runtime.audit.observe, event, result, actor=actor)
            await self._deny(error, receive, send, scope)
            return
        state = scope.setdefault("state", {})
        state["principal"] = actor
        if runtime.audit is not None:
            await run_in_threadpool(runtime.audit.observe, Event.AUTHENTICATED, "authorized", actor=actor)
        # The tenant-aware replay path accepts only this verified identity.
        scope.pop("llm_trusted_caller", None)
        await self.app(scope, receive, send)

    @staticmethod
    async def _deny(error: ApplicationError, receive: Receive, send: Send, scope: Scope) -> None:
        logger.info("Platform access denied", extra={"security_result": error.error_code})
        headers = {"www-authenticate": "Bearer"} if error.http_status == 401 else None
        if isinstance(error, TooManyRequests):
            headers = {"retry-after": str(error.retry_after)}
        result = create_problem_response(error.http_status, error.title, error.client_detail, "/",
                                         error.error_code, headers=headers)
        await result(scope, receive, send)
