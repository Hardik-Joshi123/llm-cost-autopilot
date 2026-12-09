"""Run the authenticated console and API on a single Render web instance."""

import argparse
import re
from base64 import urlsafe_b64encode
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from os import O_CREAT, O_EXCL, O_WRONLY, environ, fdopen
from os import open as open_file
from pathlib import Path
from secrets import token_urlsafe
from uuid import UUID, uuid4

import uvicorn
from alembic import command
from sqlalchemy import select, text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import sessionmaker
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_cost_router.auth.administration import TenantAdmin
from llm_cost_router.auth.audit import Event
from llm_cost_router.auth.identity import _digest
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.database.identity_models import ApiCredential, Organization
from llm_cost_router.deployment import _MIGRATION_LOCK, _alembic, _check_redis, _check_schema, _database
from llm_cost_router.settings import Settings, get_settings, reload_settings


VERIFIER = re.compile(r"([a-f0-9]{32}):([a-f0-9]{64})", re.ASCII)
ASSET = re.compile(r"/assets/[A-Za-z0-9_.-]+-[A-Za-z0-9_-]+\.[A-Za-z0-9]+", re.ASCII)
CONSOLE = frozenset({"/", "/connect", "/playground", "/cost", "/requests", "/routing", "/quality", "/budgets", "/providers"})
REQUEST_DETAIL = re.compile(r"/requests/[a-fA-F0-9-]{36}")
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'none'"
)


def prepare_owner_key(output: Path) -> str:
    """Write the random platform key locally and return only its ID and verifier."""
    key_id = uuid4().hex
    token = f"llm22_{key_id}_{token_urlsafe(32)}"
    with fdopen(open_file(output, O_WRONLY | O_CREAT | O_EXCL, 0o600), "w", encoding="ascii") as key_file:
        key_file.write(token)
    return f"{key_id}:{_digest(token)}"


def provision(connection: Connection, cfg: Settings, prepared: str) -> None:
    match = VERIFIER.fullmatch(prepared)
    if match is None:
        raise ValueError("Invalid operator-provided credential verifier.")
    key_id = UUID(hex=match[1])
    # The migration transaction encloses the whole initial workspace setup.
    sessions = sessionmaker(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
    with sessions() as session:
        existing = session.get(ApiCredential, key_id)
        if existing is not None:
            if existing.verifier != match[2]:
                raise ValueError("The configured credential verifier differs from the installed verifier.")
            return
        if session.scalar(select(Organization.id).limit(1)) is not None:
            raise ValueError("Initial provisioning requires an empty installation.")

    runtime = TenantRuntime(sessions, cfg, None)
    identity = runtime.identity
    organization, principal, temporary = identity.bootstrap("Autopilot", "Workspace owner")
    root_token = temporary.token.get_secret_value()
    owner = identity.authenticate(root_token)
    project = identity.add_project(owner, "Autopilot workspace")
    project_owner = identity.authenticate(root_token, project)
    finance = TenantAdmin(runtime, project_owner)
    finance.create_budget(label="render-starter-usd")
    now = datetime.now(UTC)
    finance.add_budget_period(now, now + timedelta(days=30), Decimal("1.00"))
    with sessions.begin() as session:
        session.add(ApiCredential(
            id=key_id, organization_id=organization, principal_id=principal, project_id=project,
            creator_id=principal, name="Render workspace key", verifier=match[2], verifier_version="sha256-v1",
            permissions=sorted(p.value for p in project_owner.permissions), enabled=True,
            created_at=now, expires_at=now + timedelta(days=30),
        ))
        session.flush()
        identity._record(session, Event.KEY_ISSUED, owner, key_id, project=project)
    identity.credential_status(owner, temporary.id)


def migrate(cfg: Settings, prepared: str) -> None:
    engine = _database(cfg)
    try:
        with engine.begin() as connection:
            connection.execute(text("SET LOCAL lock_timeout = '15s'"))
            connection.execute(text("SELECT pg_advisory_xact_lock(:lock)"), {"lock": _MIGRATION_LOCK})
            migration = _alembic(cfg)
            migration.attributes["connection"] = connection
            command.upgrade(migration, "head")
            provision(connection, cfg, prepared)
    finally:
        engine.dispose()


def compose_app(api: ASGIApp, dist: Path, cfg: Settings, *, maintenance: bool = False) -> ASGIApp:
    index_file = dist / "index.html"
    if not index_file.is_file():
        raise ValueError("The console build is missing.")

    async def health(request: Request) -> Response:
        try:
            await run_in_threadpool(_check_schema, cfg)
            await run_in_threadpool(_check_redis, cfg)
        except Exception:
            return Response(status_code=503)
        return Response(status_code=204)

    async def index(request: Request) -> Response:
        if request.url.path in CONSOLE or REQUEST_DETAIL.fullmatch(request.url.path):
            return FileResponse(index_file)
        return Response(status_code=404)

    frontend = Starlette(routes=[Route("/healthz", health), Mount("/assets", StaticFiles(directory=dist / "assets")),
                                 Route("/{path:path}", index)])

    async def dispatch(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await api(scope, receive, send)
            return
        path = scope["path"]

        async def protect(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                cacheable = message["status"] in (200, 304) and ASSET.fullmatch(path)
                headers["Cache-Control"] = "public, max-age=31536000, immutable" if cacheable else "no-store"
                headers["Content-Security-Policy"] = CSP
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Strict-Transport-Security"] = "max-age=31536000"
            await send(message)

        if path.startswith("/v1/") or path == "/v1":
            if maintenance:
                await Response(status_code=503, headers={"Retry-After": "60"})(scope, receive, protect)
                return
            # Preserve proxy headers for the application's unattributed ingress quota.
            await api(scope, receive, protect)
        else:
            await frontend(scope, receive, protect)

    return dispatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-owner-key", type=Path, metavar="LOCAL_FILE")
    args = parser.parse_args()
    if args.prepare_owner_key:
        print(prepare_owner_key(args.prepare_owner_key))
        return
    stage = "configuration"
    try:
        environ["PROJECT_ROOT"] = str(Path(__file__).resolve().parents[1])
        seed = environ["AUTOPILOT_RENDER_REPLAY_SEED"]
        if len(seed) < 32:
            raise ValueError("Replay seed is too short.")
        environ["REQUEST_IDEMPOTENCY_KEY"] = urlsafe_b64encode(sha256(seed.encode()).digest()).decode("ascii")
        reload_settings()
        cfg = get_settings()
        if not cfg.is_production or cfg.tenant_mode != "authenticated":
            raise ValueError("Render requires authenticated production settings.")
        stage = "quota connectivity"
        _check_redis(cfg)
        prepared = environ["AUTOPILOT_RENDER_OWNER_VERIFIER"]
        dsn = environ.get("AUTOPILOT_NEON_DATABASE_URL")
        if dsn and environ.get("AUTOPILOT_NEON_TRANSFER") == "true":
            stage = "Neon connection configuration"
            from render_postgres import TLS, copy_to_neon, neon_settings

            target = neon_settings(cfg, dsn)
            stage = "Neon database transfer"
            copy_to_neon(cfg, target, prepared)
            environ.update({
                "POSTGRES_HOST": target.postgres_host, "POSTGRES_PORT": str(target.postgres_port),
                "POSTGRES_DB": target.postgres_db, "POSTGRES_USER": target.postgres_user,
                "POSTGRES_PASSWORD": target.postgres_password.get_secret_value(),
                "PGSSLMODE": TLS["sslmode"], "PGSSLROOTCERT": TLS["sslrootcert"],
                "PGCHANNELBINDING": TLS["channel_binding"],
            })
            reload_settings()
            cfg = get_settings()
            stage = "Neon schema verification"
            _check_schema(cfg)
        else:
            if dsn:
                from render_postgres import neon_settings, probe_neon

                probe_neon(neon_settings(cfg, dsn))
            stage = "Render schema provisioning"
            migrate(cfg, prepared)
    except Exception as error:
        sqlstate = getattr(getattr(error, "orig", error), "pgcode", None)
        code = sqlstate if isinstance(sqlstate, str) and re.fullmatch(r"[0-9A-Z]{5}", sqlstate) else "none"
        raise SystemExit(f"Render startup preflight failed during {stage} ({type(error).__name__}, SQLSTATE {code}).") from None

    from llm_cost_router.api.app import app

    console = compose_app(app, cfg.project_root / "frontend" / "dist", cfg,
                          maintenance=environ.get("AUTOPILOT_DATABASE_MAINTENANCE") == "true")
    uvicorn.run(console, host="0.0.0.0", port=int(environ.get("PORT", "10000")), workers=1,
                proxy_headers=False, access_log=False, server_header=False, timeout_keep_alive=5,
                timeout_graceful_shutdown=30)


if __name__ == "__main__":
    main()
