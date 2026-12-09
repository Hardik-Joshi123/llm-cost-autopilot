"""Production Compose entry points for controlled migrations, startup and readiness."""

import argparse
from ipaddress import ip_address
from os import environ, getpid, kill
from pathlib import Path
from typing import cast

import redis
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.pool import NullPool
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from llm_cost_router.auth.secrets import SECRET_FIELDS, EncryptionSettings
from llm_cost_router.database.session import create_database_url
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.settings import Settings, get_settings

_WORKER_PID = Path("/tmp/autopilot-worker.pid")
_MIGRATION_LOCK = 741093098
_PROXY_HEADERS = frozenset({b"forwarded", b"x-autopilot-client", b"x-forwarded-for", b"x-forwarded-host",
                            b"x-forwarded-port", b"x-forwarded-proto", b"x-real-ip"})


def _alembic(cfg: Settings) -> Config:
    config = Config(str(cfg.project_root / "alembic.ini"))
    config.set_main_option("script_location", str(cfg.project_root / "src/llm_cost_router/database/migrations"))
    config.attributes["configure_logger"] = False
    return config


def _database(cfg: Settings, *, probe: bool = False):
    options = {"options": "-c statement_timeout=3000"} if probe else {}
    return create_engine(cast(URL, create_database_url(cfg)), poolclass=NullPool,
                         hide_parameters=True, connect_args=options)


def _check_schema(cfg: Settings) -> None:
    expected = set(ScriptDirectory.from_config(_alembic(cfg)).get_heads())
    engine = _database(cfg, probe=True)
    try:
        with engine.connect() as connection:
            installed = set(MigrationContext.configure(connection).get_current_heads())
        if not expected or installed != expected:
            raise ValueError("The installed schema differs from the packaged Alembic head.")
    finally:
        engine.dispose()


def _check_redis(cfg: Settings) -> None:
    with redis.Redis.from_url(cfg.get_redis_url(mask_password=False), socket_connect_timeout=2,
                              socket_timeout=2, retry_on_timeout=False) as client:
        if not client.ping():
            raise ValueError("Redis is unavailable.")


def _validate(cfg: Settings, *, runtime: bool) -> None:
    if not cfg.is_production or cfg.debug or cfg.secret_mount != Path("/run/secrets"):
        raise ValueError("Production mode and mounted secrets are required.")
    if any(field in cfg.model_fields_set for field in SECRET_FIELDS):
        raise ValueError("Use file sources for production credentials.")
    if not cfg.postgres_password or not cfg.postgres_password.get_secret_value().strip():
        raise ValueError("A PostgreSQL secret is required.")
    if not runtime:
        if cfg.postgres_user != "autopilot_migrate":
            raise ValueError("The schema owner is required for migrations.")
        return
    if (cfg.postgres_user != "autopilot_app" or cfg.tenant_mode != "authenticated"
            or not cfg.provider_ledger_enabled or not cfg.security_audit_enabled or cfg.rate_limit_policy_file is None
            or not cfg.redis_password or cfg.budget_mode != "guarded" or cfg.request_idempotency_mode != "trusted_scope"
            or cfg.replay_keyring_file is None or cfg.background_keyring_file is None
            or cfg.background_job_mode != "durable" or cfg.job_idempotency_mode != "guarded"
            or cfg.reliability_mode != "enforce" or cfg.verification_mode != "selective"):
        raise ValueError("Required tenant, quota, audit, ledger and durable job settings are unavailable.")
    from llm_cost_router.auth.rate_limit import load_policy

    load_policy(cfg.rate_limit_policy_file)
    EncryptionSettings.load(cfg)
    TelemetryConfig()


def _migrate(cfg: Settings) -> None:
    engine = _database(cfg)
    try:
        with engine.begin() as connection:
            locked = connection.scalar(text("SELECT pg_try_advisory_xact_lock(:lock)"), {"lock": _MIGRATION_LOCK})
            if not locked:
                raise ValueError("Another migration is already running.")
            config = _alembic(cfg)
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            connection.execute(text("REVOKE INSERT, UPDATE, DELETE ON public.alembic_version FROM autopilot_app"))
    finally:
        engine.dispose()


class ProxyBoundary:
    """Accept exactly one proxy-generated source IP from the isolated edge peer."""

    def __init__(self, app: ASGIApp, peer: str, cfg: Settings) -> None:
        address = ip_address(peer)
        if not address.is_private or address.is_loopback or address.is_unspecified or address.is_multicast:
            raise ValueError("A private edge peer is required.")
        self.app, self.peer, self.cfg = app, str(address), cfg

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            client = scope.get("client")
            if scope["path"] == "/_ready":
                status = 404
                if client and client[0] == "127.0.0.1" and scope["method"] == "GET":
                    status = 503
                    try:
                        await run_in_threadpool(_check_schema, self.cfg)
                        await run_in_threadpool(_check_redis, self.cfg)
                    except Exception:
                        pass
                    else:
                        status = 204
                await Response(status_code=status, headers={"Cache-Control": "no-store"})(scope, receive, send)
                return
            headers = scope["headers"]
            if client and client[0] == self.peer:
                sources = [value for name, value in headers if name == b"x-autopilot-client"]
                try:
                    client = (str(ip_address(sources[0].decode("ascii"))), 0) if len(sources) == 1 else None
                except ValueError:
                    client = None
                scope = {**scope, "scheme": "https" if (b"x-forwarded-proto", b"https") in headers else "http"}
            scope = {**scope, "client": client,
                     "headers": [(key, value) for key, value in headers if key not in _PROXY_HEADERS]}
        await self.app(scope, receive, send)


def _api(cfg: Settings) -> None:
    import uvicorn

    from llm_cost_router.api.app import app

    boundary = ProxyBoundary(app, environ["AUTOPILOT_PROXY_IP"], cfg)
    uvicorn.run(boundary, host="0.0.0.0", port=8000, proxy_headers=False, access_log=False,
                timeout_keep_alive=5, timeout_graceful_shutdown=45, workers=1)


def _worker() -> None:
    from celery.signals import worker_ready

    from llm_cost_router.observability.worker import process_telemetry
    from llm_cost_router.workers.celery_app import QUEUE, app

    _WORKER_PID.unlink(missing_ok=True)

    @worker_ready.connect(weak=False)
    def mark_ready(**kwargs) -> None:
        _WORKER_PID.write_text(str(getpid()), encoding="ascii")

    process_telemetry()
    app.worker_main(["worker", "--pool=solo", "--concurrency=1", "--prefetch-multiplier=1",
                     "--queues", QUEUE, "--without-gossip", "--without-mingle", "--without-heartbeat",
                     "--loglevel=WARNING"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("api", "worker", "migrate", "worker-ready"))
    role = parser.parse_args().role
    try:
        cfg = get_settings()
        if role == "worker-ready":
            kill(int(_WORKER_PID.read_text(encoding="ascii")), 0)
            _check_redis(cfg)
            return
        _validate(cfg, runtime=role != "migrate")
        if role == "migrate":
            _migrate(cfg)
            return
        _check_schema(cfg)
        _check_redis(cfg)
    except Exception:
        raise SystemExit(f"Production {role} preflight failed. Check the role, mounted configuration and dependencies.") from None
    if role == "api":
        _api(cfg)
    else:
        _worker()


if __name__ == "__main__":
    main()
