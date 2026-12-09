"""B26 production entry point and private trust boundary regression tests."""

from pathlib import Path
from unittest.mock import MagicMock, Mock

import httpx
import pytest
from pydantic import ValidationError
from starlette.responses import JSONResponse

from llm_cost_router import deployment
from llm_cost_router.observability import worker
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.settings import Settings

PEER = "172.31.241.10"


@pytest.mark.asyncio
@pytest.mark.parametrize(("peer", "pairs", "expected", "scheme"), [
    (PEER, [("x-autopilot-client", "203.0.113.90")], ["203.0.113.90", 0], "https"),
    (PEER, [("x-autopilot-client", "2001:db8::14")], ["2001:db8::14", 0], "https"),
    (PEER, [("x-autopilot-client", "203.0.113.90, 127.0.0.1")], None, "https"),
    (PEER, [("x-autopilot-client", "203.0.113.90"), ("x-autopilot-client", "127.0.0.1")], None, "https"),
    ("172.31.242.20", [("x-autopilot-client", "203.0.113.90")], ["172.31.242.20", 321], "http"),
])
async def test_proxy_uses_only_the_configured_peer(peer, pairs, expected, scheme):
    async def echo(scope, receive, send):
        headers = dict(scope["headers"])
        await JSONResponse({"client": scope["client"], "scheme": scope["scheme"],
                            "auth_retained": b"authorization" in headers,
                            "project_retained": b"x-project-id" in headers,
                            "idempotency_retained": b"idempotency-key" in headers,
                            "trace_retained": b"traceparent" in headers,
                            "forwarded_removed": not deployment._PROXY_HEADERS.intersection(headers)})(scope, receive, send)

    app = deployment.ProxyBoundary(echo, PEER, Settings())
    transport = httpx.ASGITransport(app=app, client=(peer, 321))
    headers = [*pairs, ("x-forwarded-for", "127.0.0.1"), ("forwarded", "for=127.0.0.1"),
               ("x-forwarded-proto", "https"), ("authorization", "Bearer synthetic"),
               ("x-project-id", "synthetic"), ("idempotency-key", "synthetic"), ("traceparent", "synthetic")]

    async with httpx.AsyncClient(transport=transport, base_url="http://unused") as client:
        reply = await client.post("/v1/completions", headers=headers)
    assert reply.json() == {"client": expected, "scheme": scheme, "auth_retained": True,
                            "project_retained": True, "idempotency_retained": True, "trace_retained": True,
                            "forwarded_removed": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(("peer", "healthy", "expected"), [(PEER, True, 404), ("127.0.0.1", True, 204),
                                                           ("127.0.0.1", False, 503)])
async def test_readiness_is_loopback_only_and_returns_no_operational_data(monkeypatch, peer, healthy, expected):
    schema = Mock()
    redis = Mock(side_effect=None if healthy else ValueError("synthetic private error"))
    monkeypatch.setattr(deployment, "_check_schema", schema)
    monkeypatch.setattr(deployment, "_check_redis", redis)
    app = deployment.ProxyBoundary(Mock(), PEER, Settings())
    transport = httpx.ASGITransport(app=app, client=(peer, 321))
    async with httpx.AsyncClient(transport=transport, base_url="http://unused") as client:
        ready = await client.get("/_ready")
    assert ready.status_code == expected
    assert ready.headers["Cache-Control"] == "no-store"
    assert ready.content == b""
    assert schema.call_count == redis.call_count == (0 if expected == 404 else 1)


def test_compose_entrypoint_rejects_legacy_and_inline_production_secrets():
    with pytest.raises(ValueError, match="Production mode"):
        deployment._validate(Settings(_env_file=None), runtime=True)
    cfg = Settings(_env_file=None, project_root=Path.cwd(), environment="production", postgres_password="synthetic-private")
    with pytest.raises(ValueError, match="file sources") as raised:
        deployment._validate(cfg.model_copy(update={"secret_mount": Path("/run/secrets")}), runtime=True)
    assert "synthetic-private" not in str(raised.value)


@pytest.mark.parametrize("host", ["0.0.0.0", "8.8.8.8", "169.254.1.1", "scrape", "::"])
def test_worker_scrape_requires_narrow_private_address(host):
    with pytest.raises(ValidationError, match="specific private IPv4"):
        TelemetryConfig(metrics=True, metrics_token="x" * 32, worker_metrics_port=9464, worker_metrics_host=host)


def test_file_metrics_source_and_explicit_bind(tmp_path):
    path = tmp_path / "token"
    path.write_bytes(b"x" * 32 + b"\r\n")
    config = TelemetryConfig(metrics=True, metrics_token_file=path, worker_metrics_host="172.31.242.20",
                             worker_metrics_port=9464)
    assert config.metrics_token is not None
    assert config.metrics_token.get_secret_value() == "x" * 32
    assert config.worker_metrics_host == "172.31.242.20"
    with pytest.raises(ValidationError, match="exactly one metrics credential source") as raised:
        TelemetryConfig(metrics=True, metrics_token_file=path, metrics_token="y" * 32)
    assert "y" * 32 not in str(raised.value)
    with pytest.raises(ValidationError, match="credential is unavailable"):
        TelemetryConfig(metrics=True, metrics_token_file=tmp_path / "absent")


@pytest.mark.parametrize("locked", [False, True])
def test_migration_checks_lock_and_supplies_same_transaction(monkeypatch, locked):
    engine = MagicMock()
    connection = engine.begin.return_value.__enter__.return_value
    connection.scalar.return_value = locked
    config = Mock(attributes={})
    upgrade = Mock()
    monkeypatch.setattr(deployment, "_database", Mock(return_value=engine))
    monkeypatch.setattr(deployment, "_alembic", Mock(return_value=config))
    monkeypatch.setattr(deployment.command, "upgrade", upgrade)

    if locked:
        deployment._migrate(Settings())
        upgrade.assert_called_once_with(config, "head")
        assert config.attributes["connection"] is connection
        assert "FROM autopilot_app" in str(connection.execute.call_args.args[0])
    else:
        with pytest.raises(ValueError, match="Another migration"):
            deployment._migrate(Settings())
        upgrade.assert_not_called()
        connection.execute.assert_not_called()
    lock, values = connection.scalar.call_args.args
    assert "pg_try_advisory_xact_lock" in str(lock)
    assert values["lock"] == deployment._MIGRATION_LOCK
    engine.dispose.assert_called_once_with()


@pytest.mark.parametrize("host", ["127.0.0.1", "172.31.242.20"])
def test_worker_scrape_binding_remains_token_protected(monkeypatch, host):
    operator = "x" * 32
    cfg = TelemetryConfig(metrics=True, metrics_token=operator, worker_metrics_port=9464, worker_metrics_host=host)
    server, thread = Mock(), Mock()
    monkeypatch.setattr(worker, "TelemetryConfig", Mock(return_value=cfg))
    monkeypatch.setattr(worker, "make_server", server)
    monkeypatch.setattr(worker, "Thread", thread)
    monkeypatch.setattr(worker.atexit, "register", Mock())
    worker._process.cache_clear()
    try:
        assert worker.process_telemetry() is worker.process_telemetry()
        server.assert_called_once()
        address, port, scrape = server.call_args.args
        assert (address, port) == (host, 9464)

        def request(authorization, **overrides):
            respond = Mock()
            env = {"REQUEST_METHOD": "GET", "PATH_INFO": "/metrics", "HTTP_AUTHORIZATION": authorization, **overrides}
            body = b"".join(scrape(env, respond))
            status, headers = respond.call_args.args
            assert ("Cache-Control", "no-store") in headers
            return status, body

        assert request("Bearer synthetic-tenant") == ("404 Not Found", b"")
        assert request("Bearer " + operator, QUERY_STRING="debug=1") == ("404 Not Found", b"")
        status, body = request("Bearer " + operator)
        assert status == "200 OK" and b"llm_autopilot_" in body
    finally:
        worker._process.cache_clear()
