"""Tests for PostgreSQL configuration, connection verification, and backward compatibility (Task T014)."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError

from llm_cost_router import settings
from llm_cost_router.database import (
    PostgresConnectionStatus,
    get_postgres_connection,
    sanitize_postgres_error,
    verify_postgres_connection,
)
from llm_cost_router.database.connection import OperationalError
from llm_cost_router.settings import Settings, reload_settings
from llm_cost_router.storage.db import get_connection, init_db
from llm_cost_router.storage.request_log import log_request
from llm_cost_router.storage.stats import compute_stats

pytestmark = [pytest.mark.postgres]


@pytest.mark.unit
def test_postgres_default_configuration():
    """Verify that default Settings instantiate with expected PostgreSQL defaults."""
    cfg = Settings()
    assert cfg.postgres_host == "localhost"
    assert cfg.postgres_port == 5432
    assert cfg.postgres_db == "llm_cost_autopilot"
    assert cfg.postgres_user == "postgres"
    assert cfg.postgres_password is None
    assert cfg.postgres_connect_timeout == 5.0

    # Module-level exports
    assert settings.POSTGRES_HOST == "localhost"
    assert settings.POSTGRES_PORT == 5432
    assert settings.POSTGRES_DB == "llm_cost_autopilot"
    assert settings.POSTGRES_USER == "postgres"
    assert settings.POSTGRES_CONNECT_TIMEOUT == 5.0


@pytest.mark.unit
def test_postgres_invalid_configuration():
    """Verify that invalid PostgreSQL configuration values raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(postgres_port=0)

    with pytest.raises(ValidationError):
        Settings(postgres_port=70000)

    with pytest.raises(ValidationError):
        Settings(postgres_connect_timeout=-1.0)


@pytest.mark.unit
def test_postgres_environment_variable_overrides(monkeypatch):
    """Verify that PostgreSQL configuration cleanly loads from environment variables."""
    try:
        monkeypatch.setenv("POSTGRES_HOST", "db.internal.example")
        monkeypatch.setenv("POSTGRES_PORT", "5433")
        monkeypatch.setenv("POSTGRES_DB", "custom_cost_db")
        monkeypatch.setenv("POSTGRES_USER", "custom_pg_user")
        monkeypatch.setenv("POSTGRES_PASSWORD", "super_secret_pg_pass")
        monkeypatch.setenv("POSTGRES_CONNECT_TIMEOUT", "8.0")

        cfg = Settings()
        assert cfg.postgres_host == "db.internal.example"
        assert cfg.postgres_port == 5433
        assert cfg.postgres_db == "custom_cost_db"
        assert cfg.postgres_user == "custom_pg_user"
        assert cfg.get_secret_value("postgres_password") == "super_secret_pg_pass"
        assert cfg.postgres_connect_timeout == 8.0

        # Synchronize module exports through reload_settings
        reloaded = reload_settings()
        assert reloaded.postgres_host == "db.internal.example"
        assert settings.POSTGRES_HOST == "db.internal.example"
        assert settings.POSTGRES_PORT == 5433
    finally:
        # Clean reset so subsequent tests start with clean defaults
        monkeypatch.undo()
        reload_settings()


@pytest.mark.unit
def test_postgres_dsn_construction_and_masking():
    """Verify that DSN construction securely masks credentials by default."""
    cfg = Settings(
        postgres_host="pg-host",
        postgres_port=5432,
        postgres_db="testdb",
        postgres_user="admin",
        postgres_password="my_secret_password",
    )

    # Masked by default
    masked_dsn = cfg.get_postgres_dsn(mask_password=True)
    assert masked_dsn == "postgresql://admin:***@pg-host:5432/testdb"
    assert "my_secret_password" not in masked_dsn

    # Unmasked when explicitly requested
    raw_dsn = cfg.get_postgres_dsn(mask_password=False)
    assert raw_dsn == "postgresql://admin:my_secret_password@pg-host:5432/testdb"

    # Representation and string conversion must never expose password
    repr_str = repr(cfg)
    assert "my_secret_password" not in repr_str

    # Without password
    cfg_no_pw = Settings(postgres_password=None)
    dsn_no_pw = cfg_no_pw.get_postgres_dsn()
    assert dsn_no_pw.startswith("postgresql://postgres@")
    assert "***" not in dsn_no_pw


@pytest.mark.unit
def test_postgres_connection_params():
    """Verify raw connection dictionary mapping for psycopg2.connect."""
    cfg = Settings(
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="mydb",
        postgres_user="myuser",
        postgres_password="secret_pass",
        postgres_connect_timeout=3.5,
    )
    params = cfg.get_postgres_connection_params()
    assert params["host"] == "localhost"
    assert params["port"] == 5432
    assert params["dbname"] == "mydb"
    assert params["user"] == "myuser"
    assert params["password"] == "secret_pass"
    assert params["connect_timeout"] == 3


@pytest.mark.unit
def test_postgres_successful_connection_mocked(monkeypatch):
    """Verify successful PostgreSQL connection and readiness check with simulated driver."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = ("PostgreSQL 16.3 on x86_64-pc-linux-gnu",)

    # Cursor context manager
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    mock_connect = MagicMock(return_value=mock_conn)
    monkeypatch.setattr("psycopg2.connect", mock_connect)

    cfg = Settings(postgres_host="mock-pg-host", postgres_port=5432)
    status = verify_postgres_connection(cfg, timeout=2.0)

    assert status.is_connected is True
    assert status.host == "mock-pg-host"
    assert status.port == 5432
    assert status.database == "llm_cost_autopilot"
    assert status.server_version == "PostgreSQL 16.3 on x86_64-pc-linux-gnu"
    assert status.latency_ms is not None
    assert status.error is None

    mock_connect.assert_called_once()
    mock_cursor.execute.assert_called_once_with("SELECT version();")
    mock_conn.close.assert_called_once()


@pytest.mark.integration
@pytest.mark.live_service
def test_postgres_live_connection_probe():
    """Actual live connection attempt against the runtime environment.

    Demonstrates live connectivity testing. If PostgreSQL is not active
    on localhost:5432 (e.g. host environment without running Docker),
    verifies that failure is safely caught, reported, and diagnostic error recorded.
    """
    cfg = Settings(postgres_connect_timeout=1.0)
    status = verify_postgres_connection(cfg, timeout=1.0)

    # Status must be a well-formed PostgresConnectionStatus dataclass
    assert isinstance(status, PostgresConnectionStatus)
    assert status.host == cfg.postgres_host
    assert status.port == cfg.postgres_port
    assert status.database == cfg.postgres_db
    assert status.latency_ms is not None

    if status.is_connected:
        assert status.server_version is not None
        assert status.error is None
    else:
        # Graceful failure handling without unhandled exceptions
        assert status.server_version is None
        assert status.error is not None
        assert len(status.error) > 0


@pytest.mark.unit
def test_postgres_unavailable_handling_and_credential_sanitization(monkeypatch):
    """Verify that connection failure sanitizes passwords and re-raises safe OperationalError."""
    leak_target = "super_top_secret_pg_token"
    raw_error_message = f"connection to server at 'localhost' failed with user password {leak_target}"

    def mock_connect_fail(**kwargs):
        raise OperationalError(raw_error_message)

    monkeypatch.setattr("psycopg2.connect", mock_connect_fail)

    cfg = Settings(postgres_password=leak_target)

    # Context manager raises OperationalError with redacted message
    with pytest.raises(OperationalError) as exc_info, get_postgres_connection(cfg):
        pass

    assert leak_target not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # verify_postgres_connection captures error cleanly
    status = verify_postgres_connection(cfg)
    assert status.is_connected is False
    assert leak_target not in status.error
    assert "[REDACTED]" in status.error


@pytest.mark.unit
def test_postgres_resource_cleanup_on_error(monkeypatch):
    """Verify that connections are always closed and released even when query execution fails."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = RuntimeError("Simulated query execution error")
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    monkeypatch.setattr("psycopg2.connect", MagicMock(return_value=mock_conn))

    cfg = Settings()
    status = verify_postgres_connection(cfg)

    assert status.is_connected is False
    assert "Simulated query execution error" in status.error
    # Connection close must have been called
    mock_conn.close.assert_called_once()


@pytest.mark.unit
def test_postgres_connection_close_exception_sanitizes_secret(monkeypatch):
    """Verify that exceptions raised during conn.close() do not leak secrets into logs."""
    import io

    from llm_cost_router.observability import setup_logging

    stream = io.StringIO()
    setup_logging(log_level="DEBUG", stream=stream)

    secret_in_close = "super_secret_close_cleanup_token_999"
    mock_conn = MagicMock()
    mock_conn.close.side_effect = OperationalError(
        f"close connection failed with secret token: {secret_in_close}"
    )

    monkeypatch.setattr("psycopg2.connect", MagicMock(return_value=mock_conn))

    cfg = Settings(postgres_password=secret_in_close)

    with get_postgres_connection(cfg) as conn:
        assert conn is mock_conn

    mock_conn.close.assert_called_once()
    log_output = stream.getvalue()
    # The raw secret must not be leaked into the log output
    assert secret_in_close not in log_output
    # The sanitized log must contain [REDACTED]
    assert "[REDACTED]" in log_output
    assert "Error while closing PostgreSQL connection:" in log_output


@pytest.mark.unit
def test_sanitize_postgres_error():
    """Verify error sanitization helper against various edge cases."""
    assert sanitize_postgres_error("", None) == "Unknown PostgreSQL connection error."
    # API key pattern redaction
    assert "[REDACTED]" in sanitize_postgres_error("Error with Bearer eyJhbGciOi...", None)
    # Explicit password redaction
    sanitized = sanitize_postgres_error("auth error for pass123", "pass123")
    assert "pass123" not in sanitized
    assert "[REDACTED]" in sanitized


@pytest.mark.unit
def test_docker_compose_postgres_service_definition():
    """Verify that docker-compose.yml defines a valid PostgreSQL 16 service with required controls."""
    compose_path = Path("docker-compose.yml")
    assert compose_path.exists(), "docker-compose.yml must exist"

    with compose_path.open("r", encoding="utf-8") as f:
        compose_data = yaml.safe_load(f)

    services = compose_data.get("services", {})
    assert "postgres" in services, "postgres service must be defined in docker-compose.yml"
    assert "api" in services, "api service must be defined in docker-compose.yml"

    pg_service = services["postgres"]
    assert pg_service.get("image") == "postgres:16-alpine"
    assert "postgres_data:/var/lib/postgresql/data" in pg_service.get("volumes", [])
    assert pg_service.get("restart") == "unless-stopped"

    # Health check
    healthcheck = pg_service.get("healthcheck", {})
    assert "pg_isready" in " ".join(healthcheck.get("test", []))

    # Port restriction to localhost
    ports = pg_service.get("ports", [])
    assert any("127.0.0.1:5432" in str(p) for p in ports)

    # API dependency on postgres health and container network host
    api_service = services["api"]
    api_depends_on = api_service.get("depends_on", {})
    assert "postgres" in api_depends_on
    assert api_depends_on["postgres"].get("condition") == "service_healthy"
    api_env = api_service.get("environment", [])
    assert "POSTGRES_HOST=postgres" in api_env, "API inside compose must resolve postgres container host"

    # Password configuration must require explicit secret and avoid predictable fallbacks
    pg_env = pg_service.get("environment", {})
    assert ":?" in pg_env.get("POSTGRES_PASSWORD", ""), "POSTGRES_PASSWORD must require explicit setting"

    # Named volume definition
    volumes = compose_data.get("volumes", {})
    assert "postgres_data" in volumes


@pytest.mark.integration
def test_backward_compatibility_sqlite_unaffected():
    """Verify that existing SQLite storage operations remain completely intact."""
    test_db = settings.DB_PATH
    init_db(test_db)

    # Log request in SQLite
    req_id = log_request(
        prompt="Test prompt for SQLite backward compatibility",
        tier=1,
        model_id="gpt-4o-mini",
        provider="openai",
        input_tokens=10,
        output_tokens=20,
        cost_usd=0.0001,
        latency_ms=150.0,
    )
    assert req_id > 0

    # Read from SQLite
    with get_connection(test_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, model_id, cost_usd FROM request_log WHERE id = ?", (req_id,))
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == req_id
        assert row[1] == "gpt-4o-mini"
        assert row[2] == 0.0001

    # Compute stats
    stats = compute_stats()
    assert stats.total_requests == 1
    assert stats.total_cost_usd == 0.0001


@pytest.mark.integration
@pytest.mark.live_service
def test_verify_postgres_cli_script_execution():
    """Verify that scripts/verify_postgres.py executes without crashing."""
    result = subprocess.run(
        [sys.executable, "scripts/verify_postgres.py"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    # Output must contain the diagnostic target banner
    assert "Target PostgreSQL:" in result.stdout or "Target PostgreSQL:" in result.stderr
    assert "Testing connection..." in result.stdout
    # Exit code is 0 (if live PG running) or 1 (if no PG running)
    assert result.returncode in (0, 1)
