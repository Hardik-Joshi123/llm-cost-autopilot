"""Unit and integration tests for Redis configuration, client lifecycle, and health verification.

Validates settings validation, lazy client initialization, connection pooling,
error sanitization, health-check probes, CLI tooling, and Docker Compose readiness.
"""

import io
from unittest.mock import MagicMock, patch

import pytest
import redis
import yaml

from llm_cost_router.cache import (
    RedisConnectionStatus,
    close_redis_client,
    get_redis_client,
    get_redis_pool,
    sanitize_redis_error,
    verify_redis_connection,
)
from llm_cost_router.cache import redis as redis_module
from llm_cost_router.settings import Settings, get_settings, reload_settings

pytestmark = [pytest.mark.redis]


@pytest.fixture(autouse=True)
def cleanup_redis_state():
    """Ensure Redis singleton pool and client are cleaned up before and after each test."""
    close_redis_client()
    yield
    close_redis_client()


# ==============================================================================
# 1. Configuration & Settings Tests
# ==============================================================================


@pytest.mark.unit
def test_default_redis_settings():
    """Verify default Redis settings initialization."""
    s = Settings()
    assert s.redis_host == "localhost"
    assert s.redis_port == 6379
    assert s.redis_db == 0
    assert s.redis_password is None
    assert s.redis_connect_timeout == 5.0
    assert s.redis_socket_timeout == 5.0
    assert s.redis_ssl is False
    assert s.get_redis_url(mask_password=True) == "redis://localhost:6379/0"
    assert s.get_redis_url(mask_password=False) == "redis://localhost:6379/0"


@pytest.mark.unit
def test_redis_environment_variable_overrides(monkeypatch):
    """Verify environment variables correctly override Redis settings."""
    monkeypatch.setenv("REDIS_HOST", "redis.internal.net")
    monkeypatch.setenv("REDIS_PORT", "6380")
    monkeypatch.setenv("REDIS_DB", "2")
    monkeypatch.setenv("REDIS_PASSWORD", "custom-secret-pw")
    monkeypatch.setenv("REDIS_CONNECT_TIMEOUT", "8.5")
    monkeypatch.setenv("REDIS_SOCKET_TIMEOUT", "6.5")
    monkeypatch.setenv("REDIS_SSL", "true")

    s = Settings()
    assert s.redis_host == "redis.internal.net"
    assert s.redis_port == 6380
    assert s.redis_db == 2
    assert s.get_secret_value("redis_password") == "custom-secret-pw"
    assert s.redis_connect_timeout == 8.5
    assert s.redis_socket_timeout == 6.5
    assert s.redis_ssl is True
    assert s.get_redis_url(mask_password=True) == "rediss://:***@redis.internal.net:6380/2"


@pytest.mark.unit
@pytest.mark.parametrize("invalid_port", [0, -1, 65536, 70000])
def test_invalid_redis_port_rejected(invalid_port):
    """Verify ports outside 1..65535 are rejected."""
    with pytest.raises(ValueError):
        Settings(redis_port=invalid_port)


@pytest.mark.unit
@pytest.mark.parametrize("invalid_db", [-1, 16, 100])
def test_invalid_redis_db_index_rejected(invalid_db):
    """Verify database indices outside 0..15 are rejected."""
    with pytest.raises(ValueError):
        Settings(redis_db=invalid_db)


@pytest.mark.unit
@pytest.mark.parametrize("invalid_timeout", [0.0, -1.0, -5.5])
def test_invalid_redis_timeouts_rejected(invalid_timeout):
    """Verify zero or negative timeouts are rejected."""
    with pytest.raises(ValueError):
        Settings(redis_connect_timeout=invalid_timeout)
    with pytest.raises(ValueError):
        Settings(redis_socket_timeout=invalid_timeout)


@pytest.mark.unit
def test_redis_password_masking_and_special_characters():
    """Verify passwords with special characters are safely escaped unmasked and hidden masked."""
    s = Settings(
        redis_host="127.0.0.1",
        redis_port=6379,
        redis_db=1,
        redis_password="p@$$w0rd/with?special#chars!",
    )
    masked_url = s.get_redis_url(mask_password=True)
    unmasked_url = s.get_redis_url(mask_password=False)

    assert "p@$$w0rd" not in masked_url
    assert "***" in masked_url
    assert masked_url == "redis://:***@127.0.0.1:6379/1"
    assert "p%40%24%24w0rd%2Fwith%3Fspecial%23chars%21" in unmasked_url


@pytest.mark.unit
def test_production_redis_password_validation():
    """Verify production rejects whitespace-only Redis passwords when configured."""
    with pytest.raises(ValueError, match="REDIS_PASSWORD cannot be empty or whitespace"):
        Settings(
            environment="production",
            debug=False,
            postgres_password="valid-pg-secret",
            redis_password="   ",
        )

    # Valid non-empty password is accepted
    valid_prod = Settings(
        environment="production",
        debug=False,
        postgres_password="valid-pg-secret",
        redis_password="valid-redis-secret",
    )
    assert valid_prod.get_secret_value("redis_password") == "valid-redis-secret"


@pytest.mark.unit
def test_settings_redis_password_empty_normalization_unauthenticated():
    """Verify unset, empty, and whitespace-only redis_password normalize to None, while valid secrets are preserved."""
    # 1. Unset password (default)
    s_unset = Settings(redis_password=None)
    assert s_unset.redis_password is None
    assert s_unset.get_secret_value("redis_password") is None
    assert s_unset.get_redis_url(mask_password=True) == "redis://localhost:6379/0"
    assert s_unset.get_redis_connection_params()["password"] is None

    # 2. Empty string password
    s_empty = Settings(redis_password="")
    assert s_empty.redis_password is None
    assert s_empty.get_secret_value("redis_password") is None
    assert s_empty.get_redis_url(mask_password=True) == "redis://localhost:6379/0"
    assert s_empty.get_redis_connection_params()["password"] is None

    # 3. Whitespace-only password (spaces, tabs, newlines)
    s_ws = Settings(redis_password="   \t \n  ")
    assert s_ws.redis_password is None
    assert s_ws.get_secret_value("redis_password") is None
    assert s_ws.get_redis_url(mask_password=True) == "redis://localhost:6379/0"
    assert s_ws.get_redis_connection_params()["password"] is None

    # 4. Password with leading/trailing spaces containing legitimate characters
    s_spaces = Settings(redis_password="  secret_with_spaces  ")
    assert s_spaces.get_secret_value("redis_password") == "  secret_with_spaces  "
    assert s_spaces.get_redis_url(mask_password=True) == "redis://:***@localhost:6379/0"
    assert s_spaces.get_redis_connection_params()["password"] == "  secret_with_spaces  "

    # 5. Standard valid password
    s_val = Settings(redis_password="valid-secret")
    assert s_val.get_secret_value("redis_password") == "valid-secret"
    assert s_val.get_redis_url(mask_password=True) == "redis://:***@localhost:6379/0"
    assert s_val.get_redis_connection_params()["password"] == "valid-secret"

    # 6. Password with special characters
    s_spec = Settings(redis_password="p@$$w0rd#special!%chars")
    assert s_spec.get_secret_value("redis_password") == "p@$$w0rd#special!%chars"
    assert s_spec.get_redis_url(mask_password=True) == "redis://:***@localhost:6379/0"
    assert s_spec.get_redis_connection_params()["password"] == "p@$$w0rd#special!%chars"


@pytest.mark.unit
def test_reload_settings_synchronizes_redis_exports(monkeypatch):
    """Verify reload_settings synchronizes top-level module exports for Redis."""
    monkeypatch.setenv("REDIS_HOST", "reloaded-redis-host")
    monkeypatch.setenv("REDIS_PORT", "6381")
    reloaded = reload_settings()

    from llm_cost_router import settings as sm
    assert sm.REDIS_HOST == "reloaded-redis-host"
    assert sm.REDIS_PORT == 6381
    assert reloaded.redis_host == "reloaded-redis-host"


# ==============================================================================
# 2. Client Lifecycle & Pool Ownership Tests
# ==============================================================================


@pytest.mark.unit
def test_lazy_import_does_not_connect():
    """Importing the cache module must not initiate any socket connections or create a pool."""
    assert redis_module._redis_client is None
    assert redis_module._redis_pool is None


@pytest.mark.unit
def test_get_redis_pool_and_client_singleton():
    """Verify connection pool and client instances are created lazily as singletons."""
    s = Settings(redis_host="custom-host", redis_port=6382, redis_db=3)
    pool = get_redis_pool(s)
    assert pool is not None
    assert pool.connection_kwargs["host"] == "custom-host"
    assert pool.connection_kwargs["port"] == 6382
    assert pool.connection_kwargs["db"] == 3

    # Idempotent retrieval
    pool2 = get_redis_pool(s)
    assert pool is pool2

    client = get_redis_client(s)
    assert client is not None
    assert client.connection_pool is pool

    client2 = get_redis_client(s)
    assert client is client2


@pytest.mark.unit
def test_close_redis_client_disposal_and_reinitialization():
    """Verify close_redis_client disconnects resources and allows clean recreation."""
    s = Settings(redis_host="localhost", redis_port=6379)
    client1 = get_redis_client(s)
    assert redis_module._redis_client is not None
    assert redis_module._redis_pool is not None

    close_redis_client()
    assert redis_module._redis_client is None
    assert redis_module._redis_pool is None

    # Clean reinitialization
    client2 = get_redis_client(s)
    assert client2 is not None
    assert client2 is not client1


# ==============================================================================
# 3. Health Checks & Diagnostics Tests (Mocked)
# ==============================================================================


@pytest.mark.unit
def test_verify_redis_connection_success():
    """Verify successful PING and INFO returns connected status with latency and version."""
    mock_client = MagicMock()
    mock_client.ping.return_value = True
    mock_client.info.return_value = {"redis_version": "7.2.4"}

    status = verify_redis_connection(client=mock_client)
    assert status.is_connected is True
    assert status.server_version == "7.2.4"
    assert status.latency_ms is not None
    assert status.latency_ms >= 0.0
    assert status.error is None
    mock_client.ping.assert_called_once()
    mock_client.info.assert_called_once_with("server")


@pytest.mark.unit
def test_verify_redis_connection_success_when_info_fails():
    """Verify that if INFO raises an exception (e.g., restricted permissions), health check still passes."""
    mock_client = MagicMock()
    mock_client.ping.return_value = True
    mock_client.info.side_effect = redis.exceptions.ResponseError("unknown command 'info'")

    status = verify_redis_connection(client=mock_client)
    assert status.is_connected is True
    assert status.server_version == "Unknown"
    assert status.latency_ms is not None
    assert status.error is None


@pytest.mark.unit
def test_verify_redis_connection_ping_returns_false():
    """Verify non-truthy PING response is treated as connection failure."""
    mock_client = MagicMock()
    mock_client.ping.return_value = False

    status = verify_redis_connection(client=mock_client)
    assert status.is_connected is False
    assert "non-truthy" in status.error.lower()


@pytest.mark.unit
def test_verify_redis_connection_connection_refused():
    """Verify ConnectionError returns disconnected status with sanitized diagnostics."""
    mock_client = MagicMock()
    mock_client.ping.side_effect = redis.exceptions.ConnectionError("Error 10061 connecting to 127.0.0.1:6379. No connection could be made.")

    status = verify_redis_connection(client=mock_client)
    assert status.is_connected is False
    assert "connecting to 127.0.0.1:6379" in status.error
    assert status.server_version is None


@pytest.mark.unit
def test_verify_redis_connection_timeout():
    """Verify TimeoutError returns disconnected status with sanitized diagnostics."""
    mock_client = MagicMock()
    mock_client.ping.side_effect = redis.exceptions.TimeoutError("Timeout connecting to server")

    status = verify_redis_connection(client=mock_client)
    assert status.is_connected is False
    assert "timeout" in status.error.lower()


@pytest.mark.unit
def test_verify_redis_connection_auth_failure_sanitizes_secret():
    """Verify AuthenticationError never leaks sensitive password in diagnostics."""
    test_settings = Settings(redis_password="super-secret-redis-password")
    mock_client = MagicMock()
    mock_client.ping.side_effect = redis.exceptions.AuthenticationError(
        "WRONGPASS invalid username-password pair with password super-secret-redis-password"
    )

    status = verify_redis_connection(settings=test_settings, client=mock_client)
    assert status.is_connected is False
    assert "super-secret-redis-password" not in status.error
    assert "[REDACTED]" in status.error


@pytest.mark.unit
def test_sanitize_redis_error_redaction():
    """Verify sanitize_redis_error removes passwords and masks secrets."""
    assert sanitize_redis_error("") == "Unknown Redis error."
    raw_err = "Auth failed for redis://:mysecrettoken123@redis.prod:6379/0"
    sanitized = sanitize_redis_error(raw_err, password="mysecrettoken123")
    assert "mysecrettoken123" not in sanitized


# ==============================================================================
# 4. Standalone CLI Script Tests
# ==============================================================================


@pytest.mark.unit
def test_verify_redis_cli_script_success():
    """Verify scripts/verify_redis.py outputs success details and exits with 0 on success."""
    script_path = get_settings().project_root / "scripts" / "verify_redis.py"
    assert script_path.exists(), "verify_redis.py script must exist"

    mock_status = RedisConnectionStatus(
        is_connected=True,
        host="localhost",
        port=6379,
        db=0,
        latency_ms=1.45,
        server_version="7.2.4",
    )

    from scripts import verify_redis

    with patch("scripts.verify_redis.verify_redis_connection", return_value=mock_status):
        output = io.StringIO()
        with patch("sys.stdout", output):
            ret = verify_redis.main()
        assert ret == 0
        txt = output.getvalue()
        assert "SUCCESS: Connected to Redis database 0 on localhost:6379" in txt
        assert "Server version: 7.2.4" in txt
        assert "Round-trip latency: 1.45 ms" in txt


@pytest.mark.unit
def test_verify_redis_cli_script_failure():
    """Verify scripts/verify_redis.py outputs failure details and exits with 1 on failure."""
    mock_status = RedisConnectionStatus(
        is_connected=False,
        host="localhost",
        port=6379,
        db=0,
        latency_ms=3.10,
        error="Connection refused",
    )

    from scripts import verify_redis

    with patch("scripts.verify_redis.verify_redis_connection", return_value=mock_status):
        output = io.StringIO()
        with patch("sys.stdout", output):
            ret = verify_redis.main()
        assert ret == 1
        txt = output.getvalue()
        assert "FAILED: Unable to connect to Redis database 0 on localhost:6379" in txt
        assert "Error: Connection refused" in txt


# ==============================================================================
# 5. Docker Compose Configuration Integrity Tests
# ==============================================================================


@pytest.mark.unit
def test_docker_compose_redis_service_configuration():
    """Verify docker-compose.yml defines Redis service with secure loopback binding and health check."""
    compose_path = get_settings().project_root / "docker-compose.yml"
    assert compose_path.exists()

    with compose_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    services = data.get("services", {})
    assert "redis" in services, "Redis service must be defined in docker-compose.yml"
    assert "postgres" in services, "PostgreSQL service must remain defined"
    assert "api" in services, "API service must be defined"

    redis_cfg = services["redis"]
    assert "redis:7.2-alpine" in redis_cfg.get("image", "")
    assert redis_cfg.get("restart") == "unless-stopped"

    # Ports must be loopback-bound for host safety
    ports = redis_cfg.get("ports", [])
    assert "127.0.0.1:6379:6379" in ports, "Redis port must be bound strictly to 127.0.0.1"

    # Environment
    env = redis_cfg.get("environment", {})
    assert "REDIS_PASSWORD" in env

    # Conditional Command & Health check
    cmd = redis_cfg.get("command", [])
    assert cmd[0] == "sh" and cmd[1] == "-c"
    assert "--requirepass" in cmd[2]

    hc = redis_cfg.get("healthcheck", {})
    test_cmd = hc.get("test", [])
    assert "CMD-SHELL" in test_cmd
    test_script = test_cmd[1] if len(test_cmd) > 1 else test_cmd[0]
    assert "redis-cli" in test_script
    assert "-a" in test_script
    assert "--no-auth-warning" in test_script

    # API configuration
    api_cfg = services["api"]
    api_env = api_cfg.get("environment", [])
    assert any("REDIS_HOST=redis" in str(e) for e in api_env)
    assert any("REDIS_PORT=6379" in str(e) for e in api_env)
    assert any("POSTGRES_HOST=postgres" in str(e) for e in api_env)

    # API dependencies
    deps = api_cfg.get("depends_on", {})
    assert "redis" in deps
    assert deps["redis"].get("condition") == "service_healthy"
    assert "postgres" in deps
    assert deps["postgres"].get("condition") == "service_healthy"


@pytest.mark.unit
def test_docker_compose_conditional_auth_logic():
    """Verify the shell logic used in Docker Compose command and health check for both modes."""
    compose_path = get_settings().project_root / "docker-compose.yml"
    with compose_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    redis_cfg = data["services"]["redis"]
    cmd_script = redis_cfg["command"][2]
    hc_script = redis_cfg["healthcheck"]["test"][1]

    # Verify both command and healthcheck strip whitespace before testing non-empty
    assert 'tr -d "[:space:]"' in cmd_script or "tr -d '[:space:]'" in cmd_script
    assert 'tr -d "[:space:]"' in hc_script or "tr -d '[:space:]'" in hc_script

    # Verify command script branches:
    # 1. When non-whitespace password is present -> exec redis-server --requirepass "$REDIS_PASSWORD"
    # 2. When password is empty or whitespace-only -> exec redis-server
    assert 'exec redis-server --requirepass "$$REDIS_PASSWORD"' in cmd_script
    assert 'exec redis-server' in cmd_script

    # Verify health check script branches:
    # 1. When non-whitespace password is present -> redis-cli -a "$REDIS_PASSWORD" --no-auth-warning ping
    # 2. When password is empty or whitespace-only -> redis-cli ping
    assert 'redis-cli -a "$$REDIS_PASSWORD" --no-auth-warning ping' in hc_script
    assert 'redis-cli ping' in hc_script

    # Verify matching behavioral contract:
    # For any candidate string, testing non-whitespace character presence matches Python Settings normalization
    test_cases = [
        ("", False),
        ("   ", False),
        (" \t \n ", False),
        ("valid_pass", True),
        ("  has_spaces_around  ", True),
        ("p@$$w0rd#", True),
    ]
    for pw, expected_auth in test_cases:
        # Shell logic simulation: stripped string non-empty
        stripped = "".join(c for c in pw if not c.isspace())
        is_auth_shell = len(stripped) > 0
        assert is_auth_shell == expected_auth

        # Python Settings contract in dev/test:
        s = Settings(redis_password=pw if pw else None)
        is_auth_py = s.get_secret_value("redis_password") is not None
        assert is_auth_py == expected_auth, f"Agreement failure for password: {pw!r}"


# ==============================================================================
# 6. Live External Service Tests (Optional / Environment-Dependent)
# ==============================================================================


@pytest.mark.integration
@pytest.mark.live_service
def test_redis_live_connection_probe():
    """Actual live connection attempt against the runtime environment.

    Demonstrates live Redis connectivity testing. If Redis is not active
    on localhost:6379, verifies that failure is safely caught, reported,
    and diagnostic error recorded.
    """
    cfg = Settings(redis_connect_timeout=1.0)
    status = verify_redis_connection(settings=cfg, timeout=1.0)

    assert isinstance(status, RedisConnectionStatus)
    assert status.host == cfg.redis_host
    assert status.port == cfg.redis_port
    assert status.db == cfg.redis_db

    if status.is_connected:
        assert status.server_version is not None
        assert status.error is None
    else:
        assert status.error is not None
        assert len(status.error) > 0

