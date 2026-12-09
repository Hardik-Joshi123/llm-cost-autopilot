"""Redis connection management, lifecycle ownership, and health verification.

Provides safe, credential-sanitized connection handling and connectivity
diagnostics for the LLM Cost Autopilot infrastructure.
"""

import threading
import time
from dataclasses import dataclass
from typing import Any

import redis

from llm_cost_router.observability import get_logger, redact_sensitive_text
from llm_cost_router.settings import Settings, get_settings

logger = get_logger("cache.redis")


@dataclass(frozen=True)
class RedisConnectionStatus:
    """Diagnostic status result of a Redis connection check."""

    is_connected: bool
    host: str
    port: int
    db: int
    latency_ms: float | None = None
    server_version: str | None = None
    error: str | None = None


def sanitize_redis_error(error_msg: str, password: str | None = None) -> str:
    """Sanitize Redis error messages to prevent password or credential leakage.

    Removes explicit passwords, masks URLs containing credentials, and redacts sensitive patterns.
    """
    if not error_msg:
        return "Unknown Redis error."
    sanitized = redact_sensitive_text(str(error_msg))
    if password and password in sanitized:
        sanitized = sanitized.replace(password, "[REDACTED]")
    return sanitized.strip()


_redis_pool: redis.ConnectionPool | None = None
_redis_client: redis.Redis | None = None
_pool_lock = threading.RLock()


def get_redis_pool(settings: Settings | None = None) -> redis.ConnectionPool:
    """Return the shared Redis connection pool, initializing it lazily if necessary."""
    global _redis_pool
    if _redis_pool is None:
        with _pool_lock:
            if _redis_pool is None:
                cfg = settings or get_settings()
                params = cfg.get_redis_connection_params()
                _redis_pool = redis.ConnectionPool(
                    host=params["host"],
                    port=params["port"],
                    db=params["db"],
                    password=params.get("password"),
                    socket_connect_timeout=params.get("socket_connect_timeout", 5.0),
                    socket_timeout=params.get("socket_timeout", 5.0),
                    connection_class=redis.SSLConnection if params.get("ssl", False) else redis.Connection,
                    max_connections=10,
                )
    return _redis_pool


def get_redis_client(settings: Settings | None = None) -> redis.Redis:
    """Return the shared Redis client instance, initializing lazily if necessary."""
    global _redis_client
    if _redis_client is None:
        pool = get_redis_pool(settings)
        with _pool_lock:
            if _redis_client is None:
                _redis_client = redis.Redis(connection_pool=pool)
    return _redis_client


def close_redis_client() -> None:
    """Deterministically close the shared Redis client and disconnect connection pool."""
    global _redis_client, _redis_pool
    with _pool_lock:
        if _redis_client is not None:
            try:
                _redis_client.close()
            except Exception:  # noqa: BLE001
                logger.debug("Exception while closing Redis client.")
            _redis_client = None
        if _redis_pool is not None:
            try:
                _redis_pool.disconnect()
            except Exception:  # noqa: BLE001
                logger.debug("Exception while disconnecting Redis pool.")
            _redis_pool = None


def verify_redis_connection(
    settings: Settings | None = None,
    timeout: float | None = None,
    client: Any = None,
) -> RedisConnectionStatus:
    """Verify Redis operational connectivity via live PING and optional server INFO lookup.

    Args:
        settings: Optional Settings instance. Defaults to singleton settings.
        timeout: Optional override for connection and socket timeouts.
        client: Optional pre-configured Redis client (e.g. for testing).

    Returns:
        RedisConnectionStatus with connection outcome, latency, server version, and sanitized errors.
    """
    cfg = settings or get_settings()
    host = cfg.redis_host
    port = cfg.redis_port
    db = cfg.redis_db
    raw_pw = cfg.get_secret_value("redis_password")

    start_time = time.perf_counter()
    target_client = client
    should_close = False

    try:
        if target_client is None:
            should_close = True
            params = cfg.get_redis_connection_params()
            connect_timeout = timeout if timeout is not None else params["socket_connect_timeout"]
            socket_timeout = timeout if timeout is not None else params["socket_timeout"]
            target_client = redis.Redis(
                host=params["host"],
                port=params["port"],
                db=params["db"],
                password=params.get("password"),
                socket_connect_timeout=connect_timeout,
                socket_timeout=socket_timeout,
                ssl=params.get("ssl", False),
            )

        # 1. Execute live PING command
        ping_result = target_client.ping()
        if not ping_result:
            raise redis.exceptions.ConnectionError("Redis PING returned non-truthy response.")

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 2. Attempt safe server version lookup via INFO command
        server_version = "Unknown"
        try:
            info = target_client.info("server")
            if isinstance(info, dict):
                server_version = str(info.get("redis_version", "Unknown"))
        except Exception:  # noqa: BLE001
            # Handled gracefully if INFO command is unpermitted or unsupported
            logger.debug("Failed to retrieve Redis server INFO.")

        logger.info(
            "Redis connection verified successfully",
            extra={
                "host": host,
                "port": port,
                "db": db,
                "latency_ms": round(latency_ms, 2),
                "server_version": server_version,
            },
        )
        return RedisConnectionStatus(
            is_connected=True,
            host=host,
            port=port,
            db=db,
            latency_ms=round(latency_ms, 2),
            server_version=server_version,
        )
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = sanitize_redis_error(str(exc), raw_pw)
        logger.warning(
            "Redis connection attempt failed: %s",
            safe_msg,
            extra={"host": host, "port": port, "db": db},
        )
        return RedisConnectionStatus(
            is_connected=False,
            host=host,
            port=port,
            db=db,
            latency_ms=round(latency_ms, 2),
            error=safe_msg,
        )
    finally:
        if should_close and target_client is not None:
            try:
                target_client.close()
            except Exception:  # noqa: BLE001
                logger.debug("Error while closing verification Redis client.")
