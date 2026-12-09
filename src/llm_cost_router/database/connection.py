"""PostgreSQL connection management and health verification.

Provides safe, credential-sanitized connection handling and connectivity
diagnostics for the LLM Cost Autopilot infrastructure.
"""

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

try:
    import psycopg2
    from psycopg2 import Error as PsycopgError
    from psycopg2 import OperationalError
    _PSYCOPG2_AVAILABLE = True
except ImportError:  # pragma: no cover
    psycopg2 = None
    OperationalError = Exception
    PsycopgError = Exception
    _PSYCOPG2_AVAILABLE = False

from llm_cost_router.observability import get_logger, redact_sensitive_text
from llm_cost_router.settings import Settings, get_settings

logger = get_logger("database.connection")


@dataclass(frozen=True)
class PostgresConnectionStatus:
    """Diagnostic status result of a PostgreSQL connection check."""

    is_connected: bool
    host: str
    port: int
    database: str
    latency_ms: float | None = None
    server_version: str | None = None
    error: str | None = None


def sanitize_postgres_error(error_msg: str, password: str | None = None) -> str:
    """Sanitize PostgreSQL error message to prevent password or credential leakage.

    Removes explicit passwords, masks common credential patterns, and ensures
    clean diagnostics for client and log consumers.
    """
    if not error_msg:
        return "Unknown PostgreSQL connection error."
    sanitized = redact_sensitive_text(str(error_msg))
    if password and password in sanitized:
        sanitized = sanitized.replace(password, "[REDACTED]")
    return sanitized.strip()


@contextmanager
def get_postgres_connection(
    settings: Settings | None = None,
    connect_timeout: float | None = None,
) -> Generator[Any, None, None]:
    """Context manager yielding an active psycopg2 connection, ensuring cleanup on exit.

    Args:
        settings: Optional Settings instance. Defaults to singleton settings.
        connect_timeout: Optional override for connection timeout in seconds.

    Yields:
        Active psycopg2 connection.

    Raises:
        RuntimeError: If psycopg2 driver is not installed.
        OperationalError / PsycopgError: On connection failure, with sanitized error messaging.
    """
    if not _PSYCOPG2_AVAILABLE:
        raise RuntimeError("PostgreSQL driver 'psycopg2' is not installed.")

    cfg = settings or get_settings()
    params = cfg.get_postgres_connection_params()
    if connect_timeout is not None:
        params["connect_timeout"] = max(1, int(connect_timeout))

    raw_pw = cfg.get_secret_value("postgres_password")
    conn = None
    try:
        conn = psycopg2.connect(**params)
        yield conn
    except (PsycopgError, OSError) as exc:
        safe_msg = sanitize_postgres_error(str(exc), raw_pw)
        logger.warning(
            "PostgreSQL connection attempt failed",
            extra={
                "host": cfg.postgres_host,
                "port": cfg.postgres_port,
                "database": cfg.postgres_db,
                "error": safe_msg,
            },
        )
        raise OperationalError(safe_msg) from None
    finally:
        if conn is not None:
            try:
                conn.close()
            except (PsycopgError, OSError) as close_exc:
                safe_close_err = sanitize_postgres_error(str(close_exc), raw_pw)
                logger.debug(
                    "Error while closing PostgreSQL connection: %s",
                    safe_close_err,
                )


def verify_postgres_connection(
    settings: Settings | None = None,
    timeout: float = 3.0,
) -> PostgresConnectionStatus:
    """Verify PostgreSQL connectivity by attempting connection and executing 'SELECT version();'.

    Args:
        settings: Optional Settings instance. Defaults to singleton settings.
        timeout: Maximum connection timeout in seconds.

    Returns:
        PostgresConnectionStatus with connection outcome, latency, and sanitized diagnostics.
    """
    cfg = settings or get_settings()
    host = cfg.postgres_host
    port = cfg.postgres_port
    database = cfg.postgres_db

    if not _PSYCOPG2_AVAILABLE:
        return PostgresConnectionStatus(
            is_connected=False,
            host=host,
            port=port,
            database=database,
            error="PostgreSQL driver 'psycopg2' is not available.",
        )

    start_time = time.perf_counter()
    raw_pw = cfg.get_secret_value("postgres_password")
    try:
        with get_postgres_connection(cfg, connect_timeout=timeout) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT version();")
                row = cursor.fetchone()
                version = row[0] if row else "Unknown"

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info(
                "PostgreSQL connection verified successfully",
                extra={
                    "host": host,
                    "port": port,
                    "database": database,
                    "latency_ms": round(latency_ms, 2),
                },
            )
            return PostgresConnectionStatus(
                is_connected=True,
                host=host,
                port=port,
                database=database,
                latency_ms=round(latency_ms, 2),
                server_version=str(version),
            )
    except (PsycopgError, OSError, RuntimeError, ValueError) as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = sanitize_postgres_error(str(exc), raw_pw)
        return PostgresConnectionStatus(
            is_connected=False,
            host=host,
            port=port,
            database=database,
            latency_ms=round(latency_ms, 2),
            error=safe_msg,
        )
