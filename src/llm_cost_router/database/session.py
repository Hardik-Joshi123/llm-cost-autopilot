"""SQLAlchemy 2.0 engine, session factory, and connection lifecycle management.

Provides centralized engine creation, session dependencies, credential-sanitized
URL builders, and database health diagnostics for LLM Cost Autopilot.
"""

import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import Pool

from llm_cost_router.database.connection import (
    PostgresConnectionStatus,
    sanitize_postgres_error,
)
from llm_cost_router.observability import get_logger
from llm_cost_router.settings import Settings, get_settings

logger = get_logger(__name__)

# Module-level singletons for application lifecycle
_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def create_database_url(
    settings: Settings | None = None,
    mask_password: bool = False,
) -> URL | str:
    """Construct a typed SQLAlchemy URL using existing project settings.

    Uses URL.create to safely encode special characters in credentials
    (e.g., '@', ':', '/', '?', '#') and prevents unsafe string formatting.

    Args:
        settings: Application settings instance (defaults to get_settings()).
        mask_password: If True, returns masked string representation ('***').
                       If False, returns structured SQLAlchemy URL object.
    """
    cfg = settings or get_settings()
    raw_pw = cfg.get_secret_value("postgres_password")

    # Pass connection_timeout in query dictionary if greater than 0
    query_params: dict[str, Any] = {}
    if cfg.postgres_connect_timeout > 0:
        query_params["connect_timeout"] = str(max(1, int(cfg.postgres_connect_timeout)))

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=cfg.postgres_user,
        password=raw_pw,
        host=cfg.postgres_host,
        port=cfg.postgres_port,
        database=cfg.postgres_db,
        query=query_params,
    )

    if mask_password:
        return url.render_as_string(hide_password=True)
    return url


def get_engine(
    settings: Settings | None = None,
    url: URL | str | None = None,
    poolclass: type[Pool] | None = None,
    **kwargs: Any,
) -> Engine:
    """Return the centralized SQLAlchemy 2.0 Engine instance.

    Engine is created lazily on first access and cached for the process lifecycle.
    Importing this module never triggers an active database connection.

    Args:
        settings: Custom settings instance for testing or overrides.
        url: Direct SQLAlchemy URL or connection string (overrides settings).
        poolclass: Optional custom connection pool class (e.g. NullPool for testing).
        kwargs: Additional engine options (e.g. pool_size, max_overflow).
    """
    global _engine
    kwargs.setdefault("hide_parameters", True)

    # If caller specifies custom url or settings, create a dedicated engine
    if url is not None or settings is not None or poolclass is not None:
        target_url = url or create_database_url(settings=settings)
        engine_kwargs: dict[str, Any] = {
            "pool_pre_ping": kwargs.pop("pool_pre_ping", True),
            "pool_recycle": kwargs.pop("pool_recycle", 3600),
        }
        if poolclass is not None:
            engine_kwargs["poolclass"] = poolclass
        else:
            engine_kwargs["pool_size"] = kwargs.pop("pool_size", 5)
            engine_kwargs["max_overflow"] = kwargs.pop("max_overflow", 10)

        engine_kwargs.update(kwargs)
        return create_engine(target_url, **engine_kwargs)

    # Cached singleton engine
    if _engine is None:
        target_url = create_database_url()
        _engine = create_engine(
            target_url,
            pool_size=kwargs.get("pool_size", 5),
            max_overflow=kwargs.get("max_overflow", 10),
            pool_pre_ping=kwargs.get("pool_pre_ping", True),
            pool_recycle=kwargs.get("pool_recycle", 3600),
            **kwargs,
        )

    return _engine


def dispose_engine() -> None:
    """Dispose of the centralized engine connection pool and reset singletons.

    Ensures proper resource reclamation during application shutdown and test teardown.
    """
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
        _engine = None
    _session_factory = None


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Return a centralized sessionmaker configured for SQLAlchemy 2.0 conventions.

    Configured with autocommit=False, autoflush=False, and expire_on_commit=False.
    """
    global _session_factory
    if engine is not None:
        return sessionmaker(
            bind=engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    if _session_factory is None:
        eng = get_engine()
        _session_factory = sessionmaker(
            bind=eng,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    return _session_factory


@contextmanager
def get_db_session(
    session_factory: sessionmaker[Session] | None = None,
) -> Generator[Session, None, None]:
    """Context manager for SQLAlchemy database session lifecycle.

    Guarantees:
    - Automatic commit on clean context exit.
    - Automatic rollback if any exception occurs.
    - Guaranteed session close in finally block.
    """
    factory = session_factory or get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a managed SQLAlchemy session.

    Ensures that web request handlers obtain a session with deterministic cleanup.
    """
    with get_db_session() as session:
        yield session


def check_sqlalchemy_connection(
    engine: Engine | None = None,
    timeout: float | None = None,
    settings: Settings | None = None,
) -> PostgresConnectionStatus:
    """Verify live PostgreSQL connectivity via SQLAlchemy 2.0 Engine.

    Executes 'SELECT version();' through a managed connection context,
    capturing latency and version metadata while sanitizing any error output.
    """
    cfg = settings or get_settings()
    host = cfg.postgres_host
    port = cfg.postgres_port
    database = cfg.postgres_db
    raw_pw = cfg.get_secret_value("postgres_password")

    eng = engine or get_engine(settings=cfg)
    start_time = time.perf_counter()

    try:
        with eng.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            row = result.fetchone()
            version = row[0] if row else "Unknown"

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "SQLAlchemy connection verified successfully",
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
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = sanitize_postgres_error(str(exc), raw_pw)
        logger.error(
            "SQLAlchemy connectivity probe failed: %s",
            safe_msg,
            extra={"host": host, "port": port, "database": database},
        )
        return PostgresConnectionStatus(
            is_connected=False,
            host=host,
            port=port,
            database=database,
            latency_ms=round(latency_ms, 2),
            error=safe_msg,
        )
