"""Unit tests for SQLAlchemy 2.0 configuration, engine factory, and session lifecycle.

Validates typed DeclarativeBase, safe URL generation, password masking,
special character credential handling, session lifecycle context manager,
and engine disposal without unexpected database connections.
"""

from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from llm_cost_router.database import session as session_module
from llm_cost_router.database.base import (
    NAMING_CONVENTION,
    Base,
    InfrastructureBaseline,
)
from llm_cost_router.database.session import (
    check_sqlalchemy_connection,
    create_database_url,
    dispose_engine,
    get_db,
    get_db_session,
    get_engine,
    get_session_factory,
)
from llm_cost_router.settings import Settings

pytestmark = [pytest.mark.postgres]


@pytest.fixture(autouse=True)
def clean_engine_singleton():
    """Ensure engine singletons are disposed before and after every test."""
    dispose_engine()
    yield
    dispose_engine()


@pytest.mark.unit
def test_declarative_base_and_naming_convention():
    """Verify that centralized Base carries the approved standardized naming convention."""
    assert Base.metadata.naming_convention == NAMING_CONVENTION
    assert Base.metadata.naming_convention["pk"] == "pk_%(table_name)s"
    assert Base.metadata.naming_convention["uq"] == "uq_%(table_name)s_%(column_0_name)s"

    # Verify InfrastructureBaseline model
    table = InfrastructureBaseline.__table__
    assert table.name == "infrastructure_baseline"
    assert "component" in table.c
    assert "status" in table.c
    assert "created_at" in table.c
    assert "updated_at" in table.c

    instance = InfrastructureBaseline(component="test-comp", status="healthy")
    assert repr(instance) == "<InfrastructureBaseline(component='test-comp', status='healthy')>"


@pytest.mark.unit
def test_create_database_url_from_settings():
    """Verify URL creation from project settings matches configured host, port, user, and db."""
    cfg = Settings(
        postgres_host="pg-test-host",
        postgres_port=5433,
        postgres_db="test_autopilot_db",
        postgres_user="test_pg_user",
        postgres_password="secret_db_password_123",
        postgres_connect_timeout=8.0,
    )

    url = create_database_url(cfg, mask_password=False)
    assert isinstance(url, URL)
    assert url.drivername == "postgresql+psycopg2"
    assert url.username == "test_pg_user"
    assert url.password == "secret_db_password_123"
    assert url.host == "pg-test-host"
    assert url.port == 5433
    assert url.database == "test_autopilot_db"
    assert url.query.get("connect_timeout") == "8"


@pytest.mark.unit
def test_database_url_password_masking():
    """Verify that mask_password=True renders masked password ('***') preventing secret exposure."""
    cfg = Settings(
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="llm_cost_autopilot",
        postgres_user="postgres",
        postgres_password="top_secret_prod_pw_999",
    )

    masked_url = create_database_url(cfg, mask_password=True)
    assert isinstance(masked_url, str)
    assert "top_secret_prod_pw_999" not in masked_url
    assert "***" in masked_url
    assert "postgresql+psycopg2://postgres:***@localhost:5432/llm_cost_autopilot" in masked_url

    # Check Settings helper method
    settings_masked_url = cfg.get_postgres_sqlalchemy_url(mask_password=True)
    assert "top_secret_prod_pw_999" not in settings_masked_url
    assert "***" in settings_masked_url


@pytest.mark.unit
def test_database_url_handles_special_characters_safely():
    """Verify URL construction cleanly encodes complex passwords containing special characters."""
    complex_password = "p@ss:w/ord?#[]!$%^&*()_+"
    cfg = Settings(
        postgres_host="127.0.0.1",
        postgres_port=5432,
        postgres_db="db_test",
        postgres_user="user_test",
        postgres_password=complex_password,
    )

    url = create_database_url(cfg, mask_password=False)
    assert isinstance(url, URL)
    assert url.password == complex_password

    # URL render string contains properly percent-encoded characters where necessary
    rendered = url.render_as_string(hide_password=False)
    assert "user_test" in rendered
    # Password should be recovered intact by URL parser
    from sqlalchemy.engine import make_url

    parsed = make_url(rendered)
    assert parsed.password == complex_password


@pytest.mark.unit
def test_lazy_import_does_not_connect():
    """Verify that importing database modules never initiates an active database connection."""
    assert session_module._engine is None


@pytest.mark.unit
def test_get_engine_singleton_and_custom_options():
    """Verify centralized engine creation, singleton reuse, and disposal."""
    eng1 = get_engine()
    assert isinstance(eng1, Engine)
    assert eng1.dialect.name == "postgresql"

    # Reusing get_engine returns identical singleton instance
    eng2 = get_engine()
    assert eng1 is eng2

    # Disposing engine clears singleton
    dispose_engine()
    assert session_module._engine is None

    # Custom engine factory with NullPool
    custom_eng = get_engine(poolclass=NullPool)
    assert isinstance(custom_eng, Engine)
    assert isinstance(custom_eng.pool, NullPool)
    custom_eng.dispose()


@pytest.mark.unit
def test_session_factory_configuration():
    """Verify sessionmaker creates sessions with SQLAlchemy 2.0 transactional standards."""
    mock_engine = MagicMock(spec=Engine)
    factory = get_session_factory(engine=mock_engine)

    assert isinstance(factory, type(get_session_factory()))
    assert factory.kw.get("autocommit") is False
    assert factory.kw.get("autoflush") is False
    assert factory.kw.get("expire_on_commit") is False


@pytest.mark.integration
def test_get_db_session_lifecycle_success():
    """Verify context manager commits transaction and closes session on clean exit."""
    mock_session = MagicMock(spec=Session)
    mock_factory = MagicMock(return_value=mock_session)

    with get_db_session(session_factory=mock_factory) as session:
        assert session is mock_session
        session.execute(text("SELECT 1;"))

    mock_session.commit.assert_called_once()
    mock_session.rollback.assert_not_called()
    mock_session.close.assert_called_once()


@pytest.mark.integration
def test_get_db_session_lifecycle_rollback_on_error():
    """Verify context manager rolls back transaction and closes session on exception."""
    mock_session = MagicMock(spec=Session)
    mock_factory = MagicMock(return_value=mock_session)

    with (
        pytest.raises(RuntimeError, match="Simulated query crash"),
        get_db_session(session_factory=mock_factory) as session,
    ):
        assert session is mock_session
        raise RuntimeError("Simulated query crash")

    mock_session.commit.assert_not_called()
    mock_session.rollback.assert_called_once()
    mock_session.close.assert_called_once()


@pytest.mark.unit
def test_fastapi_get_db_dependency():
    """Verify FastAPI get_db dependency yields active session with guaranteed close."""
    mock_session = MagicMock(spec=Session)
    mock_factory = MagicMock(return_value=mock_session)

    with patch("llm_cost_router.database.session.get_session_factory", return_value=mock_factory):
        generator = get_db()
        session = next(generator)
        assert session is mock_session

        # Exhaust generator to simulate request termination
        with pytest.raises(StopIteration):
            next(generator)

    mock_session.commit.assert_called_once()
    mock_session.close.assert_called_once()


@pytest.mark.unit
def test_check_sqlalchemy_connection_mocked():
    """Verify check_sqlalchemy_connection probe executes SELECT version(); and records status."""
    mock_engine = MagicMock(spec=Engine)
    mock_conn = MagicMock()
    mock_result = MagicMock()
    mock_result.fetchone.return_value = ["PostgreSQL 16.3 on x86_64-pc-linux-gnu"]
    mock_conn.execute.return_value = mock_result
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    cfg = Settings(
        postgres_host="mock-host",
        postgres_port=5432,
        postgres_db="mock_db",
        postgres_user="mock_user",
        postgres_password="mock_password",
    )

    status = check_sqlalchemy_connection(engine=mock_engine, settings=cfg)
    assert status.is_connected is True
    assert status.host == "mock-host"
    assert status.port == 5432
    assert status.database == "mock_db"
    assert status.server_version == "PostgreSQL 16.3 on x86_64-pc-linux-gnu"
    assert status.latency_ms >= 0.0
    assert status.error is None


@pytest.mark.unit
def test_check_sqlalchemy_connection_failure_sanitizes_credentials():
    """Verify connection failure produces sanitized diagnostics without leaking credentials."""
    mock_engine = MagicMock(spec=Engine)
    raw_secret = "super_classified_pg_password_888"
    mock_engine.connect.side_effect = Exception(
        f"could not connect to server at 'localhost': password '{raw_secret}' failed"
    )

    cfg = Settings(
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="secure_db",
        postgres_user="postgres",
        postgres_password=raw_secret,
    )

    status = check_sqlalchemy_connection(engine=mock_engine, settings=cfg)
    assert status.is_connected is False
    assert raw_secret not in str(status.error)
    assert "[REDACTED]" in str(status.error)
