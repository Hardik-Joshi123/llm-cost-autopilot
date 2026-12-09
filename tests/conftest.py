"""Shared pytest fixtures, isolation mechanisms, and resource cleanup for LLM Cost Autopilot."""

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event

from llm_cost_router import settings
from llm_cost_router.cache.redis import close_redis_client
from llm_cost_router.database.session import dispose_engine
from llm_cost_router.database.session import get_session_factory
from llm_cost_router.cost.ledger import ProviderCallLedger


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    """Point every test at a throwaway SQLite file instead of data/router.db.

    Guarantees that test data cannot overwrite or mutate real application data.
    Updates both module-level DB_PATH and the active Settings singleton.
    """
    isolated_db_path = tmp_path / "test_router.db"
    monkeypatch.setattr(settings, "DB_PATH", isolated_db_path)
    monkeypatch.setattr(settings._settings, "db_path", isolated_db_path)


@pytest.fixture(autouse=True)
def _cleanup_test_resources():
    """Ensure connections, pools, and singletons are cleanly closed after each test."""
    yield
    close_redis_client()
    dispose_engine()


@pytest.fixture
def ledger(tmp_path):
    """Run the real migration against an isolated SQLite compatibility database."""
    engine = create_engine(f"sqlite:///{tmp_path / 'ledger.db'}")

    @event.listens_for(engine, "connect")
    def enforce_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    config = Config(str(settings.PROJECT_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield ProviderCallLedger(get_session_factory(engine))
    finally:
        engine.dispose()
