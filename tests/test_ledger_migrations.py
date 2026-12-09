"""Migration re-entry and optional isolated PostgreSQL ledger verification."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import os
from threading import Barrier
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from llm_cost_router import settings
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.session import get_session_factory
from test_provider_call_ledger import make_original


def migrate(engine, revision, *, downgrade=False):
    config = Config(str(settings.PROJECT_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        operation = command.downgrade if downgrade else command.upgrade
        operation(config, revision)


def test_ledger_migration_repeat_downgrade_and_reupgrade_on_isolated_sqlite(ledger):
    with ledger.sessions() as session:
        engine = session.get_bind()
    identity, attempt = make_original(ledger)
    ledger.mark_dispatched(attempt)
    ledger.finalize(attempt, AttemptEvidence(status="cancelled"))
    migrate(engine, "head")
    assert ledger.snapshot(identity)[1][0].status == "cancelled"
    migrate(engine, "001_initial_schema", downgrade=True)
    assert set(inspect(engine).get_table_names()) == {"alembic_version", "infrastructure_baseline"}
    migrate(engine, "head")
    assert ledger.snapshot(identity) is None
    assert {"requests", "provider_calls"} <= set(inspect(engine).get_table_names())


@pytest.mark.live_service
def test_ledger_against_disposable_postgresql_schema_only():
    dsn = os.environ.get("B06_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("No explicitly authorized PostgreSQL test target (B06_TEST_POSTGRES_DSN).")
    url = make_url(dsn)
    if url.get_backend_name() != "postgresql":
        pytest.fail("B06_TEST_POSTGRES_DSN must identify PostgreSQL.")
    schema = f"b06_test_{uuid4().hex}"
    admin = create_engine(url)
    engine = None
    schema_created = False
    try:
        with admin.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        schema_created = True
        engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
        migrate(engine, "head")
        migrate(engine, "head")
        ledger = ProviderCallLedger(get_session_factory(engine))
        identity, attempt = make_original(ledger)
        other, _ = make_original(ledger)
        assert other != identity
        ledger.mark_dispatched(attempt)
        barrier = Barrier(2)

        def finalize(amount):
            barrier.wait(timeout=5)
            terminal = AttemptEvidence(status="completed", charge_status="calculated", total=Decimal(amount), currency="USD")
            try:
                ledger.finalize(attempt, terminal)
                return terminal
            except LedgerConflict:
                return None

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(finalize, ["0.000000000000000000123456789", "0.000000000000000000123456788"]))
        winner = next(result for result in results if result is not None)
        assert results.count(None) == 1
        ledger.finalize(attempt, winner)
        with pytest.raises(IntegrityError), ledger.sessions.begin() as session:
            call = session.get(ProviderCall, attempt)
            call.request_id = uuid4()
        engine.dispose()
        fresh = ProviderCallLedger(get_session_factory(engine))
        row = fresh.snapshot(identity)[1][0]
        assert AttemptEvidence.model_validate(row.evidence) == winner
        assert len(fresh.snapshot(other)[1]) == 1
        migrate(engine, "001_initial_schema", downgrade=True)
        assert set(inspect(engine).get_table_names()) == {"alembic_version", "infrastructure_baseline"}
        migrate(engine, "head")
        assert fresh.snapshot(identity) is None
    finally:
        if engine is not None:
            engine.dispose()
        try:
            if schema_created:
                with admin.begin() as connection:
                    connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        finally:
            admin.dispose()
