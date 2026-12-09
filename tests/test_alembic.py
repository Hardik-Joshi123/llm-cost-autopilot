"""Unit tests for Alembic migration infrastructure and configuration.

Validates that alembic.ini contains no hardcoded credentials, that migrations
point to centralized metadata, and that offline SQL migration scripts execute cleanly.
"""

import io
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest

from llm_cost_router.database.base import Base
from llm_cost_router.settings import Settings, get_settings

pytestmark = [pytest.mark.unit, pytest.mark.alembic]


def test_alembic_ini_configuration_and_security():
    """Verify alembic.ini points to the correct migrations location and excludes credentials."""
    project_root = get_settings().project_root
    ini_path = project_root / "alembic.ini"
    assert ini_path.exists(), "alembic.ini must exist at project root"

    ini_content = ini_path.read_text(encoding="utf-8")

    # Confirm no hardcoded database URLs or passwords
    assert "postgresql://" not in ini_content
    assert "password=" not in ini_content.lower()

    # Load into Alembic Config object
    config = Config(str(ini_path))
    script_loc = config.get_main_option("script_location")
    assert script_loc == "src/llm_cost_router/database/migrations"


def test_alembic_script_directory_and_revisions():
    """Verify Alembic script directory discovers initial baseline revision."""
    project_root = get_settings().project_root
    config = Config(str(project_root / "alembic.ini"))
    script_dir = ScriptDirectory.from_config(config)

    heads = script_dir.get_heads()
    assert heads == ["013_security_audit_and_retention"]
    assert script_dir.get_revision(heads[0]).down_revision == "012_identity_rbac_tenants"
    assert script_dir.get_revision("012_identity_rbac_tenants").down_revision == "011_adaptive_policy_versions"
    assert script_dir.get_revision("011_adaptive_policy_versions").down_revision == "010_learning_evidence"
    assert script_dir.get_revision("010_learning_evidence").down_revision == "009_budget_policies"
    assert script_dir.get_revision("009_budget_policies").down_revision == "008_budgets"
    assert script_dir.get_revision("008_budgets").down_revision == "007_idempotency"
    assert script_dir.get_revision("007_idempotency").down_revision == "006_background_jobs"
    assert script_dir.get_revision("006_background_jobs").down_revision == "005_quality_evaluations"
    assert script_dir.get_revision("005_quality_evaluations").down_revision == "004_routing_decisions"
    assert script_dir.get_revision("004_routing_decisions").down_revision == "003_cost_reconciliation"
    assert script_dir.get_revision("003_cost_reconciliation").down_revision == "002_provider_call_ledger"
    assert script_dir.get_revision("002_provider_call_ledger").down_revision == "001_initial_schema"

    rev = script_dir.get_revision("001_initial_schema")
    assert rev is not None
    assert rev.down_revision is None
    assert "Initial infrastructure baseline migration" in rev.doc


def test_centralized_metadata_has_infrastructure_baseline():
    """Verify that centralized Base.metadata includes the infrastructure baseline model."""
    assert "infrastructure_baseline" in Base.metadata.tables
    table = Base.metadata.tables["infrastructure_baseline"]
    assert table.c.component is not None
    assert table.c.status is not None


def test_alembic_offline_sql_generation():
    """Verify Alembic can generate valid offline DDL without an active database connection."""
    project_root = get_settings().project_root
    config = Config(str(project_root / "alembic.ini"))

    output_stream = io.StringIO()
    with patch("sys.stdout", output_stream):
        command.upgrade(config, "head", sql=True)

    sql_output = output_stream.getvalue()
    assert "CREATE TABLE alembic_version" in sql_output
    assert "CREATE TABLE infrastructure_baseline" in sql_output
    assert "CREATE TABLE requests" in sql_output
    assert "CREATE TABLE provider_calls" in sql_output
    assert "CREATE TABLE reconciliation_records" in sql_output
    assert "CREATE TABLE routing_decisions" in sql_output
    assert "CREATE TABLE quality_evaluations" in sql_output
    assert "CREATE TABLE background_jobs" in sql_output
    assert "CREATE TABLE fallback_decisions" in sql_output
    assert "CREATE TABLE request_idempotency_records" in sql_output
    assert "CREATE TABLE verification_job_steps" in sql_output
    assert "CREATE TABLE budget_reservations" in sql_output
    assert "CREATE TABLE budget_warning_events" in sql_output
    assert "CREATE TABLE budget_routing_records" in sql_output
    assert "CREATE TABLE feedback_records" in sql_output
    assert "CREATE TABLE routing_adaptive_decisions" in sql_output
    assert "CREATE TABLE request_tenant_ownership" in sql_output
    assert "CONSTRAINT fk_reservation_attempt" in sql_output
    assert "uq_provider_calls_escalation" in sql_output
    assert 'DROP CONSTRAINT IF EXISTS "ck_provider_calls_`provider_call_purpose`"' in sql_output
    assert "INSERT INTO alembic_version" in sql_output
    assert "001_initial_schema" in sql_output


def test_alembic_env_loads_url_from_settings():
    """Verify env.py extracts URL dynamically from Settings."""
    from llm_cost_router.database.migrations.env import get_url

    test_settings = Settings(
        postgres_host="alembic-custom-host",
        postgres_port=5434,
        postgres_db="alembic_test_db",
        postgres_user="alembic_user",
        postgres_password="alembic_secure_pw",
    )

    with patch("llm_cost_router.database.migrations.env.get_settings", return_value=test_settings):
        resolved_url = get_url()
        assert "alembic-custom-host" in resolved_url
        assert "5434" in resolved_url
        assert "alembic_test_db" in resolved_url
        assert "alembic_user" in resolved_url
        assert "alembic_secure_pw" in resolved_url
