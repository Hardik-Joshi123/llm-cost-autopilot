"""Alembic environment configuration for LLM Cost Autopilot.

Loads database configuration securely from application settings without exposing
passwords in version-controlled configuration files.
"""

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# Ensure project root & src are in sys.path
project_root = Path(__file__).resolve().parents[4]
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.idempotency_models import RequestReplay
from llm_cost_router.database.budget_models import Reservation
from llm_cost_router.database.budget_policy_models import BudgetWarningEvent
from llm_cost_router.database.learning_models import LearningRequest
from llm_cost_router.database.adaptive_models import PolicyVersion
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.security_models import SecurityEvent
from llm_cost_router.database.session import create_database_url
from llm_cost_router.settings import get_settings

# Alembic Config object
config = getattr(context, "config", None)

# Interpret the config file for Python logging if present.
if (
    config is not None
    and config.config_file_name is not None
    and config.attributes.get("configure_logger", True)
):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Model metadata for autogenerate support
target_metadata = BackgroundJob.metadata
assert target_metadata is ProviderCall.metadata is RequestReplay.metadata is Reservation.metadata is BudgetWarningEvent.metadata
assert target_metadata is LearningRequest.metadata is PolicyVersion.metadata is RequestOwner.metadata
assert target_metadata is SecurityEvent.metadata


def get_url() -> str:
    """Retrieve full PostgreSQL database URL securely from application settings."""
    url = create_database_url(get_settings(), mask_password=False)
    if hasattr(url, "render_as_string"):
        return url.render_as_string(hide_password=False)
    return str(url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    Configures the context with just a URL and not an Engine.
    Calls to context.execute() emit SQL to stdout.
    """
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    Creates an Engine and associates a connection with the context.
    Ensures safe transactional execution and deterministic cleanup.
    """
    supplied_connection = config.attributes.get("connection") if config else None
    if supplied_connection is not None:
        context.configure(connection=supplied_connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    configuration = config.get_section(config.config_ini_section, {}) if config else {}
    configuration["sqlalchemy.url"] = get_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()

    connectable.dispose()


if config is not None:
    if context.is_offline_mode():
        run_migrations_offline()
    else:
        run_migrations_online()

