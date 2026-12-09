"""Persist quality and delivery evidence and account escalation attempts."""

from collections.abc import Sequence
from importlib import import_module

from alembic import op
import sqlalchemy as sa

revision = "005_quality_evaluations"
down_revision = "004_routing_decisions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_PURPOSE = "ck_provider_calls_provider_call_purpose"
_PREDECESSOR = "ck_provider_calls_provider_call_retry_predecessor"
_CHILDREN = (
    ("reconciliation_records", "003_cost_reconciliation"),
    ("routing_decisions", "004_routing_decisions"),
)


def _expressions(enabled: bool) -> dict[str, str]:
    extra = ",'escalation'" if enabled else ""
    return {
        _PURPOSE: f"purpose IN ('original','retry','fallback','reference','judge','verification'{extra})",
        _PREDECESSOR: f"purpose NOT IN ('retry','fallback'{extra}) OR predecessor_id IS NOT NULL",
    }


def _change_purpose(enabled: bool) -> None:
    rules = _expressions(enabled)

    def legacy(name: str) -> str:
        base = "ck_provider_calls_"
        return base + "`" + name.removeprefix(base) + "`"

    if op.get_context().dialect.name != "sqlite":
        for name, statement in rules.items():
            # Revision 002 rendered literal backticks inside the quoted
            # names. Also accept an earlier deployment with plain names.
            for current in (legacy(name), name):
                op.execute(f'ALTER TABLE provider_calls DROP CONSTRAINT IF EXISTS "{current}"')
            op.create_check_constraint(op.f(name if enabled else legacy(name)), "provider_calls", statement)
        return
    # SQLite cannot alter these checks. Temporarily copy the two inbound
    # child tables, then replace the provider table with its original names,
    # keys and rows while foreign key enforcement remains on.
    bind = op.get_bind()
    reflected = sa.Table("provider_calls", sa.MetaData(), autoload_with=bind)
    for constraint in list(reflected.constraints):
        if constraint.name and constraint.name.replace("`", "") in rules:
            reflected.constraints.remove(constraint)
    for name, text in rules.items():
        reflected.append_constraint(sa.CheckConstraint(text, name=name if enabled else legacy(name)))
    for table, _ in _CHILDREN:
        op.execute(f"CREATE TEMP TABLE _b14_backup_{table} AS SELECT * FROM {table}")
        op.drop_table(table)
    op.rename_table("provider_calls", "_b14_previous_calls")
    bind.execute(sa.schema.CreateTable(reflected))
    op.execute("INSERT INTO provider_calls SELECT * FROM _b14_previous_calls ORDER BY sequence")
    op.drop_table("_b14_previous_calls")
    for table, migration in _CHILDREN:
        import_module(f"llm_cost_router.database.migrations.versions.{migration}").upgrade()
        op.execute(f"INSERT INTO {table} SELECT * FROM _b14_backup_{table}")
        op.execute(f"DROP TABLE _b14_backup_{table}")


def upgrade() -> None:
    _change_purpose(True)
    where = sa.text("purpose = 'escalation'")
    op.create_index("uq_provider_calls_escalation", "provider_calls", ["request_id"], unique=True,
                    sqlite_where=where, postgresql_where=where)
    op.create_table(
        "quality_evaluations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("request_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("related_attempt_id", sa.Uuid()),
        sa.Column("routing_decision_id", sa.Uuid()),
        sa.Column("slot", sa.String(24), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("native_model", sa.String(160), nullable=False),
        sa.Column("method", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_quality_evaluations")),
        sa.ForeignKeyConstraint(["request_id"], ["requests.id"], name=op.f("fk_quality_evaluations_request_id_requests")),
        sa.ForeignKeyConstraint(["routing_decision_id"], ["routing_decisions.id"],
                                name=op.f("fk_quality_evaluations_routing_decision_id_routing_decisions")),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_quality_evaluation_attempt"),
        sa.ForeignKeyConstraint(["request_id", "related_attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_quality_evaluation_related_attempt"),
        sa.UniqueConstraint("request_id", "slot", name="uq_quality_evaluations_request_slot"),
        sa.CheckConstraint(
            "slot IN ('original_evaluation','alternative_evaluation','authorization','escalation','selection','delivery')",
            name="quality_slot",
        ),
    )
    op.create_index("ix_quality_evaluations_model_method", "quality_evaluations", ["provider", "native_model", "method", "created_at"])


def downgrade() -> None:
    # The predecessor schema cannot represent an escalation. Refuse to
    # discard or misclassify actual charge evidence on downgrade.
    if op.get_context().dialect.name == "sqlite":
        found = op.get_bind().scalar(sa.text("SELECT 1 FROM provider_calls WHERE purpose='escalation' LIMIT 1"))
        if found is not None:
            raise RuntimeError("Downgrade cannot preserve existing escalation attempts.")
    else:
        op.execute("""
            DO $$ BEGIN
                IF EXISTS (SELECT 1 FROM provider_calls WHERE purpose='escalation') THEN
                    RAISE EXCEPTION 'Downgrade cannot preserve existing escalation attempts';
                END IF;
            END $$;
        """)
    op.drop_table("quality_evaluations")
    op.drop_index("uq_provider_calls_escalation", table_name="provider_calls")
    _change_purpose(False)
