"""Add durable verification jobs and accounted fallback decisions."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision = "006_background_jobs"
down_revision = "005_quality_evaluations"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHECK = "ck_provider_calls_provider_call_retry_predecessor"
_CHILDREN = ("reconciliation_records", "routing_decisions", "quality_evaluations")


def _sqlite_transaction() -> None:
    if op.get_context().dialect.name == "sqlite":
        connection = op.get_bind()
        # Python's sqlite3 legacy mode does not start a transaction for DDL.
        # Start one before table replacement so later revision failures can
        # roll back both table definitions and copied charge/audit evidence.
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN")


def _predecessor(include_fallback: bool) -> None:
    purposes = "'retry','fallback','escalation'" if include_fallback else "'retry','escalation'"
    rule = f"purpose NOT IN ({purposes}) OR predecessor_id IS NOT NULL"
    if op.get_context().dialect.name != "sqlite":
        op.drop_constraint(op.f(_CHECK), "provider_calls", type_="check")
        op.create_check_constraint(op.f(_CHECK), "provider_calls", rule)
        return
    conn = op.get_bind()
    table = sa.Table("provider_calls", sa.MetaData(), autoload_with=conn)
    for check in list(table.constraints):
        if check.name == _CHECK:
            table.constraints.remove(check)
    table.append_constraint(sa.CheckConstraint(rule, name=_CHECK))
    schemas = {}
    for child in _CHILDREN:
        schemas[child] = list(conn.scalars(sa.text(
            "SELECT sql FROM sqlite_master WHERE tbl_name=:name AND sql IS NOT NULL ORDER BY type DESC"
        ), {"name": child}))
    for child in reversed(_CHILDREN):
        op.execute(f"CREATE TEMP TABLE _b16_{child} AS SELECT * FROM {child}")
        op.drop_table(child)
    op.rename_table("provider_calls", "_b16_previous_calls")
    conn.execute(sa.schema.CreateTable(table))
    op.execute("INSERT INTO provider_calls SELECT * FROM _b16_previous_calls ORDER BY sequence")
    op.drop_table("_b16_previous_calls")
    for index in table.indexes:
        conn.execute(sa.schema.CreateIndex(index))
    for child in _CHILDREN:
        for statement in schemas[child]:
            conn.exec_driver_sql(statement)
        op.execute(f"INSERT INTO {child} SELECT * FROM _b16_{child}")
        op.execute(f"DROP TABLE _b16_{child}")


def upgrade() -> None:
    _sqlite_transaction()
    _predecessor(False)
    op.create_table(
        "background_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id"), nullable=False, unique=True),
        sa.Column("answer_attempt_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("policy_id", sa.String(128), nullable=False),
        sa.Column("policy_fingerprint", sa.String(64), nullable=False),
        sa.Column("payload_version", sa.Integer(), nullable=False),
        sa.Column("payload", sa.LargeBinary()),
        sa.Column("result", sa.JSON()),
        sa.Column("reason", sa.String(80)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.Column("claimed_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("token", sa.Uuid()),
        sa.Column("execution_seconds", sa.Float(), nullable=False),
        sa.Column("publication_attempts", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["request_id", "answer_attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_background_job_answer"),
        sa.CheckConstraint("state IN ('pending','published','running','completed','failed','expired','interrupted','reconciliation_required')",
                           name="background_job_state"),
        sa.CheckConstraint("kind = 'verification' AND payload_version = 1", name="background_job_kind"),
        sa.CheckConstraint("publication_attempts >= 0", name="background_job_publication_count"),
        sa.CheckConstraint("payload IS NULL OR length(payload) <= 90112", name="background_job_payload_size"),
        sa.CheckConstraint("(state = 'running' AND token IS NOT NULL AND lease_until IS NOT NULL) OR "
                           "(state <> 'running' AND token IS NULL AND lease_until IS NULL)", name="background_job_ownership"),
    )
    op.create_index("ix_background_jobs_discovery", "background_jobs", ["state", "expires_at", "created_at"])
    op.create_table(
        "fallback_decisions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id"), nullable=False, unique=True),
        sa.Column("predecessor_id", sa.Uuid()),
        sa.Column("attempt_id", sa.Uuid()),
        sa.Column("selected_provider", sa.String(32)),
        sa.Column("selected_model", sa.String(160)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("result", sa.String(64)),
        sa.ForeignKeyConstraint(["request_id", "predecessor_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_fallback_previous"),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_fallback_attempt"),
    )


def downgrade() -> None:
    _sqlite_transaction()
    if op.get_context().dialect.name == "sqlite":
        for table in ("background_jobs", "fallback_decisions"):
            if op.get_bind().scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None:
                raise RuntimeError("Downgrade would discard durable workflow evidence.")
    else:
        op.execute("""DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM background_jobs) OR EXISTS (SELECT 1 FROM fallback_decisions) THEN
                RAISE EXCEPTION 'Downgrade would discard durable workflow evidence';
            END IF;
        END $$""")
    op.drop_table("fallback_decisions")
    op.drop_table("background_jobs")
    _predecessor(True)
