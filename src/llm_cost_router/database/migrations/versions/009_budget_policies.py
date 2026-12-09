"""Persist budget warning policy journals and financial routing evidence."""

from alembic import op
import sqlalchemy as sa

revision = "009_budget_policies"
down_revision = "008_budgets"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "budget_warning_state",
        sa.Column("period_id", sa.Uuid(), sa.ForeignKey("budget_periods.id"), primary_key=True),
        sa.Column("policy", sa.JSON(), nullable=False),
        sa.Column("pending", sa.JSON(), nullable=False),
    )
    op.create_table(
        "budget_warning_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("period_id", sa.Uuid(), sa.ForeignKey("budget_warning_state.period_id"), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("metric", sa.String(24), nullable=False),
        sa.Column("threshold_bps", sa.Integer(), nullable=False),
        sa.Column("severity", sa.String(8), nullable=False),
        sa.Column("cause", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observation", sa.JSON(), nullable=False),
        sa.UniqueConstraint("period_id", "fingerprint", "metric", "threshold_bps", name="uq_budget_warning_identity"),
        sa.CheckConstraint("threshold_bps BETWEEN 0 AND 10000", name="budget_warning_threshold"),
        sa.CheckConstraint("metric IN ('spent','commitment','actual_overrun','commitment_overrun','unresolved','projection_blocked')",
                           name="budget_warning_metric"),
    )
    op.create_index("ix_budget_warning_timeline", "budget_warning_events", ["period_id", "created_at", "id"])
    op.create_table(
        "budget_routing_records",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("period_id", sa.Uuid(), sa.ForeignKey("budget_periods.id"), nullable=False),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id")),
        sa.Column("attempt_id", sa.Uuid(), unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("result", sa.String(12), nullable=False),
        sa.Column("reason", sa.String(40)),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.CheckConstraint("result IN ('planned','reserved','denied')", name="budget_routing_result"),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_budget_routing_attempt"),
    )
    op.create_index("ix_budget_routing_timeline", "budget_routing_records", ["period_id", "created_at", "id"])


def downgrade() -> None:
    tables = ("budget_warning_events", "budget_warning_state", "budget_routing_records")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if any(conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None for table in tables):
            raise RuntimeError("Downgrade cannot preserve budget policy evidence.")
    else:
        op.execute("LOCK TABLE budget_warning_state, budget_warning_events, budget_routing_records IN ACCESS EXCLUSIVE MODE")
        conditions = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {conditions} THEN RAISE EXCEPTION 'Downgrade cannot preserve budget policy evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
