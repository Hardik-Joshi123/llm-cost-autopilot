"""Add deployment budgets and durable per-attempt reservations."""

from alembic import op
import sqlalchemy as sa

revision = "008_budgets"
down_revision = "007_idempotency"
branch_labels = None
depends_on = None


def upgrade() -> None:
    money = sa.Numeric().with_variant(sa.Text(), "sqlite")
    timestamp = sa.DateTime(timezone=True)
    op.create_table(
        "budgets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("scope_type", sa.String(16), nullable=False),
        sa.Column("scope", sa.String(64), nullable=False, unique=True),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("policy", sa.String(64), nullable=False),
        sa.Column("created_at", timestamp, nullable=False),
        sa.CheckConstraint("currency = 'USD' AND scope_type = 'deployment'", name="budget_scope"),
    )
    op.create_table(
        "budget_periods",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("budget_id", sa.Uuid(), sa.ForeignKey("budgets.id"), nullable=False),
        sa.Column("starts_at", timestamp, nullable=False),
        sa.Column("ends_at", timestamp, nullable=False),
        *(sa.Column(name, money, nullable=False) for name in ("capacity", "spent", "held", "exposed")),
        sa.Column("closed", sa.Boolean(), nullable=False),
        sa.Column("blocked", sa.Boolean(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("created_at", timestamp, nullable=False),
        sa.Column("updated_at", timestamp, nullable=False),
        sa.CheckConstraint("starts_at < ends_at", name="budget_period_range"),
        sa.CheckConstraint("revision > 0", name="budget_period_revision"),
        sa.CheckConstraint("CAST(capacity AS NUMERIC) >= 0 AND CAST(spent AS NUMERIC) >= 0 "
                           "AND CAST(held AS NUMERIC) >= 0 AND CAST(exposed AS NUMERIC) >= 0", name="budget_period_money"),
    )
    op.create_index("ix_budget_periods_lookup", "budget_periods", ["budget_id", "starts_at", "ends_at"])
    op.create_table(
        "budget_reservations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("period_id", sa.Uuid(), sa.ForeignKey("budget_periods.id"), nullable=False),
        sa.Column("request_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), unique=True, nullable=False),
        *(sa.Column(name, money, nullable=False) for name in ("amount", "known", "remaining")),
        sa.Column("proposal", sa.JSON(), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("needs_refresh", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.String(40), nullable=False),
        sa.Column("correction_id", sa.Uuid(), sa.ForeignKey("reconciliation_records.id")),
        sa.Column("created_at", timestamp, nullable=False),
        sa.Column("dispatched_at", timestamp),
        sa.Column("settled_at", timestamp),
        sa.Column("released_at", timestamp),
        sa.Column("updated_at", timestamp, nullable=False),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_reservation_attempt"),
        sa.CheckConstraint("state IN ('reserved','dispatched','unresolved','settled','released')", name="reservation_state"),
        sa.CheckConstraint("CAST(amount AS NUMERIC) >= 0 AND CAST(known AS NUMERIC) >= 0 "
                           "AND CAST(remaining AS NUMERIC) >= 0", name="reservation_money"),
    )
    op.create_index("ix_budget_reservations_period_state", "budget_reservations", ["period_id", "state", "id"])


def downgrade() -> None:
    tables = ("budget_reservations", "budget_periods", "budgets")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if any(conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None for table in tables):
            raise RuntimeError("Downgrade cannot preserve budget evidence.")
    else:
        op.execute("LOCK TABLE budgets, budget_periods, budget_reservations IN ACCESS EXCLUSIVE MODE")
        conditions = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {conditions} THEN RAISE EXCEPTION 'Downgrade cannot preserve budget evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
