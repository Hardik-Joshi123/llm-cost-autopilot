"""Add scoped answer receipts, selective assessments and feedback evidence."""

from alembic import op
import sqlalchemy as sa

revision = "010_learning_evidence"
down_revision = "009_budget_policies"
branch_labels = None
depends_on = None


def upgrade() -> None:
    timestamp = sa.DateTime(timezone=True)
    op.create_table(
        "learning_requests",
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id"), primary_key=True),
        sa.Column("scope", sa.String(64), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("mode", sa.String(8), nullable=False),
        sa.Column("task", sa.String(40), nullable=False),
        sa.Column("complexity", sa.String(16), nullable=False),
        sa.Column("enrolled_at", timestamp, nullable=False),
        sa.Column("answer_id", sa.Uuid()),
        sa.Column("complete", sa.Boolean()),
        sa.Column("delivery", sa.String(16)),
        sa.Column("partial", sa.Boolean()),
        sa.Column("receipt_at", timestamp),
        sa.Column("settled_at", timestamp),
        sa.Column("replayed_at", timestamp),
        sa.Column("decision_id", sa.Uuid()),
        sa.Column("decision", sa.JSON()),
        sa.Column("financial_denial", sa.String(40)),
        sa.ForeignKeyConstraint(["request_id", "answer_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_learning_answer"),
        sa.CheckConstraint("origin IN ('live','synthetic','unverified')", name="learning_origin"),
        sa.CheckConstraint("mode IN ('unary','stream')", name="learning_mode"),
    )
    op.create_index("ix_learning_scope_time", "learning_requests", ["scope", "origin", "enrolled_at", "request_id"])
    op.create_table(
        "learning_assessments",
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("learning_requests.request_id"), primary_key=True),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("evidence_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("recorded_at", timestamp, nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_learning_assessment_answer"),
    )
    op.create_table(
        "feedback_records",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("learning_requests.request_id"), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("reviewer", sa.String(64), nullable=False),
        sa.Column("source", sa.String(12), nullable=False),
        sa.Column("metric", sa.String(24), nullable=False),
        sa.Column("value", sa.String(12), nullable=False),
        sa.Column("reason", sa.String(32), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("supersedes", sa.Uuid(), sa.ForeignKey("feedback_records.id"), unique=True),
        sa.Column("recorded_at", timestamp, nullable=False),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_feedback_answer"),
        sa.UniqueConstraint("request_id", "reviewer", "source", "metric", "revision", name="uq_feedback_revision"),
        sa.CheckConstraint("revision > 0 AND value IN ('positive','negative')", name="feedback_rating"),
        sa.CheckConstraint("source IN ('user','operator') AND metric IN ('satisfaction','correctness','task_completion')",
                           name="feedback_semantics"),
    )
    op.create_index("ix_feedback_attempt_time", "feedback_records", ["attempt_id", "recorded_at"])


def downgrade() -> None:
    tables = ("feedback_records", "learning_assessments", "learning_requests")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if any(conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None for table in tables):
            raise RuntimeError("Downgrade cannot preserve learning and feedback evidence.")
    else:
        op.execute("LOCK TABLE learning_requests, learning_assessments, feedback_records IN ACCESS EXCLUSIVE MODE")
        conditions = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {conditions} THEN RAISE EXCEPTION 'Downgrade cannot preserve learning and feedback evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
