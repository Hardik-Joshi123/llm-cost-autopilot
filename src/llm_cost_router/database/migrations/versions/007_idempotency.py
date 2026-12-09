"""Add request idempotency and durable logical-step guards."""

from alembic import op
import sqlalchemy as sa

revision = "007_idempotency"
down_revision = "006_background_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("request_idempotency_authority",
                    sa.Column("id", sa.String(24), primary_key=True),
                    sa.Column("key_fingerprint", sa.String(64), nullable=False))
    op.create_table(
        "request_idempotency_records",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id"), unique=True, nullable=False),
        sa.Column("owner", sa.Uuid(), nullable=False),
        sa.Column("scope_digest", sa.String(64), nullable=False),
        sa.Column("key_digest", sa.String(64), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("version", sa.String(24), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("status", sa.Integer()),
        sa.Column("reason", sa.String(80)),
        sa.Column("ciphertext", sa.LargeBinary()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("scope_digest", "key_digest", name="uq_request_idempotency_scope_key"),
        sa.CheckConstraint("state IN ('running','completed','failed','reconciliation_required')", name="request_idempotency_state"),
        sa.CheckConstraint("ciphertext IS NULL OR length(ciphertext) <= 353000", name="request_idempotency_payload"),
    )
    op.create_index("ix_request_idempotency_expiry", "request_idempotency_records", ["state", "expires_at"])
    op.create_index("uq_background_job_request_identity", "background_jobs", ["request_id", "id"], unique=True)
    op.create_table(
        "verification_job_steps",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("request_id", sa.Uuid(), sa.ForeignKey("requests.id"), nullable=False),
        sa.Column("purpose", sa.String(16), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), unique=True, nullable=False),
        sa.Column("owner", sa.Uuid(), nullable=False),
        sa.UniqueConstraint("job_id", "purpose", name="uq_verification_job_step"),
        sa.ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_job_step_attempt"),
        sa.ForeignKeyConstraint(["request_id", "job_id"], ["background_jobs.request_id", "background_jobs.id"],
                                name="fk_job_step_job"),
        sa.CheckConstraint("purpose IN ('reference','judge')", name="job_step_purpose"),
    )
    op.create_table(
        "verification_job_checkpoints",
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("background_jobs.id"), primary_key=True),
        sa.Column("owner", sa.Uuid()),
        sa.Column("resumed", sa.Boolean(), nullable=False),
        sa.Column("digest", sa.String(64)),
        sa.Column("reason", sa.String(80)),
        sa.Column("result", sa.JSON()),
        sa.CheckConstraint("digest IS NULL OR length(digest) = 64", name="job_checkpoint_digest"),
    )


def downgrade() -> None:
    tables = ("verification_job_checkpoints", "verification_job_steps", "request_idempotency_records")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN")
        for table in tables:
            if conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None:
                raise RuntimeError("Downgrade cannot preserve idempotency evidence.")
    else:
        conditions = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {conditions} THEN RAISE EXCEPTION 'Downgrade cannot preserve idempotency evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
    op.drop_index("uq_background_job_request_identity", table_name="background_jobs")
    op.drop_table("request_idempotency_authority")
