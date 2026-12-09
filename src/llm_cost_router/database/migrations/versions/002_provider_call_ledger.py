"""Add durable accounting requests and provider calls."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "002_provider_call_ledger"
down_revision: str = "001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "requests",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("trace_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("foreground_closed", sa.Boolean(), nullable=False),
        sa.Column("verification", sa.String(16), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("legacy_row_id", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_requests")),
        sa.CheckConstraint("attempt_count >= 0", name="accounting_attempt_count"),
        sa.CheckConstraint("verification IN ('not_required','scheduled','running','completed','failed')",
                           name="accounting_verification_state"),
    )
    op.create_table(
        "provider_calls",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("request_id", sa.Uuid(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("predecessor_id", sa.Uuid(), nullable=True),
        sa.Column("purpose", sa.String(16), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("requested_model", sa.String(160), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finalized_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("estimate", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("evidence", sa.JSON(none_as_null=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_provider_calls")),
        sa.ForeignKeyConstraint(["request_id"], ["requests.id"], name=op.f("fk_provider_calls_request_id_requests")),
        sa.ForeignKeyConstraint(
            ["request_id", "predecessor_id"], ["provider_calls.request_id", "provider_calls.id"],
            name=op.f("fk_provider_calls_predecessor"),
        ),
        sa.UniqueConstraint("request_id", "sequence", name=op.f("uq_provider_calls_sequence")),
        sa.UniqueConstraint("request_id", "id", name=op.f("uq_provider_calls_request_identity")),
        sa.CheckConstraint("sequence > 0", name="provider_call_sequence"),
        sa.CheckConstraint("purpose IN ('original','retry','fallback','reference','judge','verification')",
                           name="provider_call_purpose"),
        sa.CheckConstraint("purpose NOT IN ('retry','fallback') OR predecessor_id IS NOT NULL",
                           name="provider_call_retry_predecessor"),
        sa.CheckConstraint(
            "(status = 'prepared' AND dispatched_at IS NULL AND finalized_at IS NULL) OR "
            "(status = 'dispatched' AND dispatched_at IS NOT NULL AND finalized_at IS NULL) OR "
            "(status = 'not_dispatched' AND finalized_at IS NOT NULL) OR "
            "(status IN ('completed','provider_failure','timeout','cancelled','incomplete') "
            "AND dispatched_at IS NOT NULL AND finalized_at IS NOT NULL)",
            name="provider_call_lifecycle",
        ),
        sa.CheckConstraint(
            "(status IN ('prepared','dispatched') AND evidence IS NULL) OR "
            "(status NOT IN ('prepared','dispatched') AND evidence IS NOT NULL)",
            name="provider_call_terminal_evidence",
        ),
    )


def downgrade() -> None:
    op.drop_table("provider_calls")
    op.drop_table("requests")
