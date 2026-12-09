"""Append independently attributable corrections and billing observations."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision = "003_cost_reconciliation"
down_revision = "002_provider_call_ledger"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "reconciliation_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("slot", sa.String(16), nullable=False),
        sa.Column("source", sa.String(160), nullable=False),
        sa.Column("evidence_id", sa.String(160), nullable=False),
        sa.Column("approved_by", sa.String(160), nullable=False),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("original_sha256", sa.String(64), nullable=False),
        sa.Column("supplied", sa.JSON(), nullable=False),
        sa.Column("effective", sa.JSON(none_as_null=True)),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reconciliation_records")),
        sa.ForeignKeyConstraint(["attempt_id"], ["provider_calls.id"],
                                name=op.f("fk_reconciliation_records_attempt_id_provider_calls")),
        sa.UniqueConstraint("attempt_id", "slot", name="uq_reconciliation_attempt_slot"),
        sa.UniqueConstraint("source", "evidence_id", name="uq_reconciliation_source_evidence"),
        sa.CheckConstraint("slot IN ('accounting','billing')", name="reconciliation_slot"),
    )


def downgrade() -> None:
    op.drop_table("reconciliation_records")
