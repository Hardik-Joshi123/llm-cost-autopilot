"""Persist the decision that authorized an original provider attempt."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision = "004_routing_decisions"
down_revision = "003_cost_reconciliation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "routing_decisions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("accounting_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("mode", sa.String(16), nullable=False),
        sa.Column("fingerprint", sa.String(64)),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_routing_decisions")),
        sa.ForeignKeyConstraint(["accounting_id"], ["requests.id"],
                                name=op.f("fk_routing_decisions_accounting_id_requests")),
        sa.ForeignKeyConstraint(["accounting_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                                name="fk_routing_decisions_original_attempt"),
        sa.UniqueConstraint("accounting_id", name="uq_routing_decisions_accounting"),
        sa.UniqueConstraint("attempt_id", name="uq_routing_decisions_attempt"),
        sa.CheckConstraint("mode IN ('shadow','intelligent')", name="routing_decision_mode"),
    )


def downgrade() -> None:
    op.drop_table("routing_decisions")
