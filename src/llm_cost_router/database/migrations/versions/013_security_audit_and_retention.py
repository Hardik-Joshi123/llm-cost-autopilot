"""Add durable security audit events and scoped query indexes."""

from alembic import op
import sqlalchemy as sa

revision = "013_security_audit_and_retention"
down_revision = "012_identity_rbac_tenants"
branch_labels = None
depends_on = None


def upgrade() -> None:
    table = "security_audit_events"
    op.create_table(
        table, sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("version", sa.Integer(), nullable=False), sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event", sa.String(40), nullable=False), sa.Column("result", sa.String(16), nullable=False),
        sa.Column("actor_type", sa.String(16), nullable=False),
        *(sa.Column(name, sa.Uuid()) for name in (
            "organization_id", "project_id", "principal_id", "credential_id", "target_id", "request_id", "job_id",
        )),
        sa.Column("correlation_digest", sa.String(64)), sa.Column("removed_count", sa.Integer()),
        sa.CheckConstraint("version = 1", name="security_event_version"),
        sa.CheckConstraint("actor_type IN ('anonymous','credential','operator','worker')", name="security_actor_type"),
        sa.CheckConstraint("result IN ('denied','unavailable','authorized','completed')", name="security_result"),
        sa.CheckConstraint("project_id IS NULL OR organization_id IS NOT NULL", name="security_project_owner"),
        sa.CheckConstraint("actor_type <> 'credential' OR (principal_id IS NOT NULL AND credential_id IS NOT NULL "
                           "AND organization_id IS NOT NULL)", name="security_credential_actor"),
        sa.CheckConstraint("removed_count IS NULL OR (removed_count >= 0 AND removed_count <= 1000)",
                           name="security_removed_count"),
    )
    op.create_index("ix_security_audit_scope_time", table, ["organization_id", "project_id", "at", "id"])
    op.create_index("ix_security_audit_type_time", table, ["event", "at", "id"])


def downgrade() -> None:
    table = "security_audit_events"
    if op.get_context().dialect.name == "postgresql":
        op.execute("LOCK TABLE security_audit_events IN ACCESS EXCLUSIVE MODE")
        op.execute("DO $$ BEGIN IF EXISTS (SELECT 1 FROM security_audit_events) THEN "
                   "RAISE EXCEPTION 'Downgrade cannot preserve security audit evidence'; END IF; END $$")
    else:
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if conn.scalar(sa.text("SELECT 1 FROM security_audit_events LIMIT 1")) is not None:
            raise RuntimeError("Downgrade cannot preserve security audit evidence.")
    op.drop_table(table)
