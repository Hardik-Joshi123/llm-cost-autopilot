"""Add immutable scoped routing policies and prospective assignments."""

from alembic import op
import sqlalchemy as sa

revision = "011_adaptive_policy_versions"
down_revision = "010_learning_evidence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('routing_policy_versions',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('scope', sa.String(length=64), nullable=False),
        sa.Column('parent', sa.Uuid(), nullable=True),
        sa.Column('fingerprint', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('creator', sa.String(length=64), nullable=False),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['scope', 'parent'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name=op.f('fk_routing_policy_versions_scope_routing_policy_versions')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_routing_policy_versions')),
        sa.UniqueConstraint('scope', 'fingerprint', name='uq_adaptive_version_digest'),
        sa.UniqueConstraint('scope', 'id', name='uq_adaptive_version_scope')
    )
    op.create_table('routing_experiments',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('scope', sa.String(length=64), nullable=False),
        sa.Column('control', sa.Uuid(), nullable=False),
        sa.Column('candidate', sa.Uuid(), nullable=False),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.Column('fingerprint', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('stopped_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('pointer_revision', sa.Integer(), nullable=True),
        sa.Column('assigned', sa.Integer(), nullable=False),
        sa.CheckConstraint('assigned >= 0', name=op.f('ck_routing_experiments_`adaptive_experiment_count`')),
        sa.ForeignKeyConstraint(['scope', 'candidate'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name='fk_adaptive_experiment_candidate'),
        sa.ForeignKeyConstraint(['scope', 'control'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name='fk_adaptive_experiment_control'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_routing_experiments')),
        sa.UniqueConstraint('scope', 'id', name='uq_adaptive_experiment_scope')
    )
    op.create_table('routing_policy_activations',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('scope', sa.String(length=64), nullable=False),
        sa.Column('previous_id', sa.Uuid(), nullable=True),
        sa.Column('version_id', sa.Uuid(), nullable=False),
        sa.Column('revision', sa.Integer(), nullable=False),
        sa.Column('action', sa.String(length=8), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('operator', sa.String(length=64), nullable=False),
        sa.Column('reason', sa.String(length=32), nullable=False),
        sa.CheckConstraint("action IN ('activate','rollback')", name=op.f('ck_routing_policy_activations_`adaptive_activation_action`')),
        sa.ForeignKeyConstraint(['scope', 'previous_id'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name='fk_adaptive_activation_previous'),
        sa.ForeignKeyConstraint(['scope', 'version_id'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name='fk_adaptive_activation_version'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_routing_policy_activations')),
        sa.UniqueConstraint('scope', 'revision', name='uq_adaptive_activation_revision')
    )
    op.create_table('routing_policy_active_pointers',
        sa.Column('scope', sa.String(length=64), nullable=False),
        sa.Column('version_id', sa.Uuid(), nullable=True),
        sa.Column('revision', sa.Integer(), nullable=False),
        sa.CheckConstraint('revision >= 0', name=op.f('ck_routing_policy_active_pointers_`adaptive_pointer_revision`')),
        sa.ForeignKeyConstraint(['scope', 'version_id'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name=op.f('fk_routing_policy_active_pointers_scope_routing_policy_versions')),
        sa.PrimaryKeyConstraint('scope', name=op.f('pk_routing_policy_active_pointers'))
    )
    op.create_table('routing_policy_approvals',
        sa.Column('version_id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('operator', sa.String(length=64), nullable=False),
        sa.Column('reason', sa.String(length=32), nullable=False),
        sa.Column('evidence', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['version_id'], ['routing_policy_versions.id'], name=op.f('fk_routing_policy_approvals_version_id_routing_policy_versions')),
        sa.PrimaryKeyConstraint('version_id', name=op.f('pk_routing_policy_approvals'))
    )
    op.create_table('routing_adaptive_decisions',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('request_id', sa.Uuid(), nullable=False),
        sa.Column('scope', sa.String(length=64), nullable=False),
        sa.Column('version_id', sa.Uuid(), nullable=False),
        sa.Column('experiment_id', sa.Uuid(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['request_id'], ['learning_requests.request_id'], name=op.f('fk_routing_adaptive_decisions_request_id_learning_requests')),
        sa.ForeignKeyConstraint(['scope', 'experiment_id'], ['routing_experiments.scope', 'routing_experiments.id'], name=op.f('fk_routing_adaptive_decisions_scope_routing_experiments')),
        sa.ForeignKeyConstraint(['scope', 'version_id'], ['routing_policy_versions.scope', 'routing_policy_versions.id'], name=op.f('fk_routing_adaptive_decisions_scope_routing_policy_versions')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_routing_adaptive_decisions')),
        sa.UniqueConstraint('request_id')
    )
    op.create_index('ix_adaptive_experiment_population', 'routing_adaptive_decisions', ['experiment_id', 'created_at', 'request_id'], unique=False)

def downgrade() -> None:
    tables = ("routing_adaptive_decisions", "routing_policy_activations", "routing_policy_active_pointers",
              "routing_policy_approvals", "routing_experiments", "routing_policy_versions")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if any(conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None for table in tables):
            raise RuntimeError("Downgrade cannot preserve policy and assignment evidence.")
    else:
        op.execute(f"LOCK TABLE {', '.join(tables)} IN ACCESS EXCLUSIVE MODE")
        conditions = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {conditions} THEN RAISE EXCEPTION 'Downgrade cannot preserve policy and assignment evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
