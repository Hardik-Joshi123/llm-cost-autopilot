"""Add durable identities and project ownership without assigning legacy history."""

from alembic import op
import sqlalchemy as sa

revision = "012_identity_rbac_tenants"
down_revision = "011_adaptive_policy_versions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('organizations',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=80), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_organizations'))
    )
    op.create_table('principals',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=80), nullable=False),
        sa.Column('kind', sa.String(length=8), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("kind IN ('human','service')", name=op.f('ck_principals_`identity_principal_kind`')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_principals'))
    )
    op.create_table('organization_memberships',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('principal_id', sa.Uuid(), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('owner','administrator','developer','viewer','service')", name=op.f('ck_organization_memberships_`identity_organization_role`')),
        sa.ForeignKeyConstraint(['organization_id'], ['organizations.id'], name=op.f('fk_organization_memberships_organization_id_organizations')),
        sa.ForeignKeyConstraint(['principal_id'], ['principals.id'], name=op.f('fk_organization_memberships_principal_id_principals')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_organization_memberships')),
        sa.UniqueConstraint('organization_id', 'principal_id', name='uq_identity_membership')
    )
    op.create_table('projects',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=80), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['organization_id'], ['organizations.id'], name=op.f('fk_projects_organization_id_organizations')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_projects')),
        sa.UniqueConstraint('organization_id', 'id', name='uq_identity_project_organization')
    )
    op.create_table('api_credentials',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('principal_id', sa.Uuid(), nullable=False),
        sa.Column('project_id', sa.Uuid(), nullable=True),
        sa.Column('creator_id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=80), nullable=False),
        sa.Column('verifier', sa.String(length=64), nullable=False),
        sa.Column('verifier_version', sa.String(length=12), nullable=False),
        sa.Column('permissions', sa.JSON(), nullable=False),
        sa.Column('enabled', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("verifier_version = 'sha256-v1'", name=op.f('ck_api_credentials_`identity_verifier_version`')),
        sa.ForeignKeyConstraint(['organization_id', 'creator_id'], ['organization_memberships.organization_id', 'organization_memberships.principal_id'], name='fk_api_credential_creator'),
        sa.ForeignKeyConstraint(['organization_id', 'principal_id'], ['organization_memberships.organization_id', 'organization_memberships.principal_id'], name='fk_api_credential_membership'),
        sa.ForeignKeyConstraint(['organization_id', 'project_id'], ['projects.organization_id', 'projects.id'], name='fk_api_credential_project'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_api_credentials')),
        sa.UniqueConstraint('organization_id', 'principal_id', 'id', name='uq_owned_credential')
    )
    op.create_table('project_role_assignments',
        sa.Column('project_id', sa.Uuid(), nullable=False),
        sa.Column('principal_id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('administrator','developer','viewer','service')", name=op.f('ck_project_role_assignments_`identity_project_role`')),
        sa.ForeignKeyConstraint(['organization_id', 'principal_id'], ['organization_memberships.organization_id', 'organization_memberships.principal_id'], name='fk_project_role_membership'),
        sa.ForeignKeyConstraint(['organization_id', 'project_id'], ['projects.organization_id', 'projects.id'], name='fk_project_role_project'),
        sa.PrimaryKeyConstraint('project_id', 'principal_id', name=op.f('pk_project_role_assignments'))
    )
    op.create_table('request_tenant_ownership',
        sa.Column('request_id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('project_id', sa.Uuid(), nullable=False),
        sa.Column('principal_id', sa.Uuid(), nullable=False),
        sa.Column('credential_id', sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(['organization_id', 'principal_id', 'credential_id'], ['api_credentials.organization_id', 'api_credentials.principal_id', 'api_credentials.id'], name='fk_accounting_owner_credential'),
        sa.ForeignKeyConstraint(['organization_id', 'project_id'], ['projects.organization_id', 'projects.id'], name='fk_accounting_owner_project'),
        sa.ForeignKeyConstraint(['request_id'], ['requests.id'], name=op.f('fk_request_tenant_ownership_request_id_requests')),
        sa.PrimaryKeyConstraint('request_id', name=op.f('pk_request_tenant_ownership'))
    )
    op.create_index('ix_owner_principal_request', 'request_tenant_ownership', ['principal_id', 'request_id'], unique=False)
    op.create_index('ix_owner_project_request', 'request_tenant_ownership', ['organization_id', 'project_id', 'request_id'], unique=False)

def downgrade() -> None:
    tables = ("request_tenant_ownership", "api_credentials", "project_role_assignments",
              "organization_memberships", "projects", "principals", "organizations")
    if op.get_context().dialect.name == "sqlite":
        conn = op.get_bind()
        if not conn.connection.driver_connection.in_transaction:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        if any(conn.scalar(sa.text(f"SELECT 1 FROM {table} LIMIT 1")) is not None for table in tables):
            raise RuntimeError("Downgrade cannot preserve tenant identity or ownership evidence.")
    else:
        op.execute(f"LOCK TABLE {', '.join(tables)} IN ACCESS EXCLUSIVE MODE")
        predicate = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
        op.execute(f"DO $$ BEGIN IF {predicate} THEN RAISE EXCEPTION 'Downgrade cannot preserve tenant identity or ownership evidence'; END IF; END $$")
    for table in tables:
        op.drop_table(table)
