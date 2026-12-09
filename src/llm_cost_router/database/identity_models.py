"""Durable identities and immutable ownership links for accounted requests."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("organization_id", "id", name="uq_identity_project_organization"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(ForeignKey("organizations.id"))
    name: Mapped[str] = mapped_column(String(80))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Principal(Base):
    __tablename__ = "principals"
    __table_args__ = (CheckConstraint("kind IN ('human','service')", name="identity_principal_kind"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(8))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Membership(Base):
    __tablename__ = "organization_memberships"
    __table_args__ = (
        UniqueConstraint("organization_id", "principal_id", name="uq_identity_membership"),
        CheckConstraint("role IN ('owner','administrator','developer','viewer','service')", name="identity_organization_role"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(ForeignKey("organizations.id"))
    principal_id: Mapped[UUID] = mapped_column(ForeignKey("principals.id"))
    role: Mapped[str] = mapped_column(String(16))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ProjectRole(Base):
    __tablename__ = "project_role_assignments"
    __table_args__ = (
        ForeignKeyConstraint(["organization_id", "project_id"], ["projects.organization_id", "projects.id"],
                             name="fk_project_role_project"),
        ForeignKeyConstraint(["organization_id", "principal_id"],
                             ["organization_memberships.organization_id", "organization_memberships.principal_id"],
                             name="fk_project_role_membership"),
        CheckConstraint("role IN ('administrator','developer','viewer','service')", name="identity_project_role"),
    )

    project_id: Mapped[UUID] = mapped_column(primary_key=True)
    principal_id: Mapped[UUID] = mapped_column(primary_key=True)
    organization_id: Mapped[UUID] = mapped_column()
    role: Mapped[str] = mapped_column(String(16))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ApiCredential(Base):
    __tablename__ = "api_credentials"
    __table_args__ = (
        UniqueConstraint("organization_id", "principal_id", "id", name="uq_owned_credential"),
        ForeignKeyConstraint(["organization_id", "project_id"], ["projects.organization_id", "projects.id"],
                             name="fk_api_credential_project"),
        ForeignKeyConstraint(["organization_id", "principal_id"],
                             ["organization_memberships.organization_id", "organization_memberships.principal_id"],
                             name="fk_api_credential_membership"),
        ForeignKeyConstraint(["organization_id", "creator_id"],
                             ["organization_memberships.organization_id", "organization_memberships.principal_id"],
                             name="fk_api_credential_creator"),
        CheckConstraint("verifier_version = 'sha256-v1'", name="identity_verifier_version"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    organization_id: Mapped[UUID] = mapped_column()
    principal_id: Mapped[UUID] = mapped_column()
    project_id: Mapped[UUID | None] = mapped_column()
    creator_id: Mapped[UUID] = mapped_column()
    name: Mapped[str] = mapped_column(String(80))
    verifier: Mapped[str] = mapped_column(String(64))
    verifier_version: Mapped[str] = mapped_column(String(12))
    permissions: Mapped[list[str]] = mapped_column(JSON)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RequestOwner(Base):
    __tablename__ = "request_tenant_ownership"
    __table_args__ = (
        ForeignKeyConstraint(["organization_id", "project_id"], ["projects.organization_id", "projects.id"],
                             name="fk_accounting_owner_project"),
        ForeignKeyConstraint(["organization_id", "principal_id", "credential_id"],
                             ["api_credentials.organization_id", "api_credentials.principal_id", "api_credentials.id"],
                             name="fk_accounting_owner_credential"),
        Index("ix_owner_project_request", "organization_id", "project_id", "request_id"),
        Index("ix_owner_principal_request", "principal_id", "request_id"),
    )

    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"), primary_key=True)
    organization_id: Mapped[UUID] = mapped_column()
    project_id: Mapped[UUID] = mapped_column()
    principal_id: Mapped[UUID] = mapped_column()
    credential_id: Mapped[UUID] = mapped_column()
