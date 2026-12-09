"""Durable security evidence with historical, non-cascading identity references."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class SecurityEvent(Base):
    __tablename__ = "security_audit_events"
    __table_args__ = (
        CheckConstraint("version = 1", name="security_event_version"),
        CheckConstraint("actor_type IN ('anonymous','credential','operator','worker')", name="security_actor_type"),
        CheckConstraint("result IN ('denied','unavailable','authorized','completed')", name="security_result"),
        CheckConstraint("project_id IS NULL OR organization_id IS NOT NULL", name="security_project_owner"),
        CheckConstraint("actor_type <> 'credential' OR (principal_id IS NOT NULL AND credential_id IS NOT NULL "
                        "AND organization_id IS NOT NULL)", name="security_credential_actor"),
        CheckConstraint("removed_count IS NULL OR (removed_count >= 0 AND removed_count <= 1000)",
                        name="security_removed_count"),
        Index("ix_security_audit_scope_time", "organization_id", "project_id", "at", "id"),
        Index("ix_security_audit_type_time", "event", "at", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    version: Mapped[int]
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    event: Mapped[str] = mapped_column(String(40))
    result: Mapped[str] = mapped_column(String(16))
    actor_type: Mapped[str] = mapped_column(String(16))
    organization_id: Mapped[UUID | None]
    project_id: Mapped[UUID | None]
    principal_id: Mapped[UUID | None]
    credential_id: Mapped[UUID | None]
    target_id: Mapped[UUID | None]
    request_id: Mapped[UUID | None]
    job_id: Mapped[UUID | None]
    correlation_digest: Mapped[str | None] = mapped_column(String(64))
    removed_count: Mapped[int | None]
