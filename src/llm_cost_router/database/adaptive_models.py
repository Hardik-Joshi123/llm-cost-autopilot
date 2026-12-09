"""Private durable policy versions and original assignment evidence."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class PolicyVersion(Base):
    __tablename__ = "routing_policy_versions"
    __table_args__ = (
        UniqueConstraint("scope", "id", name="uq_adaptive_version_scope"),
        UniqueConstraint("scope", "fingerprint", name="uq_adaptive_version_digest"),
        ForeignKeyConstraint(["scope", "parent"], ["routing_policy_versions.scope", "routing_policy_versions.id"]),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(64))
    parent: Mapped[UUID | None] = mapped_column()
    fingerprint: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    creator: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class PolicyApproval(Base):
    __tablename__ = "routing_policy_approvals"

    version_id: Mapped[UUID] = mapped_column(ForeignKey("routing_policy_versions.id"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    operator: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(String(32))
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON)


class PolicyPointer(Base):
    __tablename__ = "routing_policy_active_pointers"
    __table_args__ = (
        ForeignKeyConstraint(["scope", "version_id"], ["routing_policy_versions.scope", "routing_policy_versions.id"]),
        CheckConstraint("revision >= 0", name="adaptive_pointer_revision"),
    )

    scope: Mapped[str] = mapped_column(String(64), primary_key=True)
    version_id: Mapped[UUID | None] = mapped_column()
    revision: Mapped[int] = mapped_column()


class PolicyActivation(Base):
    __tablename__ = "routing_policy_activations"
    __table_args__ = (
        ForeignKeyConstraint(["scope", "previous_id"], ["routing_policy_versions.scope", "routing_policy_versions.id"],
                             name="fk_adaptive_activation_previous"),
        ForeignKeyConstraint(["scope", "version_id"], ["routing_policy_versions.scope", "routing_policy_versions.id"],
                             name="fk_adaptive_activation_version"),
        CheckConstraint("action IN ('activate','rollback')", name="adaptive_activation_action"),
        UniqueConstraint("scope", "revision", name="uq_adaptive_activation_revision"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(64))
    previous_id: Mapped[UUID | None] = mapped_column()
    version_id: Mapped[UUID] = mapped_column()
    revision: Mapped[int] = mapped_column()
    action: Mapped[str] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    operator: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(String(32))


class ExperimentRecord(Base):
    __tablename__ = "routing_experiments"
    __table_args__ = (
        UniqueConstraint("scope", "id", name="uq_adaptive_experiment_scope"),
        ForeignKeyConstraint(["scope", "control"], ["routing_policy_versions.scope", "routing_policy_versions.id"],
                             name="fk_adaptive_experiment_control"),
        ForeignKeyConstraint(["scope", "candidate"], ["routing_policy_versions.scope", "routing_policy_versions.id"],
                             name="fk_adaptive_experiment_candidate"),
        CheckConstraint("assigned >= 0", name="adaptive_experiment_count"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(64))
    control: Mapped[UUID] = mapped_column()
    candidate: Mapped[UUID] = mapped_column()
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    fingerprint: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    pointer_revision: Mapped[int | None] = mapped_column()
    assigned: Mapped[int] = mapped_column()


class AdaptiveDecisionRecord(Base):
    __tablename__ = "routing_adaptive_decisions"
    __table_args__ = (
        ForeignKeyConstraint(["scope", "version_id"], ["routing_policy_versions.scope", "routing_policy_versions.id"]),
        ForeignKeyConstraint(["scope", "experiment_id"], ["routing_experiments.scope", "routing_experiments.id"]),
        Index("ix_adaptive_experiment_population", "experiment_id", "created_at", "request_id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("learning_requests.request_id"), unique=True)
    scope: Mapped[str] = mapped_column(String(64))
    version_id: Mapped[UUID] = mapped_column()
    experiment_id: Mapped[UUID | None] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
