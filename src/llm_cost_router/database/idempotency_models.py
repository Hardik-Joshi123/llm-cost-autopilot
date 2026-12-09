"""Authoritative request replay and logical verification step metadata."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, LargeBinary, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class ReplayAuthority(Base):
    __tablename__ = "request_idempotency_authority"
    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    key_fingerprint: Mapped[str] = mapped_column(String(64))


class RequestReplay(Base):
    __tablename__ = "request_idempotency_records"
    __table_args__ = (
        UniqueConstraint("scope_digest", "key_digest", name="uq_request_idempotency_scope_key"),
        CheckConstraint("state IN ('running','completed','failed','reconciliation_required')", name="request_idempotency_state"),
        CheckConstraint("ciphertext IS NULL OR length(ciphertext) <= 353000", name="request_idempotency_payload"),
        Index("ix_request_idempotency_expiry", "state", "expires_at"),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"), unique=True)
    owner: Mapped[UUID]
    scope_digest: Mapped[str] = mapped_column(String(64))
    key_digest: Mapped[str] = mapped_column(String(64))
    fingerprint: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(24), default="completion-json-v1")
    state: Mapped[str] = mapped_column(String(32))
    status: Mapped[int | None]
    reason: Mapped[str | None] = mapped_column(String(80))
    ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LogicalStep(Base):
    __tablename__ = "verification_job_steps"
    __table_args__ = (
        UniqueConstraint("job_id", "purpose", name="uq_verification_job_step"),
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_job_step_attempt"),
        ForeignKeyConstraint(["request_id", "job_id"], ["background_jobs.request_id", "background_jobs.id"],
                             name="fk_job_step_job"),
        CheckConstraint("purpose IN ('reference','judge')", name="job_step_purpose"),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True)
    job_id: Mapped[UUID]
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"))
    purpose: Mapped[str] = mapped_column(String(16))
    attempt_id: Mapped[UUID] = mapped_column(unique=True)
    owner: Mapped[UUID]


class JobCheckpoint(Base):
    __tablename__ = "verification_job_checkpoints"
    __table_args__ = (CheckConstraint("digest IS NULL OR length(digest) = 64", name="job_checkpoint_digest"),)
    job_id: Mapped[UUID] = mapped_column(ForeignKey("background_jobs.id"), primary_key=True)
    owner: Mapped[UUID | None]
    resumed: Mapped[bool] = mapped_column(Boolean, default=False)
    digest: Mapped[str | None] = mapped_column(String(64))
    reason: Mapped[str | None] = mapped_column(String(80))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
