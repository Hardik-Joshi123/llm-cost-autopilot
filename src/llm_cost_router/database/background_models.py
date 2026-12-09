"""Durable verification and pre-dispatch fallback authorization."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base

JOB_STATES = ("pending", "published", "running", "completed", "failed", "expired", "interrupted", "reconciliation_required")


class BackgroundJob(Base):
    __tablename__ = "background_jobs"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "answer_attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_background_job_answer"),
        CheckConstraint(f"state IN {JOB_STATES}", name="background_job_state"),
        CheckConstraint("kind = 'verification' AND payload_version = 1", name="background_job_kind"),
        CheckConstraint("publication_attempts >= 0", name="background_job_publication_count"),
        CheckConstraint("payload IS NULL OR length(payload) <= 90112", name="background_job_payload_size"),
        CheckConstraint("(state = 'running' AND token IS NOT NULL AND lease_until IS NOT NULL) OR "
                        "(state <> 'running' AND token IS NULL AND lease_until IS NULL)", name="background_job_ownership"),
        Index("ix_background_jobs_discovery", "state", "expires_at", "created_at"),
        Index("uq_background_job_request_identity", "request_id", "id", unique=True),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"), unique=True)
    answer_attempt_id: Mapped[UUID] = mapped_column()
    kind: Mapped[str] = mapped_column(String(16), default="verification")
    state: Mapped[str] = mapped_column(String(32))
    policy_id: Mapped[str] = mapped_column(String(128))
    policy_fingerprint: Mapped[str] = mapped_column(String(64))
    payload_version: Mapped[int] = mapped_column(default=1)
    payload: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    reason: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    token: Mapped[UUID | None]
    execution_seconds: Mapped[float]
    publication_attempts: Mapped[int] = mapped_column(default=0)


class FallbackRecord(Base):
    __tablename__ = "fallback_decisions"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "predecessor_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_fallback_previous"),
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_fallback_attempt"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"), unique=True)
    predecessor_id: Mapped[UUID | None]
    attempt_id: Mapped[UUID | None]
    selected_provider: Mapped[str | None] = mapped_column(String(32))
    selected_model: Mapped[str | None] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[str | None] = mapped_column(String(64))
