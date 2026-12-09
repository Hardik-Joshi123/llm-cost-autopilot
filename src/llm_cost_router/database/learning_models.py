"""Opt-in observation authority, delivery receipts and append-only feedback."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class LearningRequest(Base):
    __tablename__ = "learning_requests"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "answer_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_learning_answer"),
        CheckConstraint("origin IN ('live','synthetic','unverified')", name="learning_origin"),
        CheckConstraint("mode IN ('unary','stream')", name="learning_mode"),
        Index("ix_learning_scope_time", "scope", "origin", "enrolled_at", "request_id"),
    )

    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"), primary_key=True)
    scope: Mapped[str] = mapped_column(String(64))
    origin: Mapped[str] = mapped_column(String(16))
    mode: Mapped[str] = mapped_column(String(8))
    task: Mapped[str] = mapped_column(String(40))
    complexity: Mapped[str] = mapped_column(String(16))
    enrolled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    answer_id: Mapped[UUID | None] = mapped_column()
    complete: Mapped[bool | None] = mapped_column(Boolean)
    delivery: Mapped[str | None] = mapped_column(String(16))
    partial: Mapped[bool | None] = mapped_column(Boolean)
    receipt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    replayed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decision_id: Mapped[UUID | None] = mapped_column()
    decision: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    financial_denial: Mapped[str | None] = mapped_column(String(40))


class LearningAssessment(Base):
    __tablename__ = "learning_assessments"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_learning_assessment_answer"),
    )

    request_id: Mapped[UUID] = mapped_column(ForeignKey("learning_requests.request_id"), primary_key=True)
    attempt_id: Mapped[UUID] = mapped_column()
    evidence_id: Mapped[UUID] = mapped_column(unique=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class FeedbackRecord(Base):
    __tablename__ = "feedback_records"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_feedback_answer"),
        UniqueConstraint("request_id", "reviewer", "source", "metric", "revision", name="uq_feedback_revision"),
        CheckConstraint("revision > 0 AND value IN ('positive','negative')", name="feedback_rating"),
        CheckConstraint("source IN ('user','operator') AND metric IN ('satisfaction','correctness','task_completion')",
                        name="feedback_semantics"),
        Index("ix_feedback_attempt_time", "attempt_id", "recorded_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("learning_requests.request_id"))
    attempt_id: Mapped[UUID] = mapped_column()
    reviewer: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(12))
    metric: Mapped[str] = mapped_column(String(24))
    value: Mapped[str] = mapped_column(String(12))
    reason: Mapped[str] = mapped_column(String(32))
    revision: Mapped[int]
    supersedes: Mapped[UUID | None] = mapped_column(ForeignKey("feedback_records.id"), unique=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
