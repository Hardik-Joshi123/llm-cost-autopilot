"""Authoritative request and provider attempt records."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, Integer, String, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class AccountingRequest(Base):
    __tablename__ = "requests"
    __table_args__ = (
        CheckConstraint("attempt_count >= 0", name="accounting_attempt_count"),
        CheckConstraint("verification IN ('not_required','scheduled','running','completed','failed')",
                        name="accounting_verification_state"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64))
    trace_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    foreground_closed: Mapped[bool] = mapped_column(Boolean, default=False)
    verification: Mapped[str] = mapped_column(String(16), default="not_required")
    attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    legacy_row_id: Mapped[int | None] = mapped_column(Integer)


class ProviderCall(Base):
    __tablename__ = "provider_calls"
    __table_args__ = (
        UniqueConstraint("request_id", "sequence", name="uq_provider_calls_sequence"),
        UniqueConstraint("request_id", "id", name="uq_provider_calls_request_identity"),
        ForeignKeyConstraint(
            ["request_id", "predecessor_id"], ["provider_calls.request_id", "provider_calls.id"],
            name="fk_provider_calls_predecessor",
        ),
        CheckConstraint("sequence > 0", name="provider_call_sequence"),
        CheckConstraint("purpose IN ('original','retry','fallback','reference','judge','verification','escalation')",
                        name="provider_call_purpose"),
        CheckConstraint("purpose NOT IN ('retry','escalation') OR predecessor_id IS NOT NULL",
                        name="provider_call_retry_predecessor"),
        Index("uq_provider_calls_escalation", "request_id", unique=True,
              sqlite_where=text("purpose = 'escalation'"), postgresql_where=text("purpose = 'escalation'")),
        CheckConstraint(
            "(status = 'prepared' AND dispatched_at IS NULL AND finalized_at IS NULL) OR "
            "(status = 'dispatched' AND dispatched_at IS NOT NULL AND finalized_at IS NULL) OR "
            "(status = 'not_dispatched' AND finalized_at IS NOT NULL) OR "
            "(status IN ('completed','provider_failure','timeout','cancelled','incomplete') "
            "AND dispatched_at IS NOT NULL AND finalized_at IS NOT NULL)",
            name="provider_call_lifecycle",
        ),
        CheckConstraint(
            "(status IN ('prepared','dispatched') AND evidence IS NULL) OR "
            "(status NOT IN ('prepared','dispatched') AND evidence IS NOT NULL)",
            name="provider_call_terminal_evidence",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"))
    sequence: Mapped[int] = mapped_column(Integer)
    predecessor_id: Mapped[UUID | None] = mapped_column()
    purpose: Mapped[str] = mapped_column(String(16))
    provider: Mapped[str] = mapped_column(String(32))
    requested_model: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finalized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(24))
    estimate: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))


class ReconciliationRecord(Base):
    __tablename__ = "reconciliation_records"
    __table_args__ = (
        UniqueConstraint("attempt_id", "slot", name="uq_reconciliation_attempt_slot"),
        UniqueConstraint("source", "evidence_id", name="uq_reconciliation_source_evidence"),
        CheckConstraint("slot IN ('accounting','billing')", name="reconciliation_slot"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    attempt_id: Mapped[UUID] = mapped_column(ForeignKey("provider_calls.id"))
    slot: Mapped[str] = mapped_column(String(16))
    source: Mapped[str] = mapped_column(String(160))
    evidence_id: Mapped[str] = mapped_column(String(160))
    approved_by: Mapped[str] = mapped_column(String(160))
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    original_sha256: Mapped[str] = mapped_column(String(64))
    supplied: Mapped[dict[str, Any]] = mapped_column(JSON)
    effective: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))


class RoutingDecisionRecord(Base):
    __tablename__ = "routing_decisions"
    __table_args__ = (
        UniqueConstraint("accounting_id", name="uq_routing_decisions_accounting"),
        UniqueConstraint("attempt_id", name="uq_routing_decisions_attempt"),
        ForeignKeyConstraint(
            ["accounting_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
            name="fk_routing_decisions_original_attempt",
        ),
        CheckConstraint("mode IN ('shadow','intelligent')", name="routing_decision_mode"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    accounting_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"))
    attempt_id: Mapped[UUID] = mapped_column()
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    mode: Mapped[str] = mapped_column(String(16))
    fingerprint: Mapped[str | None] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class QualityAuditRecord(Base):
    __tablename__ = "quality_evaluations"
    __table_args__ = (
        UniqueConstraint("request_id", "slot", name="uq_quality_evaluations_request_slot"),
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_quality_evaluation_attempt"),
        ForeignKeyConstraint(["request_id", "related_attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_quality_evaluation_related_attempt"),
        CheckConstraint(
            "slot IN ('original_evaluation','alternative_evaluation','authorization','escalation','selection','delivery')",
            name="quality_slot",
        ),
        Index("ix_quality_evaluations_model_method", "provider", "native_model", "method", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("requests.id"))
    attempt_id: Mapped[UUID] = mapped_column()
    related_attempt_id: Mapped[UUID | None] = mapped_column()
    routing_decision_id: Mapped[UUID | None] = mapped_column(ForeignKey("routing_decisions.id"))
    slot: Mapped[str] = mapped_column(String(24))
    provider: Mapped[str] = mapped_column(String(32))
    native_model: Mapped[str] = mapped_column(String(160))
    method: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
