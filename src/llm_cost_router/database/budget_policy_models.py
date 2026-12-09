"""Durable warning journal and advisory routing evidence for budget policy."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from llm_cost_router.database.base import Base


class BudgetWarningState(Base):
    __tablename__ = "budget_warning_state"

    period_id: Mapped[UUID] = mapped_column(ForeignKey("budget_periods.id"), primary_key=True)
    policy: Mapped[dict[str, Any]] = mapped_column(JSON)
    pending: Mapped[dict[str, Any]] = mapped_column(JSON)


class BudgetWarningEvent(Base):
    __tablename__ = "budget_warning_events"
    __table_args__ = (
        UniqueConstraint("period_id", "fingerprint", "metric", "threshold_bps", name="uq_budget_warning_identity"),
        CheckConstraint("threshold_bps BETWEEN 0 AND 10000", name="budget_warning_threshold"),
        CheckConstraint("metric IN ('spent','commitment','actual_overrun','commitment_overrun','unresolved','projection_blocked')",
                        name="budget_warning_metric"),
        Index("ix_budget_warning_timeline", "period_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    period_id: Mapped[UUID] = mapped_column(ForeignKey("budget_warning_state.period_id"))
    fingerprint: Mapped[str] = mapped_column(String(64))
    metric: Mapped[str] = mapped_column(String(24))
    threshold_bps: Mapped[int]
    severity: Mapped[str] = mapped_column(String(8))
    cause: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    observation: Mapped[dict[str, str | bool | int]] = mapped_column(JSON)


class BudgetRoutingRecord(Base):
    __tablename__ = "budget_routing_records"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_budget_routing_attempt"),
        CheckConstraint("result IN ('planned','reserved','denied')", name="budget_routing_result"),
        Index("ix_budget_routing_timeline", "period_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    period_id: Mapped[UUID] = mapped_column(ForeignKey("budget_periods.id"))
    request_id: Mapped[UUID | None] = mapped_column(ForeignKey("requests.id"))
    attempt_id: Mapped[UUID | None] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    result: Mapped[str] = mapped_column(String(12))
    reason: Mapped[str | None] = mapped_column(String(40))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
