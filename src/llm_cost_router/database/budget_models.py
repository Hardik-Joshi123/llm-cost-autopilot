"""Durable deployment budgets and a projection of provider-attempt exposure."""

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    JSON, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint,
    Index, Numeric, String, Text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

from llm_cost_router.database.base import Base


class ExactMoney(TypeDecorator[Decimal]):
    """PostgreSQL NUMERIC. Disposable SQLite stores Decimal as text, never REAL."""

    impl = Numeric
    cache_ok = True

    def load_dialect_impl(self, dialect):
        return dialect.type_descriptor(Text() if dialect.name == "sqlite" else Numeric(asdecimal=True))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
            raise ValueError("Financial amounts require a finite nonnegative Decimal.")
        if not value:
            value = Decimal(0)
        return str(value) if dialect.name == "sqlite" else value

    def process_result_value(self, value, dialect):
        return None if value is None else Decimal(value)


class Budget(Base):
    __tablename__ = "budgets"
    __table_args__ = (CheckConstraint("currency = 'USD' AND scope_type = 'deployment'", name="budget_scope"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scope_type: Mapped[str] = mapped_column(String(16))
    scope: Mapped[str] = mapped_column(String(64), unique=True)
    currency: Mapped[str] = mapped_column(String(3))
    policy: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class BudgetPeriod(Base):
    __tablename__ = "budget_periods"
    __table_args__ = (
        CheckConstraint("starts_at < ends_at", name="budget_period_range"),
        CheckConstraint("revision > 0", name="budget_period_revision"),
        CheckConstraint("CAST(capacity AS NUMERIC) >= 0 AND CAST(spent AS NUMERIC) >= 0 "
                        "AND CAST(held AS NUMERIC) >= 0 AND CAST(exposed AS NUMERIC) >= 0", name="budget_period_money"),
        Index("ix_budget_periods_lookup", "budget_id", "starts_at", "ends_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    budget_id: Mapped[UUID] = mapped_column(ForeignKey("budgets.id"))
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    capacity: Mapped[Decimal] = mapped_column(ExactMoney())
    spent: Mapped[Decimal] = mapped_column(ExactMoney())
    held: Mapped[Decimal] = mapped_column(ExactMoney())
    exposed: Mapped[Decimal] = mapped_column(ExactMoney())
    closed: Mapped[bool] = mapped_column(Boolean)
    blocked: Mapped[bool] = mapped_column(Boolean)
    revision: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Reservation(Base):
    __tablename__ = "budget_reservations"
    __table_args__ = (
        ForeignKeyConstraint(["request_id", "attempt_id"], ["provider_calls.request_id", "provider_calls.id"],
                             name="fk_reservation_attempt"),
        CheckConstraint("state IN ('reserved','dispatched','unresolved','settled','released')", name="reservation_state"),
        CheckConstraint("CAST(amount AS NUMERIC) >= 0 AND CAST(known AS NUMERIC) >= 0 "
                        "AND CAST(remaining AS NUMERIC) >= 0", name="reservation_money"),
        Index("ix_budget_reservations_period_state", "period_id", "state", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    period_id: Mapped[UUID] = mapped_column(ForeignKey("budget_periods.id"))
    request_id: Mapped[UUID] = mapped_column()
    attempt_id: Mapped[UUID] = mapped_column(unique=True)
    amount: Mapped[Decimal] = mapped_column(ExactMoney())
    known: Mapped[Decimal] = mapped_column(ExactMoney())
    remaining: Mapped[Decimal] = mapped_column(ExactMoney())
    proposal: Mapped[dict[str, Any]] = mapped_column(JSON)
    state: Mapped[str] = mapped_column(String(16))
    needs_refresh: Mapped[bool] = mapped_column(Boolean)
    reason: Mapped[str] = mapped_column(String(40))
    correction_id: Mapped[UUID | None] = mapped_column(ForeignKey("reconciliation_records.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
