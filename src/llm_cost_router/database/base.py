"""Centralized SQLAlchemy 2.0 DeclarativeBase and infrastructure model metadata.

Provides typed declarative base configuration and naming conventions for Alembic
migration discovery and PostgreSQL persistence.
"""

from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, MetaData, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Standardized constraint naming convention for consistent Alembic migration autogeneration
NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_`%(constraint_name)s`",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Centralized declarative base for all LLM Cost Autopilot relational entities."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class InfrastructureBaseline(Base):
    """Minimal infrastructure baseline table proving Alembic migration pipeline readiness.

    Documents the schema readiness and operational status of foundational components.
    Does not introduce speculative business-domain models (reserved for future tasks).
    """

    __tablename__ = "infrastructure_baseline"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    component: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="configured")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    def __repr__(self) -> str:
        return f"<InfrastructureBaseline(component={self.component!r}, status={self.status!r})>"
