"""Period-serialized threshold events with a bounded, retryable internal journal."""

from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import inspect, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from llm_cost_router.budget.policy import WarningPolicy
from llm_cost_router.cost.money import ZERO, sum_known_amounts, token_charge
from llm_cost_router.database.budget_models import BudgetPeriod, Reservation
from llm_cost_router.database.budget_policy_models import BudgetWarningEvent, BudgetWarningState
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.telemetry import record

logger = get_logger("budget.warnings")
Cause = Literal["period_initialized", "capacity_changed", "reserved", "settled", "released", "corrected",
                "projection_blocked", "repair"]


def _flush_events(session: Session, state: BudgetWarningState, policy: WarningPolicy) -> None:
    for entry in state.pending.values():
        session.add(BudgetWarningEvent(
            id=UUID(entry["id"]), period_id=state.period_id, fingerprint=policy.fingerprint,
            metric=entry["metric"], threshold_bps=entry["threshold_bps"], severity=policy.severity,
            cause=entry["cause"], created_at=datetime.fromisoformat(entry["created_at"]),
            observation=entry["observation"],
        ))
    state.pending = {}
    session.flush()


def observe(
    session: Session, period: BudgetPeriod, policy: WarningPolicy | None, cause: Cause, when: datetime,
) -> None:
    """Caller owns the period row lock. A warning failure never rolls back spending."""
    try:
        with session.begin_nested():
            if policy is None and not inspect(session.connection()).has_table("budget_warning_state"):
                return
            state = session.get(BudgetWarningState, period.id)
            if state is None:
                if policy is None:
                    return
                state = BudgetWarningState(period_id=period.id, policy=policy.model_dump(mode="json"), pending={})
                session.add(state)
                session.flush()
            active: WarningPolicy = WarningPolicy.model_validate(state.policy)
            issued = set(session.execute(select(BudgetWarningEvent.metric, BudgetWarningEvent.threshold_bps).where(
                BudgetWarningEvent.period_id == period.id,
                BudgetWarningEvent.fingerprint == active.fingerprint,
            )).all())
            pending = dict(state.pending)
            committed = sum_known_amounts((period.spent, period.held)) or ZERO
            unknown = session.scalar(select(Reservation.id).where(
                Reservation.period_id == period.id, Reservation.state == "unresolved",
            ).limit(1)) is not None
            metrics = [(which, bps) for which, amount, thresholds in (
                ("spent", period.spent, active.spent_bps), ("commitment", committed, active.commitment_bps),
            ) for bps in thresholds if period.capacity > ZERO
                and token_charge(10000, amount) >= token_charge(bps, period.capacity)]
            metrics.extend((which, 0) for which, reached in (
                ("actual_overrun", period.spent > period.capacity),
                ("commitment_overrun", committed > period.capacity),
                ("unresolved", unknown),
                ("projection_blocked", period.blocked),
            ) if reached)
            observation = {
                "known_usd": str(period.spent), "held_usd": str(period.held),
                "commitment_usd": str(committed), "exposed_hold_usd": str(period.exposed),
                "capacity_usd": str(period.capacity), "ratios_available": period.capacity > ZERO,
                "unresolved": unknown, "blocked": period.blocked, "revision": period.revision,
            }
            for metric, bps in metrics:
                event_key = f"{metric}/{bps}"
                if (metric, bps) not in issued and event_key not in pending:
                    pending[event_key] = {
                        "id": str(uuid4()), "metric": metric, "threshold_bps": bps, "cause": cause,
                        "created_at": when.isoformat(), "observation": observation,
                    }
            state.pending = pending
            session.flush()
        if pending:
            with session.begin_nested():
                _flush_events(session, state, active)
            record("finance.warning", "accepted")
    except (SQLAlchemyError, ValueError, ArithmeticError):
        # When event insertion fails, the first savepoint has already journaled
        # the observations. Inability to persist even the journal is logged.
        logger.warning("Budget warning projection unavailable", extra={"period_id": str(period.id)})
        record("finance.warning", "unavailable")
