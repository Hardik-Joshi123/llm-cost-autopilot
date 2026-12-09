"""Classify only normalized errors and trusted upstream transport evidence."""

from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import random
from typing import Callable, Literal
from uuid import UUID

from llm_cost_router.core.exceptions import (
    CircuitOpenError, ExecutionDeadlineExceeded, ProviderAuthenticationError, ProviderError, ProviderRateLimitError,
    ProviderTimeoutError, ProviderUnavailableError, ReliabilityStateUnavailable,
)
from llm_cost_router.reliability.policy import RetryPolicy

Category = Literal["connection", "rate_limited", "unavailable", "server_error", "timeout", "authentication", "excluded"]
Transport = Literal["possible_dispatch", "upstream_rejected", "excluded"]


@dataclass(frozen=True)
class Failure:
    kind: Category
    dispatch: Transport
    retry_after: float | None = None

    @property
    def circuit_failure(self) -> bool:
        return self.kind in ("connection", "unavailable", "server_error", "timeout")


@dataclass(frozen=True)
class RetryStep:
    attempt: UUID
    failure: Failure
    remaining_seconds: float
    reason: str
    delay_seconds: float | None = None


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    if not isinstance(value, str) or len(value) > 128:
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal():
        return float(int(value))
    try:
        target = parsedate_to_datetime(value)
        if target.tzinfo is None:
            return None
        return max(0.0, (target - (now or datetime.now(UTC))).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def classify(error: BaseException) -> Failure:
    if isinstance(error, (CircuitOpenError, ReliabilityStateUnavailable)):
        return Failure("excluded", "excluded")
    if isinstance(error, ExecutionDeadlineExceeded) and error.boundary not in ("attempt", "stream_first", "stream_idle", "stream_total"):
        return Failure("excluded", "excluded")
    if isinstance(error, ProviderTimeoutError):
        return Failure("timeout", "possible_dispatch")
    if isinstance(error, ProviderAuthenticationError) and error.upstream_status in (401, 403):
        return Failure("authentication", "upstream_rejected")
    if isinstance(error, ProviderRateLimitError):
        dispatch: Transport = "upstream_rejected" if error.upstream_status == 429 else "possible_dispatch"
        return Failure("rate_limited", dispatch, error.retry_after)
    if isinstance(error, ProviderError):
        if error.transport_failure:
            return Failure("connection", "possible_dispatch")
        if isinstance(error, ProviderUnavailableError):
            return Failure("unavailable", "possible_dispatch", error.retry_after)
        if error.upstream_status in (500, 502, 503, 504, 529):
            return Failure("server_error", "possible_dispatch", error.retry_after)
    return Failure("excluded", "excluded")


def retry_step(
    policy: RetryPolicy, attempt: UUID, failure: Failure, count: int, remaining: float,
    *, draw: Callable[[], float] = random,
) -> RetryStep:
    if count >= policy.max_attempts:
        return RetryStep(attempt, failure, remaining, "attempt_limit")
    if failure.kind not in policy.allowed or failure.dispatch == "excluded":
        return RetryStep(attempt, failure, remaining, "failure_excluded")
    if failure.dispatch == "possible_dispatch" and not policy.allow_ambiguous_dispatch:
        return RetryStep(attempt, failure, remaining, "ambiguous_dispatch_denied")
    raw = min(policy.max_wait_seconds, policy.base_seconds * policy.multiplier ** (count - 1))
    delay = max(raw * draw() if policy.jitter == "full" else raw, failure.retry_after or 0.0)
    if delay > policy.max_wait_seconds or delay >= remaining:
        return RetryStep(attempt, failure, remaining, "delay_exceeds_allowance")
    return RetryStep(attempt, failure, remaining, "retry_authorized", delay)
