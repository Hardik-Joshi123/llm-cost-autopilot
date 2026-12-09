"""Short-lived operational observations. Configuration and circuit are independent."""

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import UUID

from llm_cost_router.reliability.circuit import CircuitState, Deployment
from llm_cost_router.reliability.retry import Category

HealthState = Literal["unknown", "healthy", "unavailable", "rate_limited", "misconfigured", "stale"]
ObservationKind = Literal["success", "connection", "unavailable", "server_error", "timeout", "rate_limited", "authentication"]
Origin = Literal["accounted_execution", "synthetic_fixture"]
_OPERATIONAL_FAILURES = frozenset(("connection", "unavailable", "server_error", "timeout"))


@dataclass(frozen=True)
class Observation:
    attempt_id: UUID
    kind: ObservationKind
    at: datetime
    tick: float
    origin: Origin
    reported_model: str | None
    latency_ms: float | None


@dataclass(frozen=True)
class Health:
    key: Deployment
    configured: bool
    adapter_available: bool
    credential_configured: bool | None
    circuit: CircuitState
    status: HealthState
    successes: int
    failures: int
    last_success: datetime | None
    last_failure: datetime | None
    last_failure_kind: Category | None
    latest: Observation | None
    age_seconds: float | None
    window_seconds: float
    backend: str = "local"
    scope: str = "deployment"


class HealthMonitor:
    def __init__(self, fresh: float, retention: float, *, clock: Callable[[], float] = monotonic):
        self.fresh = fresh
        self.retention = retention
        self.clock = clock
        self._rows: OrderedDict[Deployment, deque[Observation]] = OrderedDict()
        self._lock = Lock()

    def observe(
        self, key: Deployment, attempt_id: UUID, kind: ObservationKind, origin: Origin,
        reported_model: str | None, latency_ms: float | None,
    ) -> None:
        with self._lock:
            tick = self.clock()
            rows = self._rows.setdefault(key, deque(maxlen=32))
            while rows and tick - rows[0].tick >= self.retention:
                rows.popleft()
            if any(item.attempt_id == attempt_id for item in rows):
                return
            rows.append(Observation(attempt_id, kind, datetime.now(UTC), tick, origin, reported_model, latency_ms))
            self._rows.move_to_end(key)
            if len(self._rows) > 256:
                self._rows.popitem(last=False)

    def forget(self, key: Deployment) -> None:
        with self._lock:
            self._rows.pop(key, None)

    def snapshot(self, key: Deployment, *, adapter: bool, credential: bool | None, circuit: CircuitState) -> Health:
        with self._lock:
            now = self.clock()
            recorded = self._rows.get(key)
            while recorded and now - recorded[0].tick >= self.retention:
                recorded.popleft()
            if not recorded:
                self._rows.pop(key, None)
            rows = tuple(recorded or ())
        latest = rows[-1] if rows else None
        age = now - latest.tick if latest else None
        configured = adapter and credential is not False
        state: HealthState = "unknown"
        if not configured:
            state = "misconfigured"
        elif latest and age is not None:
            if age >= self.fresh:
                state = "stale"
            elif latest.kind == "success":
                state = "healthy"
            elif latest.kind == "rate_limited":
                state = "rate_limited"
            elif latest.kind == "authentication":
                state = "misconfigured"
            else:
                state = "unavailable"
        recent = tuple(row for row in rows if now - row.tick < self.fresh)
        success = next((row for row in reversed(rows) if row.kind == "success"), None)
        failure = next((row for row in reversed(rows) if row.kind != "success"), None)
        return Health(key, configured, adapter, credential, circuit, state, sum(r.kind == "success" for r in recent),
                      sum(r.kind in _OPERATIONAL_FAILURES for r in recent), success.at if success else None,
                      failure.at if failure else None, failure.kind if failure else None, latest, age, self.fresh)
