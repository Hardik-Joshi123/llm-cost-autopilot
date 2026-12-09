"""Single-process circuit state with one generation-scoped half-open trial."""

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

from llm_cost_router.core.exceptions import CircuitOpenError, ReliabilityStateUnavailable
from llm_cost_router.reliability.policy import CircuitPolicy

Deployment = tuple[str, str]
CircuitState = Literal["disabled", "closed", "open", "half_open"]
Signal = Literal["success", "failure", "neutral"]


@dataclass(frozen=True)
class Permit:
    key: Deployment
    epoch: UUID
    trial: bool = False


@dataclass
class _Record:
    epoch: UUID = field(default_factory=uuid4)
    failures: int = 0
    opens_until: float | None = None
    trial: bool = False


class CircuitBreaker:
    def __init__(self, policy: CircuitPolicy, *, clock: Callable[[], float] = monotonic, capacity: int = 256):
        self.policy = policy
        self.clock = clock
        self.capacity = capacity
        self._records: dict[Deployment, _Record] = {}
        self._lock = Lock()

    def acquire(self, key: Deployment) -> Permit | None:
        if not self.policy.enabled:
            return None
        with self._lock:
            row = self._records.get(key)
            if row is None:
                if len(self._records) >= self.capacity:
                    clean = next((k for k, v in self._records.items() if v.failures == 0 and v.opens_until is None), None)
                    if clean is None:
                        raise ReliabilityStateUnavailable("Circuit state is at capacity.")
                    del self._records[clean]
                self._records[key] = row = _Record()
            if row.opens_until is None:
                return Permit(key, row.epoch)
            if self.clock() < row.opens_until or row.trial:
                raise CircuitOpenError("The selected deployment cannot accept a trial.")
            row.trial = True
            return Permit(key, row.epoch, trial=True)

    def record(self, permit: Permit | None, signal: Signal) -> None:
        if permit is None:
            return
        with self._lock:
            row = self._records.get(permit.key)
            if row is None or row.epoch != permit.epoch:
                return
            if permit.trial:
                self._records[permit.key] = _Record() if signal == "success" else _Record(
                    failures=self.policy.failure_threshold, opens_until=self.clock() + self.policy.cooldown_seconds,
                )
            elif signal == "success":
                row.failures = 0
            elif signal == "failure":
                row.failures += 1
                if row.failures >= self.policy.failure_threshold:
                    self._records[permit.key] = _Record(
                        failures=row.failures, opens_until=self.clock() + self.policy.cooldown_seconds,
                    )

    def state(self, key: Deployment) -> CircuitState:
        if not self.policy.enabled:
            return "disabled"
        with self._lock:
            row = self._records.get(key)
            if row is None or row.opens_until is None:
                return "closed"
            return "half_open" if row.trial or self.clock() >= row.opens_until else "open"
