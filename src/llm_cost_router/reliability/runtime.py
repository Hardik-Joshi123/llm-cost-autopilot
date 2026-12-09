"""Request-scoped policy binding and provider observation without external I/O."""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import Literal, TypeVar
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from llm_cost_router.core.exceptions import ReliabilityStateUnavailable
from llm_cost_router.observability import get_logger
from llm_cost_router.providers.interface import BaseProvider, ProviderRequest, ProviderResponseChunk, ProviderResponse
from llm_cost_router.reliability.circuit import CircuitBreaker, Deployment, Permit, Signal
from llm_cost_router.reliability.deadline import Deadline
from llm_cost_router.reliability.health import Health, HealthMonitor, ObservationKind, Origin
from llm_cost_router.reliability.policy import ReliabilityPolicy
from llm_cost_router.reliability.retry import classify
from llm_cost_router.reliability.redis_circuit import RedisCircuit

logger = get_logger("reliability")
T = TypeVar("T")


@dataclass(frozen=True)
class Execution:
    runtime: "Reliability"
    deadline: Deadline

    @contextmanager
    def bind(self) -> Iterator[None]:
        token = active_execution.set(self)
        try:
            yield
        finally:
            active_execution.reset(token)

    def request(self, request: ProviderRequest, adapter_cap: float) -> ProviderRequest:
        seconds = min(self.deadline.require(), self.runtime.policy.attempt_seconds, request.timeout or adapter_cap)
        return request.model_copy(update={"timeout": seconds})


active_execution: ContextVar[Execution | None] = ContextVar("provider_execution", default=None)


async def within_execution(call: Callable[[], Awaitable[T]]) -> T:
    execution = active_execution.get()
    return await execution.deadline.run(call) if execution is not None else await call()


class Reliability:
    def __init__(self, policy: ReliabilityPolicy, *, clock: Callable[[], float] = monotonic, origin: Origin = "accounted_execution",
                 redis_client=None):
        self.policy = policy
        self.clock = clock
        self.origin = origin
        self.circuit = (RedisCircuit(policy.circuit, redis_client) if policy.circuit.backend == "redis" and policy.circuit.enabled
                        else CircuitBreaker(policy.circuit, clock=clock))
        self.health = HealthMonitor(policy.health_fresh_seconds, policy.health_retention_seconds, clock=clock)

    def foreground(self) -> Execution:
        return Execution(self, Deadline.after(self.policy.foreground_seconds, self.clock))

    async def background(self, callback: Callable[..., Awaitable[T]], *args) -> T:
        execution = Execution(self, Deadline.after(self.policy.verification_seconds, self.clock, boundary="verification"))
        with execution.bind():
            return await callback(*args)

    def snapshot(self, key: Deployment, *, adapter: bool, credential: bool | None) -> Health:
        return self.health.snapshot(key, adapter=adapter, credential=credential, circuit=self.circuit.state(key))

    async def admission(self, key: Deployment, deadline: Deadline) -> Permit | None:
        if isinstance(self.circuit, RedisCircuit):
            return await deadline.run(lambda: run_in_threadpool(self.circuit.acquire, key))
        return self.circuit.acquire(key)

    async def release(self, permit: Permit | None) -> None:
        if permit is not None:
            try:
                if isinstance(self.circuit, RedisCircuit):
                    await run_in_threadpool(self.circuit.record, permit, "neutral")
                else:
                    self.circuit.record(permit, "neutral")
            except ReliabilityStateUnavailable:
                logger.warning("Shared circuit observation unavailable")

    def record(
        self, key: Deployment, permit: Permit | None, attempt_id: UUID, *,
        invoked: bool, observed: ProviderResponse | ProviderResponseChunk | None, error: BaseException | None,
        elapsed_ms: float | None,
    ) -> None:
        signal: Signal = "neutral"
        kind: ObservationKind | None = None
        if invoked:
            if error is None and observed is not None and (
                observed.metadata.get("outcome") != "incomplete" if isinstance(observed, ProviderResponse) else observed.outcome != "incomplete"
            ):
                signal, kind = "success", "success"
            elif error is not None:
                failure = classify(error)
                if failure.circuit_failure:
                    signal = "failure"
                if failure.kind != "excluded":
                    kind = failure.kind
        try:
            self.circuit.record(permit, signal)
        except ReliabilityStateUnavailable:
            logger.warning("Shared circuit observation unavailable")
        if kind is not None:
            try:
                from llm_cost_router.cost.ledger_evidence import safe_identifier
                reported = safe_identifier(observed.reported_model) if observed else None
                self.health.observe(key, attempt_id, kind, self.origin, reported, elapsed_ms)
            except Exception:
                self.health.forget(key)
                logger.warning("Provider health observation unavailable")


ProbeState = Literal["metadata_reachable", "metadata_unavailable", "unsupported", "timeout"]


async def probe_metadata(adapter: BaseProvider, seconds: float = 5.0) -> ProbeState:
    """Explicit operator use of a known metadata-only operation."""
    from llm_cost_router.providers import AnthropicAdapter, OllamaAdapter, OpenAIAdapter
    if type(adapter) not in (OpenAIAdapter, AnthropicAdapter, OllamaAdapter):
        return "unsupported"
    from llm_cost_router.core.exceptions import ExecutionDeadlineExceeded
    try:
        result = await Deadline.after(min(seconds, 5.0), boundary="probe").run(adapter.check_health)
    except ExecutionDeadlineExceeded:
        return "timeout"
    return "metadata_reachable" if result else "metadata_unavailable"
