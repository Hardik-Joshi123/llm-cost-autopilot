"""Monotonic execution allowances. Bookkeeping can outlive generation."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import math
from time import monotonic
from typing import TypeVar

from llm_cost_router.core.exceptions import ExecutionDeadlineExceeded

T = TypeVar("T")


@dataclass(frozen=True)
class Deadline:
    expires: float
    clock: Callable[[], float] = monotonic
    boundary: str = "foreground"

    @classmethod
    def after(cls, seconds: float, clock: Callable[[], float] = monotonic, *, boundary: str = "foreground") -> "Deadline":
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Deadline duration must be positive and finite.")
        return cls(clock() + seconds, clock, boundary)

    def remaining(self) -> float:
        return max(0.0, self.expires - self.clock())

    def require(self) -> float:
        remaining = self.remaining()
        if remaining <= 0:
            raise ExecutionDeadlineExceeded(self.boundary)
        return remaining

    def child(self, seconds: float, boundary: str) -> "Deadline":
        child = Deadline.after(seconds, self.clock, boundary=boundary)
        return child if child.expires < self.expires else self

    async def run(self, call: Callable[[], Awaitable[T]]) -> T:
        timer = asyncio.timeout(self.require())
        try:
            async with timer:
                return await call()
        except TimeoutError:
            if timer.expired():
                raise ExecutionDeadlineExceeded(self.boundary) from None
            raise
