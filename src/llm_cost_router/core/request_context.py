"""Application request and trace correlation."""

import re
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import uuid4


_ID = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", re.ASCII)


@dataclass(frozen=True)
class RequestContext:
    request_id: str
    trace_id: str


current_request: ContextVar[RequestContext | None] = ContextVar("current_request", default=None)


def correlation_id(values: list[str]) -> str:
    """Accept one canonical UUID4 hex value, or generate an independent ID."""
    if len(values) == 1 and _ID.fullmatch(values[0]):
        return values[0]
    return uuid4().hex
