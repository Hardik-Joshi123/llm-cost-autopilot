"""Operator settings for the opt-in accounted reliability path."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_serializer, model_validator

from llm_cost_router.evaluation.parsing import MAX_JSON_CHARS, structured

Seconds = Annotated[float, Field(strict=True, gt=0, le=600, allow_inf_nan=False)]
RetryKind = Literal["connection", "rate_limited", "unavailable", "server_error", "timeout"]
Identifier = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class RetryPolicy(Frozen):
    max_attempts: Annotated[int, Field(strict=True, ge=1, le=3)] = 1
    allowed: tuple[RetryKind, ...] = ("rate_limited", "connection", "unavailable")
    allow_ambiguous_dispatch: StrictBool = False
    base_seconds: Seconds = 0.25
    max_wait_seconds: Seconds = 5.0
    multiplier: Annotated[float, Field(strict=True, ge=1, le=4, allow_inf_nan=False)] = 2.0
    jitter: Literal["full", "none"] = "full"

    @model_validator(mode="after")
    def check_backoff(self) -> Self:
        if self.base_seconds > self.max_wait_seconds or len(self.allowed) != len(set(self.allowed)):
            raise ValueError("Invalid retry backoff or repeated category.")
        return self


class CircuitPolicy(Frozen):
    enabled: StrictBool = False
    failure_threshold: Annotated[int, Field(strict=True, ge=1, le=20)] = 3
    cooldown_seconds: Seconds = 30.0
    backend: Literal["local", "redis"] = "local"
    namespace: Identifier | None = None
    trial_seconds: Annotated[float, Field(strict=True, ge=660, le=1800)] = 660

    @model_validator(mode="after")
    def check_namespace(self) -> Self:
        if self.backend == "redis" and not self.namespace:
            raise ValueError("Shared circuits need a deployment namespace.")
        return self

    @model_serializer(mode="wrap")
    def serialize_legacy_defaults(self, handler):
        data = handler(self)
        if self.backend == "local" and self.namespace is None and self.trial_seconds == 660:
            data.pop("namespace", None)
            data.pop("trial_seconds", None)
        return data


class ReliabilityPolicy(Frozen):
    id: Identifier
    version: Identifier = "1"
    schema_version: Literal["provider-reliability-v1"] = "provider-reliability-v1"
    foreground_seconds: Seconds = 60.0
    attempt_seconds: Seconds = 30.0
    first_content_seconds: Seconds = 15.0
    stream_idle_seconds: Seconds = 15.0
    stream_total_seconds: Seconds = 60.0
    verification_seconds: Seconds = 45.0
    recovery_seconds: Seconds = 35.0
    health_fresh_seconds: Seconds = 60.0
    health_retention_seconds: Seconds = 300.0
    retry: RetryPolicy = RetryPolicy()
    circuit: CircuitPolicy = CircuitPolicy()

    @model_validator(mode="after")
    def check_retention(self) -> Self:
        if self.health_fresh_seconds > self.health_retention_seconds:
            raise ValueError("Health retention must cover the freshness window.")
        return self

    @property
    def fingerprint(self) -> str:
        data = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return sha256(data.encode()).hexdigest()


def load_policy(path: Path | None) -> ReliabilityPolicy:
    if path is None:
        raise ValueError("A reliability policy file is required.")
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_CHARS + 1)
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError("Reliability policy file is too large.")
    structured(raw.decode("utf-8"))
    return ReliabilityPolicy.model_validate_json(raw)
