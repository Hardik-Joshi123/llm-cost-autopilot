"""Immutable operator policy inputs for comparable ranking."""

from decimal import Decimal
from hashlib import sha256
import json
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, StrictBool, model_validator

from llm_cost_router.router.prediction_evidence import Frozen, Identifier, LatencyTarget, QualityMethod

RoutingMode = Literal["legacy", "shadow", "intelligent"]
Objective = Literal["cost", "latency", "quality"]
OBJECTIVES: tuple[Objective, ...] = ("cost", "latency", "quality")


def _exact(value: object) -> object:
    if not isinstance(value, (str, int, Decimal)) or isinstance(value, bool):
        raise ValueError("Policy numbers require exact decimal strings or integers.")
    try:
        number = Decimal(value)
    except ArithmeticError:
        raise ValueError("Invalid policy decimal.") from None
    if not number.is_finite() or abs(int(number.as_tuple().exponent)) > 40:
        raise ValueError("Policy decimals require bounded finite precision.")
    return number


Exact = Annotated[Decimal, BeforeValidator(_exact), Field(ge=-1_000_000_000, le=1_000_000_000, allow_inf_nan=False)]
PositiveOrZero = Annotated[Exact, Field(ge=0)]


class Bounds(Frozen):
    lower: Exact
    upper: Exact

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.lower >= self.upper:
            raise ValueError("Utility anchors must be strictly increasing.")
        return self


class Weights(Frozen):
    cost: PositiveOrZero = Decimal(0)
    latency: PositiveOrZero = Decimal(0)
    quality: PositiveOrZero = Decimal(0)

    @model_validator(mode="after")
    def enabled(self) -> Self:
        if not any(getattr(self, item) for item in OBJECTIVES):
            raise ValueError("At least one objective must have positive weight.")
        return self


def _canonical(value: object) -> object:
    if isinstance(value, Decimal):
        if not value:
            return "0"
        literal = format(value, "f")
        return literal.rstrip("0").rstrip(".") if "." in literal else literal
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and value == 0:
        return 0.0
    return value


class RoutingPolicy(Frozen):
    version: Literal["routing-policy-v1"] = "routing-policy-v1"
    id: Identifier
    weights: Weights
    cost: Bounds = Bounds(lower=Decimal(0), upper=Decimal(".020"))
    latency: Bounds = Bounds(lower=Decimal(0), upper=Decimal(3000))
    quality: Bounds = Bounds(lower=Decimal(0), upper=Decimal(1))
    currency: Literal["USD"] = "USD"
    latency_target: LatencyTarget = "adapter_completion"
    quality_method: QualityMethod | None = None
    max_foreground_cost: PositiveOrZero | None = None
    max_latency_ms: PositiveOrZero | None = None
    min_quality: Exact | None = None
    allow: Annotated[tuple[Identifier, ...], Field(max_length=32)] = ()
    deny: Annotated[tuple[Identifier, ...], Field(max_length=32)] = ()
    minimum_history_samples: Annotated[int, Field(strict=True, ge=5, le=4096)] = 5
    allow_scenario_cost: StrictBool = False
    allow_unknown_context: StrictBool = True
    allow_estimated_context_pressure: StrictBool = False
    allow_unverified_availability: StrictBool = True
    missing: Literal["require_complete"] = "require_complete"
    cold_start: Literal["legacy_compatible", "reject"] = "legacy_compatible"
    tie_break: Literal["canonical_identity"] = "canonical_identity"

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.cost.lower < 0 or self.latency.lower < 0:
            raise ValueError("Cost and latency anchors must be nonnegative.")
        if (set(self.allow) & set(self.deny) or len(self.allow) != len(set(self.allow))
                or len(self.deny) != len(set(self.deny))):
            raise ValueError("Candidate lists must be distinct and disjoint.")
        method = self.quality_method
        if self.weights.quality or self.min_quality is not None:
            if method is None or method.evaluator is None or method.reference is None:
                raise ValueError("Quality requires an explicit evaluator, reference and method.")
        if method is not None:
            low, high = Decimal(str(method.scale_min)), Decimal(str(method.scale_max))
            if self.weights.quality and not low <= self.quality.lower < self.quality.upper <= high:
                raise ValueError("Quality anchors must lie within the selected measurement scale.")
            if self.min_quality is not None and not low <= self.min_quality <= high:
                raise ValueError("Quality threshold must lie within the selected measurement scale.")
        return self

    @property
    def fingerprint(self) -> str:
        raw = self.model_dump()
        raw["allow"], raw["deny"] = sorted(self.allow), sorted(self.deny)
        data = json.dumps(_canonical(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(data.encode("utf-8")).hexdigest()
