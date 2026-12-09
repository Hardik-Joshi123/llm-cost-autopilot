"""Versioned price schedules for exact provider-native identities."""

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from llm_cost_router.models.registry import get_model


def _exact_decimal(value: object) -> object:
    if type(value) not in (str, int, Decimal):
        raise ValueError("Rates require exact decimal strings, integers or Decimal values.")
    return value


Name = Annotated[str, Field(strict=True, min_length=1, pattern=r"^\S+$")]
Rate = Annotated[Decimal, BeforeValidator(_exact_decimal), Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(strict=True, ge=0)]
UTCDateTime = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]


class PricingRates(BaseModel):
    """Rates in USD per million tokens. None denotes an unavailable rate."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    standard_input: Rate | None = None
    standard_output: Rate | None = None
    cached_input: Rate | None = None
    cache_write: Rate | None = None
    cache_write_5m: Rate | None = None
    cache_write_1h: Rate | None = None


class PricingConditions(BaseModel):
    """Exact commercial dimensions and an optional half-open prompt-size range."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    service_tier: Name
    region: Name
    channel: Name
    modality: Literal["text"] = "text"
    speed: Name = "standard"
    min_prompt_tokens: Count | None = None
    max_prompt_tokens_exclusive: Count | None = None

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.max_prompt_tokens_exclusive is not None and self.max_prompt_tokens_exclusive <= (
            self.min_prompt_tokens or 0
        ):
            raise ValueError("Pricing prompt-size ranges must be nonempty.")
        return self

    @property
    def dimensions(self) -> tuple[str, str, str, str, str]:
        return self.service_tier, self.region, self.channel, self.modality, self.speed


class PricingContext(BaseModel):
    """Trusted facts about the execution. Absent facts do not select a rate."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    execution: Literal["cloud_api", "operator_confirmed_local"] | None = None
    service_tier: Name | None = None
    region: Name | None = None
    channel: Name | None = None
    modality: Name | None = None
    speed: Name | None = None
    prompt_tokens: Count | None = None

    @property
    def dimensions(self) -> tuple[str | None, ...]:
        return self.service_tier, self.region, self.channel, self.modality, self.speed


class PricingRecord(BaseModel):
    """Immutable price version. Undated observations cannot price historical usage."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: Name
    provider: Name
    native_model: Name
    revision: Name | None = None
    currency: Literal["USD"] = "USD"
    unit: Literal["per_million_tokens"] = "per_million_tokens"
    conditions: PricingConditions
    rates: PricingRates
    provenance: str = Field(strict=True, pattern=r"\S")
    verification: Literal["documented", "operator_configured", "legacy_unverified"]
    observed_on: date | None = None
    observation_id: Name | None = None
    application_approved_at: UTCDateTime | None = None
    effective_from: UTCDateTime | None = None
    effective_until: UTCDateTime | None = None

    @model_validator(mode="after")
    def validate_effective_period(self) -> Self:
        if self.effective_until is not None and (
            self.effective_from is None or self.effective_until <= self.effective_from
        ):
            raise ValueError("Pricing requires a nonempty effective interval.")
        if self.verification == "documented" and self.observed_on is None:
            raise ValueError("Documented pricing requires a verification date.")
        if self.verification == "legacy_unverified" and self.effective_from is not None:
            raise ValueError("Unverified legacy prices cannot form an effective schedule.")
        if self.observation_id is not None and (self.observed_on is None or self.application_approved_at is None):
            raise ValueError("An activated observation requires its verification and approval dates.")
        if self.application_approved_at is not None and (
            self.verification != "operator_configured"
            or self.effective_from is None or self.effective_from < self.application_approved_at
            or (self.observed_on is not None and self.application_approved_at.date() < self.observed_on)
        ):
            raise ValueError("Application pricing begins at or after approval of the available evidence.")
        return self

    @property
    def identity(self) -> tuple[str, str, str | None]:
        return self.provider, self.native_model, self.revision


PricingStatus = Literal[
    "resolved", "unknown_model_price", "conditions_unresolved", "outside_effective_interval",
    "effective_date_unknown", "legacy_unverified", "local_no_api_charge",
]


class PricingResolution(NamedTuple):
    """An applicable price version or the reason resolution stopped."""

    status: PricingStatus
    record: PricingRecord | None = None


class PricingRegistry(BaseModel):
    """Validated operator configuration containing all retained pricing versions."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    records: tuple[PricingRecord, ...]

    @model_validator(mode="after")
    def validate_unique_versions(self) -> Self:
        ids: set[str] = set()
        schedules: dict[tuple, list[PricingRecord]] = {}
        for record in self.records:
            if record.id in ids:
                raise ValueError("Duplicate pricing record ID.")
            ids.add(record.id)
            if record.effective_from is None:
                continue
            bucket = schedules.setdefault((record.identity, record.conditions.dimensions), [])
            for other in bucket:
                assert other.effective_from is not None
                a, b = record.conditions, other.conditions
                time_overlap = (
                    (other.effective_until is None or record.effective_from < other.effective_until)
                    and (record.effective_until is None or other.effective_from < record.effective_until)
                )
                size_overlap = (
                    (b.max_prompt_tokens_exclusive is None or (a.min_prompt_tokens or 0) < b.max_prompt_tokens_exclusive)
                    and (a.max_prompt_tokens_exclusive is None or (b.min_prompt_tokens or 0) < a.max_prompt_tokens_exclusive)
                )
                if time_overlap and size_overlap:
                    raise ValueError("Overlapping pricing records for the same model and conditions.")
            bucket.append(record)
        return self

    def resolve(
        self,
        provider: str,
        native_model: str,
        *,
        at: datetime,
        context: PricingContext,
        revision: str | None = None,
    ) -> PricingResolution:
        if at.utcoffset() is None:
            raise ValueError("Pricing lookup requires a timezone-aware timestamp.")
        at = at.astimezone(UTC)
        if context.execution != "cloud_api":
            if provider == "ollama" and native_model.strip() and context.execution == "operator_confirmed_local":
                return PricingResolution("local_no_api_charge")
            return PricingResolution("conditions_unresolved")

        records = [record for record in self.records if record.identity == (provider, native_model, revision)]
        if not records:
            return PricingResolution("unknown_model_price")
        undated = unverified = eligible = False
        for record in records:
            conditions = record.conditions
            if context.dimensions != conditions.dimensions:
                continue
            size = context.prompt_tokens
            if conditions.min_prompt_tokens is not None and (size is None or size < conditions.min_prompt_tokens):
                continue
            limit = conditions.max_prompt_tokens_exclusive
            if limit is not None and (size is None or size >= limit):
                continue
            eligible = True
            if record.effective_from is None:
                unverified |= record.verification == "legacy_unverified"
                undated |= record.verification != "legacy_unverified"
                continue
            if record.effective_from <= at and (record.effective_until is None or at < record.effective_until):
                return PricingResolution("resolved", record)
        if not eligible:
            return PricingResolution("conditions_unresolved")
        if undated:
            return PricingResolution("effective_date_unknown")
        if unverified:
            return PricingResolution("legacy_unverified")
        return PricingResolution("outside_effective_interval")

    def resolve_alias(
        self, alias: str, *, at: datetime, context: PricingContext, revision: str | None = None,
    ) -> PricingResolution:
        model = get_model(alias)
        return self.resolve(model.provider, model.provider_model_name, at=at, context=context, revision=revision)


_STANDARD = PricingConditions(service_tier="standard", region="global", channel="direct")
_OBSERVED = date(2026, 12, 3)

# Observations are archived separately from dated, applicable schedules. Model ID
# bindings are explicit so a routing alias update cannot transfer a price.
DEFAULT_PRICING = PricingRegistry(records=(
    PricingRecord(
        id="openai-gpt-4o-mini-observed-2026-12-03", provider="openai", native_model="gpt-4o-mini",
        conditions=_STANDARD,
        rates=PricingRates.model_validate({"standard_input": "0.15", "standard_output": "0.60", "cached_input": "0.075"}),
        provenance="https://developers.openai.com/api/docs/models/gpt-4o-mini",
        verification="documented", observed_on=_OBSERVED,
    ),
    PricingRecord(
        id="openai-gpt-4o-observed-2026-12-03", provider="openai", native_model="gpt-4o",
        conditions=_STANDARD,
        rates=PricingRates.model_validate({"standard_input": "2.50", "standard_output": "10.00", "cached_input": "1.25"}),
        provenance="https://developers.openai.com/api/docs/models/gpt-4o",
        verification="documented", observed_on=_OBSERVED,
    ),
    PricingRecord(
        id="anthropic-haiku-4-5-observed-2026-12-03", provider="anthropic", native_model="claude-haiku-4-5-20251001",
        conditions=_STANDARD,
        rates=PricingRates.model_validate({
            "standard_input": "1.00", "standard_output": "5.00", "cached_input": "0.10",
            "cache_write_5m": "1.25", "cache_write_1h": "2.00",
        }),
        provenance="https://platform.claude.com/docs/en/models/haiku-4-5/overview",
        verification="documented", observed_on=_OBSERVED,
    ),
    PricingRecord(
        id="anthropic-sonnet-5-observed-2026-12-03", provider="anthropic", native_model="claude-sonnet-5",
        conditions=_STANDARD,
        rates=PricingRates.model_validate({
            "standard_input": "2.00", "standard_output": "10.00", "cached_input": "0.20",
            "cache_write_5m": "2.50", "cache_write_1h": "4.00",
        }),
        provenance="https://platform.claude.com/docs/en/models/sonnet-5/overview",
        verification="documented", observed_on=_OBSERVED,
    ),
    PricingRecord(
        id="gemini-3-flash-legacy-configured", provider="gemini", native_model="gemini-3-flash",
        conditions=_STANDARD,
        rates=PricingRates.model_validate({"standard_input": "0.50", "standard_output": "3.00"}),
        provenance="src/llm_cost_router/models/registry.py (legacy flat-rate estimate; native ID unverified)",
        verification="legacy_unverified",
    ),
))
