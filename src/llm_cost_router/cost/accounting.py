"""Classify normalized usage for a single provider invocation."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from llm_cost_router.cost.pricing import PricingContext, PricingRegistry, PricingResolution
from llm_cost_router.providers.interface import TokenUsage


QuantitySource = Literal["reported", "derived", "unknown"]
RateCategory = Literal[
    "standard_input", "standard_output", "cached_input", "cache_write", "cache_write_5m", "cache_write_1h",
]


@dataclass(frozen=True)
class TokenQuantity:
    count: int | None = None
    source: QuantitySource = "unknown"

    def __post_init__(self) -> None:
        if self.count is None:
            if self.source != "unknown":
                raise ValueError("Missing counts must have unknown provenance.")
        elif type(self.count) is not int or self.count < 0 or self.source not in ("reported", "derived"):
            raise ValueError("Known token quantities must be nonnegative integers with provenance.")


UNKNOWN = TokenQuantity()


@dataclass(frozen=True)
class InputAccounting:
    native: TokenQuantity = UNKNOWN
    inclusive: TokenQuantity = UNKNOWN
    standard: TokenQuantity = UNKNOWN
    cached_read: TokenQuantity = UNKNOWN
    cache_creation: TokenQuantity = UNKNOWN
    tool_prompt: TokenQuantity = UNKNOWN
    local_cached_prompt: TokenQuantity = UNKNOWN
    local_uncached_prompt: TokenQuantity = UNKNOWN
    cache_write_5m: TokenQuantity = UNKNOWN
    cache_write_1h: TokenQuantity = UNKNOWN


@dataclass(frozen=True)
class InputEvidence:
    provider: str
    native_model: str
    input: InputAccounting
    inconsistencies: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class OutputAccounting:
    native: TokenQuantity = UNKNOWN
    standard: TokenQuantity = UNKNOWN
    reasoning: TokenQuantity = UNKNOWN
    accepted_prediction: TokenQuantity = UNKNOWN
    rejected_prediction: TokenQuantity = UNKNOWN
    partial_standard: TokenQuantity = UNKNOWN


@dataclass(frozen=True)
class BillableUsage:
    provider: str
    native_model: str
    input: InputAccounting
    output: OutputAccounting
    total_tokens: int | None
    total_source: QuantitySource | None
    web_search_requests: int | None
    web_fetch_requests: int | None
    cache_allocation_complete: bool
    cache_storage_usage_unobserved: bool
    inconsistencies: tuple[str, ...]
    limitations: tuple[str, ...]

    @property
    def token_quantities_complete(self) -> bool:
        return (
            not self.inconsistencies
            and self.input.standard.count is not None and self.output.standard.count is not None
            and self.cache_allocation_complete
            and (self.provider != "gemini" or self.input.tool_prompt.count == 0)
        )

    @property
    def disjoint_quantities(self) -> tuple[tuple[RateCategory, TokenQuantity], ...]:
        output = self.output.standard if self.output.standard.count is not None else self.output.partial_standard
        # A reported OpenAI write can leave the Chat Completions read/write
        # partition uncertain. Preserve the read metric without pricing it.
        cached_read = UNKNOWN if "openai_cache_write_allocation_unresolved" in self.limitations else self.input.cached_read
        return (
            ("standard_input", self.input.standard), ("standard_output", output),
            ("cached_input", cached_read), ("cache_write_5m", self.input.cache_write_5m),
            ("cache_write_1h", self.input.cache_write_1h),
        )


@dataclass(frozen=True)
class AccountingBasis:
    """Readiness of token pricing. Separate charges can still be unresolved."""

    usage: BillableUsage
    price: PricingResolution
    required_rates: tuple[RateCategory, ...]
    missing_rates: tuple[RateCategory, ...]
    context: PricingContext

    @property
    def ready_for_token_pricing(self) -> bool:
        return self.usage.token_quantities_complete and self.price.status == "resolved" and not self.missing_rates


class _UsageReader:
    def __init__(self, usage: TokenUsage | None) -> None:
        self.inconsistencies: set[str] = set()
        self.limitations: set[str] = set()
        self.raw: Mapping[str, object] = {}
        self.usage = usage if isinstance(usage, TokenUsage) else None
        if usage is None:
            self.limitations.add("usage_missing")
        elif self.usage is None:
            self.inconsistencies.add("malformed_usage")
        elif isinstance(self.usage.raw_usage, Mapping):
            self.raw = self.usage.raw_usage
        else:
            self.inconsistencies.add("malformed_raw_usage")

    def count(self, value: object, name: str, source: QuantitySource = "reported") -> TokenQuantity:
        if value is None:
            return UNKNOWN
        if type(value) is not int or value < 0:
            self.inconsistencies.add(f"invalid:{name}")
            return UNKNOWN
        return TokenQuantity(value, source)

    def native(self, field: str, raw_field: str) -> TokenQuantity:
        observed = self.count(getattr(self.usage, field, None), field)
        raw = self.raw_count(raw_field)
        if observed.count is not None and raw.count is not None and observed.count != raw.count:
            self.inconsistencies.add(f"conflict:{field}")
        return observed

    def raw_count(self, *path: str) -> TokenQuantity:
        value: object = self.raw
        for name in path:
            if value is None:
                return UNKNOWN
            if not isinstance(value, Mapping):
                self.inconsistencies.add(f"invalid:{'.'.join(path)}")
                return UNKNOWN
            value = value.get(name)
        return self.count(value, ".".join(path))

    def subset_remainder(self, quantity: TokenQuantity, name: str, *subsets: TokenQuantity) -> TokenQuantity:
        known_sum = sum(item.count for item in subsets if item.count is not None)
        if quantity.count is not None and known_sum > quantity.count:
            self.inconsistencies.add(f"conflict:{name}")
            return UNKNOWN
        if quantity.count is None or any(item.count is None for item in subsets):
            return UNKNOWN
        return TokenQuantity(quantity.count - known_sum, "derived")

    def check_inclusive(self, inclusive: TokenQuantity, *parts: TokenQuantity) -> None:
        known = sum(part.count for part in parts if part.count is not None)
        if inclusive.count is not None and (
            known > inclusive.count or (all(part.count is not None for part in parts) and known != inclusive.count)
        ):
            self.inconsistencies.add("conflict:input_tokens_total")

    def has_nontext_modality(self, *details: str) -> bool:
        nontext = False
        for name in details:
            values = self.raw.get(name)
            if values is None:
                continue
            if not isinstance(values, list):
                self.inconsistencies.add(f"invalid:{name}")
                continue
            for item in values:
                if not isinstance(item, Mapping):
                    self.inconsistencies.add(f"invalid:{name}")
                    continue
                count = self.count(item.get("token_count"), f"{name}.token_count")
                if item.get("modality") != "TEXT" and count.count != 0:
                    nontext = True
        return nontext


# These exact GPT-4o IDs use the earlier OpenAI caching schedule with no paid
# write allocation. Other models require explicit write evidence for the split.
_OPENAI_NO_WRITE_ALLOCATION = frozenset({
    "gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-11-20", "gpt-4o-mini", "gpt-4o-mini-2024-07-18",
})
_NATIVE_INPUT = {
    "openai": "prompt_tokens",
    "anthropic": "input_tokens",
    "gemini": "prompt_token_count",
    "ollama": "prompt_eval_count",
}
_NATIVE_OUTPUT = {
    "openai": "completion_tokens",
    "anthropic": "output_tokens",
    "gemini": "candidates_token_count",
    "ollama": "eval_count",
}


def _classify_input(provider: str, model: str, reader: _UsageReader) -> InputAccounting:
    field = _NATIVE_INPUT.get(provider)
    if field is None:
        reader.limitations.add("unsupported_provider")
        return InputAccounting(native=reader.count(getattr(reader.usage, "input_tokens", None), "input_tokens"))

    native = reader.native("input_tokens", field)
    normalized_total = getattr(reader.usage, "input_tokens_total", None)
    if provider == "anthropic":
        return _anthropic_input(reader, native, normalized_total)

    reader.check_inclusive(reader.count(normalized_total, "input_tokens_total"), native)
    if provider == "ollama":
        reader.limitations.add("ollama_usage_is_operational")
        reuse = reader.raw_count("prompt_eval_cached_count")
        if reuse.count is None:
            reader.limitations.add("local_cache_count_missing")
        return InputAccounting(
            native, native, local_cached_prompt=reuse,
            local_uncached_prompt=reader.subset_remainder(native, "ollama_prompt_cache_subset", reuse),
        )

    if provider == "gemini":
        cached = reader.raw_count("cached_content_token_count")
        standard = reader.subset_remainder(native, "gemini_prompt_cache_subset", cached)
        tool = reader.raw_count("tool_use_prompt_token_count")
        if tool.count != 0:
            reader.limitations.add("gemini_tool_prompt_allocation_unresolved")
        if cached.count is None:
            reader.limitations.add("cache_allocation_missing")
        if reader.has_nontext_modality("prompt_tokens_details", "cache_tokens_details", "tool_use_prompt_tokens_details"):
            reader.limitations.add("nontext_input_usage")
            standard = UNKNOWN
        return InputAccounting(native, native, standard=standard, cached_read=cached, tool_prompt=tool)

    cached = reader.raw_count("prompt_tokens_details", "cached_tokens")
    writes = reader.raw_count("prompt_tokens_details", "cache_write_tokens")
    remainder = reader.subset_remainder(native, "openai_prompt_cache_subset", cached)
    reader.subset_remainder(native, "openai_cache_write_subset", writes)
    # The GPT-4o schedule has no paid write allocation. For other models,
    # retain nonzero writes as evidence without assuming a disjoint TTL split.
    writes_inapplicable = writes.count == 0 or (writes.count is None and model in _OPENAI_NO_WRITE_ALLOCATION)
    standard = remainder if writes_inapplicable else UNKNOWN
    if cached.count is None or not writes_inapplicable:
        reader.limitations.add("cache_allocation_missing")
    if writes.count:
        reader.limitations.add("openai_cache_write_allocation_unresolved")
    openai_nontext = (reader.raw_count("prompt_tokens_details", name).count for name in ("audio_tokens", "image_tokens"))
    if any(openai_nontext):
        reader.limitations.add("nontext_input_usage")
        standard = UNKNOWN
    return InputAccounting(native, native, standard=standard, cached_read=cached, cache_creation=writes)


def _anthropic_input(reader: _UsageReader, native: TokenQuantity, reported_inclusive: object) -> InputAccounting:
    read = reader.raw_count("cache_read_input_tokens")
    write = reader.raw_count("cache_creation_input_tokens")
    write_5m = reader.raw_count("cache_creation", "ephemeral_5m_input_tokens")
    write_1h = reader.raw_count("cache_creation", "ephemeral_1h_input_tokens")
    if write.count is None and write_5m.count is not None and write_1h.count is not None:
        write = TokenQuantity(write_5m.count + write_1h.count, "derived")
    unused_write = reader.subset_remainder(write, "anthropic_cache_write_durations", write_5m, write_1h)
    if unused_write.count:
        reader.inconsistencies.add("conflict:anthropic_cache_write_durations")
    if write.count != 0 and unused_write.count != 0:
        reader.limitations.add("anthropic_cache_duration_unallocated")
    if read.count is None or write.count is None:
        reader.limitations.add("cache_allocation_missing")

    inclusive = reader.count(reported_inclusive, "input_tokens_total", "derived")
    if inclusive.count is None and native.count is not None and read.count is not None and write.count is not None:
        inclusive = TokenQuantity(native.count + read.count + write.count, "derived")
    reader.check_inclusive(inclusive, native, read, write)
    return InputAccounting(
        native=native, inclusive=inclusive, standard=native, cached_read=read, cache_creation=write,
        cache_write_5m=write_5m, cache_write_1h=write_1h,
    )


def account_input(provider: str, native_model: str, usage: TokenUsage | None) -> InputEvidence:
    """Return conservative input quantities without modifying the T024 object."""
    reader = _UsageReader(usage)
    result = _classify_input(provider, native_model, reader)
    if result.native.count is None:
        reader.limitations.add("input_missing")
    return InputEvidence(provider, native_model, result, tuple(sorted(reader.inconsistencies)), tuple(sorted(reader.limitations)))


def _classify_output(provider: str, reader: _UsageReader) -> OutputAccounting:
    field = _NATIVE_OUTPUT.get(provider)
    if field is None:
        return OutputAccounting(native=reader.count(getattr(reader.usage, "output_tokens", None), "output_tokens"))

    native = reader.native("output_tokens", field)
    if provider == "ollama":
        return OutputAccounting(native=native)
    if provider == "gemini":
        thoughts = reader.raw_count("thoughts_token_count")
        standard = UNKNOWN
        partial = UNKNOWN
        if thoughts.count is None:
            reader.limitations.add("gemini_thought_count_missing")
            partial = native
        elif native.count is not None:
            standard = TokenQuantity(native.count + thoughts.count, "derived")
        else:
            partial = thoughts
        if reader.has_nontext_modality("candidates_tokens_details"):
            reader.limitations.add("nontext_output_usage")
            standard = partial = UNKNOWN
        return OutputAccounting(native, standard, reasoning=thoughts, partial_standard=partial)

    if provider == "anthropic":
        thinking = reader.raw_count("output_tokens_details", "thinking_tokens")
        reader.subset_remainder(native, "anthropic_thinking_subset", thinking)
        return OutputAccounting(native, native, reasoning=thinking)

    detail = "completion_tokens_details"
    reasoning = reader.raw_count(detail, "reasoning_tokens")
    accepted = reader.raw_count(detail, "accepted_prediction_tokens")
    rejected = reader.raw_count(detail, "rejected_prediction_tokens")
    audio = reader.raw_count(detail, "audio_tokens")
    for name, quantity in (
        ("reasoning", reasoning), ("accepted_prediction", accepted), ("rejected_prediction", rejected), ("audio", audio),
    ):
        # A detail is a subset. The details need not be disjoint from each other.
        reader.subset_remainder(native, f"openai_{name}_subset", quantity)
    if audio.count:
        reader.limitations.add("nontext_output_usage")
    return OutputAccounting(native, UNKNOWN if audio.count else native, reasoning, accepted, rejected)


def _check_reported_total(
    provider: str, reader: _UsageReader, input_usage: InputAccounting, output: OutputAccounting,
) -> int | None:
    raw_name = {"openai": "total_tokens", "gemini": "total_token_count"}.get(provider)
    total = reader.count(getattr(reader.usage, "total_tokens", None), "total_tokens")
    if raw_name:
        raw_total = reader.raw_count(raw_name)
        if total.count is not None and raw_total.count is not None and total.count != raw_total.count:
            reader.inconsistencies.add("conflict:total_tokens")

    if provider == "anthropic":
        inputs = (input_usage.native, input_usage.cached_read, input_usage.cache_creation)
    elif provider == "gemini":
        inputs = (input_usage.native, input_usage.tool_prompt, output.reasoning)
    else:
        inputs = (input_usage.native,)
    if provider in _NATIVE_INPUT and total.count is not None:
        parts = (*inputs, output.native)
        known = sum(part.count for part in parts if part.count is not None)
        if known > total.count or (all(part.count is not None for part in parts) and known != total.count):
            reader.inconsistencies.add("conflict:total_tokens")
    return total.count


def account_tokens(provider: str, native_model: str, usage: TokenUsage | None) -> BillableUsage:
    """Classify normalized quantities independently of response outcome and price."""
    reader = _UsageReader(usage)
    inputs = _classify_input(provider, native_model, reader)
    cache_complete = (
        provider in {"openai", "anthropic", "gemini"}
        and inputs.cached_read.count is not None
        and not {"cache_allocation_missing", "anthropic_cache_duration_unallocated", "nontext_input_usage"} & reader.limitations
        and not reader.inconsistencies
    )
    output = _classify_output(provider, reader)
    for name, quantity in (("input", inputs.native), ("output", output.native)):
        if quantity.count is None:
            reader.limitations.add(f"{name}_missing")
    total = _check_reported_total(provider, reader, inputs, output)
    total_source = reader.usage.total_source if reader.usage is not None else None
    if total_source not in (None, "reported", "derived", "unknown"):
        reader.inconsistencies.add("invalid:total_source")
        total_source = None
    elif (total is None and total_source in ("reported", "derived")) or (total is not None and total_source == "unknown"):
        reader.inconsistencies.add("conflict:total_source")
    web_search = web_fetch = None
    if provider == "anthropic":
        web_search = reader.raw_count("server_tool_use", "web_search_requests").count
        web_fetch = reader.raw_count("server_tool_use", "web_fetch_requests").count
        if web_search or web_fetch:
            reader.limitations.add("anthropic_server_tool_charges_separate")
    return BillableUsage(
        provider, native_model, inputs, output, total, total_source, web_search, web_fetch,
        cache_complete, provider == "gemini",
        tuple(sorted(reader.inconsistencies)), tuple(sorted(reader.limitations)),
    )


def _pricing_context_matches(provider: str, usage: TokenUsage | None, context: PricingContext) -> bool:
    # Resolve with trusted request facts and reject contradictory reported facts.
    # An absent response label never provides a pricing condition.
    if not isinstance(usage, TokenUsage) or not isinstance(usage.raw_usage, Mapping):
        return True
    raw = usage.raw_usage
    tier = raw.get("service_tier")
    if provider == "openai" and raw.get("openai_service_tier") is not None:
        reported = raw["openai_service_tier"]
        if reported in ("auto", "conflict", "unknown"):
            return False
        served_tier = "standard" if reported == "default" else reported
        if tier is not None and tier != served_tier:
            return False
        tier = served_tier
    if provider == "gemini" and tier is None:
        traffic = raw.get("traffic_type")
        if traffic not in (None, "TRAFFIC_TYPE_UNSPECIFIED"):
            tier = {
                "ON_DEMAND": "standard", "ON_DEMAND_PRIORITY": "priority", "ON_DEMAND_FLEX": "flex",
                "ON_DEMAND_OFFPEAK": "offpeak", "PROVISIONED_THROUGHPUT": "provisioned",
            }.get(traffic) if isinstance(traffic, str) else None
            if tier is None:
                return False
    return (
        (tier is None or tier == context.service_tier)
        and (raw.get("inference_geo") is None or raw.get("inference_geo") == context.region)
        and (raw.get("speed") is None or raw.get("speed") == context.speed)
    )


def prepare_accounting(
    provider: str,
    native_model: str,
    usage: TokenUsage | None,
    *,
    registry: PricingRegistry,
    at: datetime,
    context: PricingContext,
    revision: str | None = None,
) -> AccountingBasis:
    """Join one attempt's immutable quantity evidence and matching price version."""
    breakdown = account_tokens(provider, native_model, usage)
    inputs = breakdown.input
    effective_context = context
    if context.prompt_tokens is None and inputs.inclusive.count is not None:
        effective_context = context.model_copy(update={"prompt_tokens": inputs.inclusive.count})
    price = registry.resolve(provider, native_model, at=at, context=effective_context, revision=revision)
    if price.record is not None:
        incompatible_modality = {"nontext_input_usage", "nontext_output_usage"}.intersection(breakdown.limitations)
        incompatible_size = (
            context.prompt_tokens is not None and inputs.inclusive.count is not None
            and context.prompt_tokens != inputs.inclusive.count
        )
        conditions = price.record.conditions
        size_sensitive = conditions.min_prompt_tokens is not None or conditions.max_prompt_tokens_exclusive is not None
        unknown_gemini_size = size_sensitive and provider == "gemini" and inputs.tool_prompt.count != 0
        if incompatible_modality or incompatible_size or unknown_gemini_size or not _pricing_context_matches(
            provider, usage, context,
        ):
            price = PricingResolution("conditions_unresolved")
    # Anthropic creation is an aggregate of the duration buckets. Other
    # providers' unallocated creation evidence is not a priceable category.
    required = tuple(category for category, quantity in breakdown.disjoint_quantities if quantity.count)
    missing = tuple(
        category for category in required if getattr(price.record.rates, category) is None
    ) if price.record is not None else ()
    return AccountingBasis(breakdown, price, required, missing, effective_context)
