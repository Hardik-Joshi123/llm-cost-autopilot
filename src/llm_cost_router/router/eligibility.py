"""Static candidate compatibility for the validated gateway request."""

from collections.abc import Mapping, Set
from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.request_features import RequestFeatures
from llm_cost_router.models.capabilities import GATEWAY_CAPABILITIES, ProviderCapability as Cap, effective_capabilities
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.observability.telemetry import observed

EligibilityReason = Literal[
    "model_disabled", "different_requested_model", "provider_adapter_missing", "gateway_capability_unsupported",
    "adapter_capability_unsupported", "model_capability_unsupported", "model_capability_unknown",
    "output_limit_exceeded", "output_limit_unknown", "context_limit_unknown", "context_estimate_missing",
    "estimated_context_pressure", "conflicting_alias_configuration",
]
ReadinessReason = Literal["live_availability_unverified", "provider_configuration_missing", "local_model_unverified"]
EligibilityState = Literal["eligible", "ineligible", "uncertain", "excluded"]


class ModelIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: str
    native_model: str
    revision: str | None = None

    @classmethod
    def from_model(cls, model: ModelConfig) -> "ModelIdentity":
        return cls(provider=model.provider, native_model=model.provider_model_name.strip(), revision=model.model_revision)


class EligibilityIssue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    code: EligibilityReason
    capability: Cap | None = None


class ContextEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    state: Literal["limit_unknown", "estimate_missing", "estimated_within_limit", "estimated_pressure"]
    limit_tokens: int | None
    limit_scope: Literal["input", "input_and_output"] | None
    input_estimate: int | None
    output_allowance: int | None
    compared_tokens: int | None
    input_method: Literal["utf8_bytes_v1"] = "utf8_bytes_v1"


class Eligibility(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal["candidate-eligibility-v1"] = "candidate-eligibility-v1"
    identity: ModelIdentity
    alias: str
    aliases: tuple[str, ...]
    state: EligibilityState
    explicit_capabilities: tuple[Cap, ...]
    default_capabilities: tuple[Cap, ...]
    effective_capabilities: tuple[Cap, ...]
    hard_reasons: tuple[EligibilityIssue, ...]
    uncertainty: tuple[EligibilityIssue, ...]
    readiness: Literal["unknown", "configuration_missing", "adapter_missing"]
    readiness_reasons: tuple[ReadinessReason, ...]
    max_output_tokens: int | None
    requested_max_tokens: int | None
    context: ContextEvidence


class CandidateSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    selection: Literal["unrestricted", "matched", "model_not_configured"]
    candidates: tuple[Eligibility, ...]


def _ordered(values: Set[Cap]) -> tuple[Cap, ...]:
    return tuple(sorted(values, key=lambda cap: cap.value))


def _context(model: ModelConfig, estimated: int | None, output: int | None) -> ContextEvidence:
    limit, scope = model.context_window_tokens, model.context_window_scope
    amount = estimated
    if scope == "input_and_output":
        amount = estimated + output if estimated is not None and output is not None else None
    state: Literal["limit_unknown", "estimate_missing", "estimated_within_limit", "estimated_pressure"]
    if limit is None:
        state = "limit_unknown"
    elif amount is None:
        state = "estimate_missing"
    elif amount > limit:
        state = "estimated_pressure"
    else:
        state = "estimated_within_limit"
    return ContextEvidence(state=state, limit_tokens=limit, limit_scope=scope, input_estimate=estimated,
                           output_allowance=output, compared_tokens=amount if limit is not None else None)


def _candidate(
    request: CompletionRequest, features: RequestFeatures, entries: list[tuple[str, ModelConfig]],
    adapter: frozenset[Cap] | None, credentials: bool | None, requested_alias: str | None,
) -> Eligibility:
    # Prefer an explicitly requested registration, then its declared canonical ID.
    alias, model = min(entries, key=lambda item: (item[0] != requested_alias, item[0] != item[1].id, item[0]))
    aliases = tuple(sorted(key for key, _ in entries))
    explicit = frozenset(features.required_capabilities)
    defaults = frozenset({Cap.MAX_TOKENS}) if request.max_tokens is None and model.max_output_tokens is not None else frozenset()
    effective = effective_capabilities(model.capabilities, set(adapter or ()))
    hard: list[EligibilityIssue] = []
    uncertain: list[EligibilityIssue] = []
    excluded = False
    if not model.enabled:
        excluded = True
        hard.append(EligibilityIssue(code="model_disabled"))
    if requested_alias is not None and requested_alias not in aliases:
        excluded = True
        hard.append(EligibilityIssue(code="different_requested_model"))
    if any(
        (other.capabilities, other.context_window_tokens, other.context_window_scope, other.max_output_tokens, other.enabled)
        != (model.capabilities, model.context_window_tokens, model.context_window_scope, model.max_output_tokens, model.enabled)
        for _, other in entries
    ):
        uncertain.append(EligibilityIssue(code="conflicting_alias_configuration"))
    if adapter is None:
        hard.append(EligibilityIssue(code="provider_adapter_missing"))
    for required in _ordered((explicit | defaults) - effective):
        state = model.capabilities.state(required)
        if required not in GATEWAY_CAPABILITIES:
            hard.append(EligibilityIssue(code="gateway_capability_unsupported", capability=required))
        elif state == "unsupported":
            hard.append(EligibilityIssue(code="model_capability_unsupported", capability=required))
        elif adapter is not None and required not in adapter:
            hard.append(EligibilityIssue(code="adapter_capability_unsupported", capability=required))
        elif state == "unknown":
            uncertain.append(EligibilityIssue(code="model_capability_unknown", capability=required))
    if request.max_tokens is not None:
        if model.max_output_tokens is None:
            uncertain.append(EligibilityIssue(code="output_limit_unknown"))
        elif request.max_tokens > model.max_output_tokens:
            hard.append(EligibilityIssue(code="output_limit_exceeded"))
    context = _context(model, features.estimated_input_tokens, request.max_tokens or model.max_output_tokens)
    if context.state == "limit_unknown":
        uncertain.append(EligibilityIssue(code="context_limit_unknown"))
    elif context.state == "estimate_missing":
        uncertain.append(EligibilityIssue(code="context_estimate_missing"))
    elif context.state == "estimated_pressure":
        uncertain.append(EligibilityIssue(code="estimated_context_pressure"))

    readiness: Literal["unknown", "configuration_missing", "adapter_missing"] = "unknown"
    readiness_reasons: list[ReadinessReason] = ["live_availability_unverified"]
    if model.provider == "ollama":
        readiness_reasons.append("local_model_unverified")
    elif credentials is False:
        readiness_reasons.append("provider_configuration_missing")
        readiness = "configuration_missing"
    if adapter is None:
        readiness = "adapter_missing"

    status: EligibilityState = "excluded" if excluded else "ineligible" if hard else "uncertain" if uncertain else "eligible"
    return Eligibility(identity=ModelIdentity.from_model(model), alias=alias, aliases=aliases, state=status,
                       explicit_capabilities=_ordered(explicit), default_capabilities=_ordered(defaults),
                       effective_capabilities=_ordered(effective), hard_reasons=tuple(hard), uncertainty=tuple(uncertain),
                       readiness=readiness, readiness_reasons=tuple(readiness_reasons), max_output_tokens=model.max_output_tokens,
                       requested_max_tokens=request.max_tokens, context=context)


@observed("routing.eligibility")
def evaluate_candidates(
    request: CompletionRequest, features: RequestFeatures, registry: Mapping[str, ModelConfig],
    adapters: Mapping[str, frozenset[Cap]], credentials: Mapping[str, bool] | None = None,
    *, requested_alias: str | None = None,
) -> CandidateSet:
    """Take registry and adapter declarations from the operator, never a completion body."""
    if requested_alias is not None and requested_alias not in registry:
        return CandidateSet(selection="model_not_configured", candidates=())
    grouped: dict[ModelIdentity, list[tuple[str, ModelConfig]]] = {}
    for alias, model in sorted(registry.items()):
        grouped.setdefault(ModelIdentity.from_model(model), []).append((alias, model))
    candidates = (
        _candidate(request, features, models, adapters.get(identity.provider),
                   (credentials or {}).get(identity.provider), requested_alias)
        for identity, models in grouped.items()
    )
    return CandidateSet(selection="matched" if requested_alias is not None else "unrestricted",
                        candidates=tuple(sorted(candidates, key=lambda item: item.alias)))
