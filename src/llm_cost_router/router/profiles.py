"""Request-local candidate profiles. This service does not choose a model."""

from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from time import perf_counter_ns
from typing import Literal

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.request_features import RequestFeatures
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.models.capabilities import ProviderCapability as Cap
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.providers.interface import BaseProvider, ProviderRequest
from llm_cost_router.router.cost_prediction import CostPrediction, predict_cost
from llm_cost_router.router.eligibility import Eligibility, evaluate_candidates
from llm_cost_router.router.latency_prediction import LatencyPrediction, predict_latency
from llm_cost_router.router.prediction_evidence import Cohort, EvidenceBook, Frozen, LatencyTarget, Mode, QualityMethod
from llm_cost_router.router.quality_prediction import QualityPrediction, predict_quality
from llm_cost_router.observability.telemetry import measure, observed, record

_BASE_TARGETS: tuple[LatencyTarget, ...] = ("adapter_completion", "gateway_foreground", "verification")
_STREAM_TARGETS: tuple[LatencyTarget, ...] = (*_BASE_TARGETS, "first_delta", "stream_completion")
Limited = Literal["history", "cost", "latency", "quality"]


class CandidateProfile(Frozen):
    eligibility: Eligibility
    cost: CostPrediction | None = None
    latency: tuple[LatencyPrediction, ...] = ()
    quality: QualityPrediction | None = None
    unavailable: tuple[Limited, ...] = ()


class ProfileTimings(Frozen):
    eligibility_ms: float
    cost_ms: float
    latency_ms: float
    quality_ms: float
    elapsed_ms: float
    history_lookups: int
    database_queries: Literal[0] = 0


class CandidateProfiles(Frozen):
    version: Literal["candidate-profiles-v1"] = "candidate-profiles-v1"
    feature_schema: Literal["request-features-v1"] = "request-features-v1"
    status: Literal["disabled", "available", "unavailable"] = "disabled"
    selection: Literal["unrestricted", "matched", "model_not_configured"] = "unrestricted"
    candidates: tuple[CandidateProfile, ...] = ()
    timing: ProfileTimings | None = None

    def diagnostics(self) -> dict:
        reasons = Counter(issue.code for row in self.candidates for issue in (
            *row.eligibility.hard_reasons, *row.eligibility.uncertainty,
        ))
        methods = {
            method for row in self.candidates for method in (
                row.cost.output_method if row.cost else None,
                row.quality.method if row.quality else None,
                *(estimate.method for estimate in row.latency),
            ) if method is not None
        }
        return {
            "status": self.status, "profile_version": self.version, "feature_schema": self.feature_schema,
            "candidate_count": len(self.candidates), "eligibility": dict(Counter(row.eligibility.state for row in self.candidates)),
            "reasons": dict(sorted(reasons.items())), "methods": sorted(methods),
            "known_foreground_cost": sum(row.cost is not None and row.cost.foreground_estimate is not None for row in self.candidates),
            "known_latency": sum(any(value.median_ms is not None for value in row.latency) for row in self.candidates),
            "known_quality": sum(row.quality is not None and row.quality.score is not None for row in self.candidates),
            "predictor_failures": dict(Counter(reason for row in self.candidates for reason in row.unavailable)),
            "versioned_candidates": sum(row.eligibility.identity.revision is not None for row in self.candidates),
            "elapsed_ms": self.timing.elapsed_ms if self.timing else None,
        }


def adapter_declarations(providers: Mapping[str, BaseProvider]) -> dict[str, frozenset[Cap]]:
    return {name: frozenset(adapter.get_capabilities()) for name, adapter in providers.items() if adapter.provider_name == name}


@observed("routing.profiles")
def profile_candidates(
    request: CompletionRequest, features: RequestFeatures, model_registry: Mapping[str, ModelConfig],
    adapters: Mapping[str, frozenset[Cap]], *, pricing: PricingConfiguration, prices: PricingRegistry,
    history: EvidenceBook, at: datetime, task: Category | None = None,
    credentials: Mapping[str, bool] | None = None, requested_alias: str | None = None,
    quality_method: QualityMethod | None = None,
) -> CandidateProfiles:
    started = perf_counter_ns()
    evaluated = evaluate_candidates(request, features, model_registry, adapters, credentials, requested_alias=requested_alias)
    eligibility_elapsed = perf_counter_ns() - started
    cost_elapsed = latency_elapsed = quality_elapsed = lookups = 0
    mode: Mode = "stream" if request.stream else "unary"
    profiles = []
    template: ProviderRequest | None = None
    for eligible in evaluated.candidates:
        if eligible.state in ("excluded", "ineligible"):
            profiles.append(CandidateProfile(eligibility=eligible))
            continue
        model, identity = model_registry[eligible.alias], eligible.identity
        if template is None:
            template = ProviderRequest(
                model=identity.native_model, prompt=request.prompt, messages=request.messages,
                system_instruction=request.system_instruction, temperature=request.temperature,
                max_tokens=request.max_tokens, stop_sequences=request.stop_sequences,
            )
        target = template.model_copy(update={"model": identity.native_model})
        context = pricing.context_for(identity.provider, identity.native_model)
        unavailable: list[Limited] = []
        lookups += 1
        try:
            cohort = history.for_model(identity, mode, context)
        except (OSError, RuntimeError, ValueError):
            cohort = Cohort("source_unavailable")
        if cohort.state == "source_unavailable":
            unavailable.append("history")

        cost = quality = None
        latencies = []
        mark = perf_counter_ns()
        try:
            cost = predict_cost(model, target, features.estimated_input_tokens, cohort,
                                registry=prices, context=context, at=at, task=task, mode=mode)
        except (ArithmeticError, ValueError):
            unavailable.append("cost")
        cost_elapsed += perf_counter_ns() - mark
        mark = perf_counter_ns()
        for measurement in _STREAM_TARGETS if request.stream else _BASE_TARGETS:
            try:
                latencies.append(predict_latency(identity, mode, measurement, cohort, at=at,
                                                 input_estimate=features.estimated_input_tokens, task=task))
            except (ArithmeticError, ValueError):
                if "latency" not in unavailable:
                    unavailable.append("latency")
        latency_elapsed += perf_counter_ns() - mark
        mark = perf_counter_ns()
        try:
            quality = predict_quality(identity, mode, cohort, at=at, task=task,
                                      input_estimate=features.estimated_input_tokens, expected_method=quality_method)
        except (ArithmeticError, ValueError):
            unavailable.append("quality")
        quality_elapsed += perf_counter_ns() - mark
        profiles.append(CandidateProfile(eligibility=eligible, cost=cost, latency=tuple(latencies), quality=quality,
                                         unavailable=tuple(unavailable)))
    timing = ProfileTimings(
        eligibility_ms=eligibility_elapsed / 1e6, cost_ms=cost_elapsed / 1e6, latency_ms=latency_elapsed / 1e6,
        quality_ms=quality_elapsed / 1e6, elapsed_ms=(perf_counter_ns() - started) / 1e6, history_lookups=lookups,
    )
    measure("routing.profiles", "candidates", len(profiles))
    measure("routing.profiles", "eligible", lookups)
    record("routing.predict_cost", "ok", cost_elapsed / 1e9)
    record("routing.predict_latency", "ok", latency_elapsed / 1e9)
    record("routing.predict_quality", "ok", quality_elapsed / 1e9)
    return CandidateProfiles(status="available", selection=evaluated.selection, candidates=tuple(profiles), timing=timing)
