import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
import time
from typing import TypeVar, get_args
from uuid import UUID, uuid4

from anyio import CancelScope
from fastapi import APIRouter, BackgroundTasks, Request
from starlette.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.api.schemas import (
    CompletionRequest,
    CompletionResponse,
    CompletionFinancials,
    ModelInfo,
    ModelsResponse,
)
from llm_cost_router.api.streaming import CompletionStreamResponse, completion_events, public_usage
from llm_cost_router.api.idempotency import IdempotencyBadRequest, RequestIdempotency
from llm_cost_router.auth.permissions import AccessDenied, AuthenticationRequired, IdentityUnavailable, Permission
from llm_cost_router.auth.runtime import ProjectServices, TenantRuntime
from llm_cost_router.classifier.analysis import RequestAnalysis, analyze_request
from functools import partial

from llm_cost_router.observability.telemetry import correlate, invocation, observed as observed_boundary, outcome as observed_outcome
from llm_cost_router.classifier.heuristic import HeuristicClassifier
from llm_cost_router.classifier.supervised import Prediction, SupervisedClassifier
from llm_cost_router.core.exceptions import (
    CircuitOpenError,
    ApplicationError, LedgerUnavailableError,
    QualityAuditUnavailable, QualityRequirementsUnsatisfied, QualityStreamingUnsupported,
    ModelUnavailableError, NoViableRouteError,
    ProviderError, ProviderExecutionError, ProviderInvalidRequestError, UnsupportedProviderError,
    UnsupportedCapabilityError,
)
from llm_cost_router.cost.aggregation import RequestCostSummary, aggregate_request
from llm_cost_router.cost.calculation import calculate_actual_cost
from llm_cost_router.cost.estimation import estimate_cost
from llm_cost_router.cost.execution import AccountedAttempt, SettledAttempt, generate_foreground, prepare_accounted_attempt
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.quality_audit import DeliveryReceipt, append_quality
from llm_cost_router.evaluation.judge import Candidate, JudgeEnvironment, deployment, observed
from llm_cost_router.models.capabilities import ProviderCapability as Cap, effective_capabilities
from llm_cost_router.learning.adaptation import Context as AdaptiveContext
from llm_cost_router.learning.runtime import AdaptiveRuntime, RequestSnapshot
from llm_cost_router.models.registry import MODEL_REGISTRY, list_models
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.observability import get_logger
from llm_cost_router.providers.interface import (
    BaseProvider, MessageRole, ProviderRequest, ProviderResponse, ProviderResponseChunk, TokenUsage,
)
from llm_cost_router.providers.normalization import Outcome
from llm_cost_router.reliability.retry import RetryStep
from llm_cost_router.reliability.fallback import FallbackPolicy, fallback
from llm_cost_router.reliability.degradation import DegradationPolicy
from llm_cost_router.reliability.runtime import Execution, Reliability
from llm_cost_router.router.config import RoutingConfig, validate_routing_config
from llm_cost_router.router.decision import DecisionMode, RoutingDecision, make_decision
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import QualityMethod
from llm_cost_router.router.profiles import CandidateProfiles, adapter_declarations, profile_candidates
from llm_cost_router.router.ranking import Ranking, Selection, rank_candidates
from llm_cost_router.router.router import Router
from llm_cost_router.storage.request_log import log_request
from llm_cost_router.storage.stats import Stats, compute_stats
from llm_cost_router.verification.escalation import DeliveryState
from llm_cost_router.verification.recovery import QualityRecovery
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.workers.scheduling import Scheduling
from llm_cost_router.verification.selective import SelectiveVerification, VerificationDecision, Work
from llm_cost_router.verification.verifier import (
    JUDGE_MODEL_ID, VerificationAccounting, verify_accounted_response, verify_response,
)

logger = get_logger("api.routes")
router = APIRouter()
_OUTCOMES = frozenset(get_args(Outcome))


def _bound_ledger(request: Request) -> ProviderCallLedger | None:
    services: ProjectServices | None = getattr(request.state, "tenant_services", None)
    return services.ledger if services is not None else request.app.state.provider_ledger


def _bound_learning(request: Request):
    services: ProjectServices | None = getattr(request.state, "tenant_services", None)
    return services.learning if services is not None else getattr(request.app.state, "learning", None)


def _shadow_candidates(
    body: CompletionRequest, analysis: RequestAnalysis, request: Request, quality_method: QualityMethod | None,
) -> CandidateProfiles:
    state = request.app.state
    task = analysis.task.primary if not analysis.task.ambiguous else None
    return profile_candidates(
        body, analysis.features, MODEL_REGISTRY, adapter_declarations(state.providers),
        pricing=state.pricing_config, prices=state.pricing_registry, history=state.candidate_history,
        credentials=state.candidate_credentials, at=datetime.now(UTC), task=task, quality_method=quality_method,
    )


@observed_boundary("routing.decision")
async def _routing_decision(
    request: Request, mode: DecisionMode, legacy: ModelConfig, profiles: CandidateProfiles,
    body: CompletionRequest, analysis: RequestAnalysis | None, policy: RoutingPolicy | None, timings: dict[str, float],
    adaptive: AdaptiveRuntime | None = None, snapshot: RequestSnapshot | None = None, accounting_id: UUID | None = None,
) -> RoutingDecision:
    legacy_selection = Selection(alias=legacy.id, identity=ModelIdentity.from_model(legacy))
    ranking: Ranking | None = None
    finance = None
    start = time.perf_counter()
    if policy is not None:
        try:
            ranking = await run_in_threadpool(
                rank_candidates, profiles, policy, mode="stream" if body.stream else "unary", legacy=legacy_selection,
                experimental_synthetic=getattr(request.app.state, "experimental_routing_evidence", False),
            )
        except Exception:
            logger.warning("Routing ranking unavailable")
    if mode == "intelligent" and ranking is not None and ranking.selected is not None:
        state = request.app.state
        ledger = _bound_ledger(request)
        budgets = ledger.budgets if ledger is not None else None
        if budgets is not None and budgets.policy is not None and budgets.policy.financial_routing:
            from llm_cost_router.budget.routing import rank_financially

            runtime = getattr(state, "reliability", None)
            try:
                ranking, finance = await run_in_threadpool(
                    rank_financially, ranking, profiles, budgets, body, legacy_selection, state.pricing_config,
                    state.pricing_registry, experimental_synthetic=getattr(state, "experimental_routing_evidence", False),
                    circuit=runtime.circuit.state if runtime is not None else None,
                )
            except SQLAlchemyError:
                raise LedgerUnavailableError("Financial routing storage is unavailable.") from None
    timings["ranking_ms"] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    feature_schema = analysis.features.schema_version if analysis else None
    profile_version = profiles.version if profiles.status != "disabled" else None
    decision_id = None
    if adaptive is not None and snapshot is not None:
        if accounting_id is None or ranking is None:
            raise ModelUnavailableError("The versioned routing decision is unavailable.")
        decision_id = uuid4()
        contextual = AdaptiveContext(
            cutoff=snapshot.at, request=accounting_id, mode="stream" if body.stream else "unary",
            task=analysis.task.primary if analysis is not None and not analysis.task.ambiguous else "unknown",
            complexity=analysis.complexity.level if analysis is not None else "unknown",
        )
        try:
            selected_ranking: Ranking = await run_in_threadpool(adaptive.select, decision_id, accounting_id, snapshot, contextual,
                                                               ranking, profiles, legacy_selection, finance)
        except (SQLAlchemyError, ValueError):
            raise LedgerUnavailableError("Versioned routing evidence is unavailable.") from None
        if finance is not None:
            finance = (finance.model_copy(update={"selected": selected_ranking.selected})
                       if selected_ranking.status != "unavailable" else None)
        ranking = selected_ranking
        logger.info("Versioned routing decision recorded", extra={"policy_version": str(snapshot.policy.id),
                                                                 "adaptive_decision_id": str(decision_id)})
    try:
        decision = make_decision(
            mode, request.state.request_context, legacy_selection, ranking,
            feature_schema=feature_schema, profile_version=profile_version,
            unavailable="policy_unavailable" if policy is None else "ranking_unavailable" if ranking is None else None,
            identity=decision_id,
        )
    except ValueError:
        logger.warning("Routing explanation unavailable")
        decision = make_decision(
            mode, request.state.request_context, legacy_selection, None, feature_schema=feature_schema,
            profile_version=profile_version, unavailable="explanation_unavailable",
        )
    timings["explanation_ms"] = (time.perf_counter() - start) * 1000
    request.state.routing_decision = decision
    if finance is not None and budgets is not None:
        from llm_cost_router.budget.routing import persist_plan

        if decision.execution_target != finance.selected:
            raise ModelUnavailableError("The financial routing explanation is unavailable.")
        try:
            await run_in_threadpool(persist_plan, budgets, decision, finance)
        except (SQLAlchemyError, ValueError):
            raise LedgerUnavailableError("Financial routing evidence is unavailable.") from None
        request.state.financial_routing = finance
        if finance.selected is None and (rejection := finance.rejection()) is not None:
            raise rejection
    return decision


def _get_provider(providers: Mapping[str, BaseProvider], model: ModelConfig) -> BaseProvider:
    provider = providers.get(model.provider)
    if provider is None or provider.provider_name != model.provider:
        raise UnsupportedProviderError("No completion adapter configured for the selected provider.")
    return provider


def _validate_capabilities(
    model: ModelConfig, provider: BaseProvider, request: ProviderRequest, *, stream: bool = False,
) -> None:
    effective = effective_capabilities(model.capabilities, provider.get_capabilities())
    required = {Cap.CHAT if request.messages else Cap.COMPLETION}
    if stream:
        required.add(Cap.STREAMING)
    if request.system_instruction is not None or any(m.role == MessageRole.SYSTEM for m in request.messages or []):
        required.add(Cap.SYSTEM_INSTRUCTION)
    if request.temperature is not None:
        required.add(Cap.TEMPERATURE)
    if request.max_tokens is not None:
        required.add(Cap.MAX_TOKENS)
    if request.stop_sequences is not None:
        required.add(Cap.STOP_SEQUENCES)
    if missing := required - effective:
        feature = min(missing, key=lambda cap: cap.value)
        raise UnsupportedCapabilityError(
            "Selected model cannot serve the requested capability.",
            context={"provider": model.provider, "model_id": model.id, "capability": feature.value},
        )


async def dispatch_completion(
    providers: Mapping[str, BaseProvider], model: ModelConfig, request: ProviderRequest,
) -> ProviderResponse:
    provider = _get_provider(providers, model)
    call = invocation(model.provider, "original", "unary")
    try:
        response = await provider.complete(request)
    except BaseException as exc:
        if call is not None:
            result = "not_dispatched" if isinstance(exc, (ProviderInvalidRequestError, UnsupportedCapabilityError)) else observed_outcome(exc)
            call.finish(result)
        raise
    if call is not None:
        call.finish("completed", usage=response.usage is not None)
    return response


def _legacy_cost(model: ModelConfig, usage: TokenUsage | None) -> float | None:
    """Use the established flat-rate estimate only for counts it can represent."""
    if usage is None or usage.input_tokens is None or usage.output_tokens is None:
        return None
    raw = usage.raw_usage
    if model.provider == "anthropic" and usage.input_tokens_total != usage.input_tokens:
        return None
    for name in ("cache_creation_input_tokens", "cache_read_input_tokens", "cached_content_token_count",
                 "thoughts_token_count", "tool_use_prompt_token_count"):
        if raw.get(name):
            return None
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    if any(prompt_details.get(name) for name in ("cached_tokens", "cache_write_tokens", "audio_tokens", "image_tokens")):
        return None
    if completion_details.get("audio_tokens") or any((raw.get("server_tool_use") or {}).values()):
        return None
    if (raw.get("service_tier") not in (None, "standard") or raw.get("speed") not in (None, "standard")
            or raw.get("traffic_type") not in (None, "TRAFFIC_TYPE_UNSPECIFIED", "ON_DEMAND")):
        return None
    if usage.total_tokens is not None and usage.total_tokens != usage.input_tokens + usage.output_tokens:
        return None
    # Gemini may report billable thought or tool-prompt tokens separately.
    if model.provider == "gemini" and usage.total_tokens is None:
        return None
    return usage.input_tokens * model.cost_per_input_token + usage.output_tokens * model.cost_per_output_token


@router.post("/v1/completions", response_model=CompletionResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
async def create_completion(
    body: CompletionRequest, request: Request, background_tasks: BackgroundTasks
) -> CompletionResponse | CompletionStreamResponse | JSONResponse:
    tenancy: TenantRuntime | None = getattr(request.app.state, "tenant_runtime", None)
    if tenancy is not None:
        actor = getattr(request.state, "principal", None)
        if actor is None:
            raise AuthenticationRequired()
        actor.require(Permission.INFERENCE, project=True)
        try:
            scoped = tenancy.services(actor)
        except (SQLAlchemyError, ValueError):
            raise IdentityUnavailable() from None
        request.state.tenant_services = scoped
    runtime: Reliability | None = getattr(request.app.state, "reliability", None)
    if runtime is not None and _bound_ledger(request) is None:
        raise LedgerUnavailableError("Provider reliability requires strict accounting.")
    execution = runtime.foreground() if runtime is not None else None
    keys = request.headers.getlist("idempotency-key")
    with execution.bind() if execution is not None else nullcontext():
        if keys:
            authority: RequestIdempotency | None = getattr(request.app.state, "request_idempotency", None)
            if tenancy is not None:
                cfg = tenancy.cfg
                authority = RequestIdempotency(scoped.ledger, cfg.request_idempotency_key, "trusted_scope", None,
                                               cfg.request_replay_seconds, encryption=tenancy.encryption.replay
                                               ) if cfg.request_idempotency_mode != "off" else None
            if authority is None:
                raise IdempotencyBadRequest("Idempotency is disabled.", error_code="IDEMPOTENCY_UNSUPPORTED")

            async def run_keyed() -> CompletionResponse:
                result = await _create_completion(body, request, background_tasks, execution)
                assert isinstance(result, CompletionResponse)
                return result

            response = await authority.execute(request, body, keys, run_keyed)
            replay_id = getattr(request.state, "replayed_accounting_id", None)
            learning = _bound_learning(request)
            if replay_id is not None and learning is not None:
                async def observe_replay(state: str, _partial: bool) -> None:
                    try:
                        await run_in_threadpool(learning.replay, replay_id, state)
                    except (SQLAlchemyError, ValueError):
                        logger.warning("Learning replay evidence unavailable")

                request.state.learning_delivery = observe_replay
            return response
        return await _create_completion(body, request, background_tasks, execution)


T = TypeVar("T")


async def _create_completion(
    body: CompletionRequest, request: Request, background_tasks: BackgroundTasks, execution: Execution | None,
) -> CompletionResponse | CompletionStreamResponse:
    scoped: ProjectServices | None = getattr(request.state, "tenant_services", None)

    async def record_legacy(**fields):
        if scoped is None:
            return await run_in_threadpool(log_request, **fields)
        return None

    async def within_foreground(work: Callable[[], Awaitable[T]]) -> T:
        return await execution.deadline.run(work) if execution is not None else await work()

    def schedule(work: Callable[..., Awaitable[None]], *args) -> None:
        if execution is None:
            background_tasks.add_task(work, *args)
        else:
            background_tasks.add_task(execution.runtime.background, work, *args)

    recovery_policy: RecoveryPolicy | None = getattr(request.app.state, "recovery_policy", None)
    if body.stream and recovery_policy is not None and recovery_policy.stream == "reject":
        raise QualityStreamingUnsupported("Pre-delivery quality requires a unary completion.")
    classifier = request.app.state.classifier
    degradation: DegradationPolicy | None = getattr(request.app.state, "degradation_policy", None)
    app_router = request.app.state.router
    context = request.state.request_context
    started_analysis = time.perf_counter()
    try:
        analysis = await within_foreground(lambda: run_in_threadpool(analyze_request, body))
    except ProviderError:
        raise
    except Exception:
        # Supplementary analysis must not select a different routing policy.
        # Avoid logging exception text or locals from request analysis.
        logger.warning("Request analysis unavailable", extra={"request_id": context.request_id, "trace_id": context.trace_id})
        analysis = None
    elapsed_analysis = (time.perf_counter() - started_analysis) * 1000
    shadow_enabled = getattr(request.app.state, "shadow_enabled", False)
    prediction = Prediction()
    if shadow_enabled:
        shadow: SupervisedClassifier | None = request.app.state.shadow_classifier
        if shadow is None:
            prediction = Prediction(status="artifact_unavailable", uncertainty=True, heuristic_fallback=True)
        elif analysis is None:
            prediction = Prediction(status="inference_unavailable", model_version=shadow.manifest.model_version, uncertainty=True)
        else:
            try:
                predictor, features, task, complexity = shadow.predict, analysis.features, analysis.task.primary, analysis.complexity.level
                prediction = await within_foreground(lambda: run_in_threadpool(predictor, body, features, task, complexity))
            except ProviderError:
                raise
            except Exception:
                logger.warning("Supplementary classifier inference unavailable")
                prediction = Prediction(status="inference_unavailable", model_version=shadow.manifest.model_version,
                                        uncertainty=True, heuristic_fallback=True)
        if analysis is not None:
            analysis = analysis.model_copy(update={"supervised": prediction})
        if degradation is not None and prediction.status in ("artifact_unavailable", "inference_unavailable"):
            degraded = degradation.resolve("classifier")
            request.state.degradation = degraded
            if degraded.action == "reject":
                raise ModelUnavailableError("The configured classifier evidence is unavailable.")
    request.state.request_analysis = analysis
    category = analysis.task.primary if analysis is not None and not analysis.task.ambiguous else "unknown"
    recovery_applies = recovery_policy is not None and (not recovery_policy.scopes or category in recovery_policy.scopes)
    fallback_policy: FallbackPolicy | None = getattr(request.app.state, "fallback_policy", None)
    if body.stream or recovery_applies:
        fallback_policy = None

    prompt = body.prompt
    if prompt is None:
        prompt = "\n".join(f"{message.role.value}: {message.content}" for message in (body.messages or []))
    try:
        classification = await within_foreground(lambda: run_in_threadpool(classifier.classify, prompt))
    except (ValueError, OSError, RuntimeError):
        if degradation is None or degradation.resolve("classifier").action != "heuristic":
            raise
        request.state.degradation = degradation.resolve("classifier")
        classification = await within_foreground(lambda: run_in_threadpool(HeuristicClassifier().classify, prompt))
        logger.warning("Classification uses the authorized heuristic", extra={"dependency": "classifier"})
    model_config, reason = app_router.route(classification)
    mode = getattr(request.app.state, "routing_mode", "legacy")
    timings = {"feature_extraction_ms": elapsed_analysis}
    started_lookup = time.perf_counter()
    policy: RoutingPolicy | None = getattr(request.app.state, "routing_policy", None) if mode != "legacy" else None
    adaptive: AdaptiveRuntime | None = getattr(request.app.state, "adaptive_runtime", None)
    if scoped is not None:
        tenancy: TenantRuntime = request.app.state.tenant_runtime
        try:
            adaptive = await within_foreground(lambda: run_in_threadpool(tenancy.adaptive, scoped))
        except (SQLAlchemyError, ValueError):
            raise ModelUnavailableError("Tenant routing evidence is unavailable.") from None
    snapshot = None
    if adaptive is not None:
        try:
            snapshot = await within_foreground(lambda: run_in_threadpool(adaptive.snapshot))
        except (SQLAlchemyError, ValueError):
            raise ModelUnavailableError("The active versioned routing policy is unavailable.") from None
        authority = _bound_ledger(request)
        budget_policy = authority.budgets.policy if authority is not None and authority.budgets is not None else None
        if snapshot.policy.bundle.finance != (budget_policy.fingerprint if budget_policy is not None else None):
            raise ModelUnavailableError("The active version is incompatible with the financial policy.")
        policy = snapshot.policy.bundle.routing
    timings["policy_lookup_ms"] = (time.perf_counter() - started_lookup) * 1000
    candidate_profiles = CandidateProfiles()
    if mode != "legacy" or getattr(request.app.state, "candidate_profile_mode", "off") == "shadow":
        started_profiles = time.perf_counter()
        candidate_profiles = CandidateProfiles(status="unavailable")
        if analysis is not None:
            try:
                current_analysis = analysis
                candidate_profiles = await within_foreground(lambda: run_in_threadpool(
                    _shadow_candidates, body, current_analysis, request, policy.quality_method if policy else None,
                ))
            except ProviderError:
                raise
            except Exception:
                logger.warning("Candidate profiles unavailable")
        timings["profiles_ms"] = (time.perf_counter() - started_profiles) * 1000
    request.state.candidate_profiles = candidate_profiles
    if degradation is not None and candidate_profiles.status == "unavailable":
        degraded = degradation.resolve("prediction")
        request.state.degradation = degraded
        if degraded.action == "reject":
            raise ModelUnavailableError("The configured prediction evidence is unavailable.")
    decision = None
    ledger = _bound_ledger(request)
    accounting_id: UUID | None = None
    learning = _bound_learning(request)
    picked: UUID | None = None
    picked_complete = False
    if learning is not None and ledger is not None:
        try:
            accounting_id = getattr(request.state, "claimed_accounting_id", None)
            if accounting_id is None:
                accounting_id = await run_in_threadpool(ledger.create_request, context.request_id, context.trace_id)
            await run_in_threadpool(
                learning.enroll, accounting_id, mode="stream" if body.stream else "unary", task=category,
                complexity=analysis.complexity.level if analysis else "unknown",
                synthetic=(getattr(request.app.state, "experimental_routing_evidence", False) or
                           getattr(request.app.state, "verification_origin", "") == "synthetic_fixture"),
            )
        except (SQLAlchemyError, ValueError):
            if adaptive is not None or scoped is not None:
                raise LedgerUnavailableError("Versioned routing requires scoped learning evidence.") from None
            logger.warning("Learning enrollment unavailable")
            learning = None
        else:
            async def observe_learning(state: str, partial: bool) -> None:
                try:
                    await run_in_threadpool(
                        learning.receipt, accounting_id, picked, complete=picked_complete, delivery=state, partial=partial,
                        decision=getattr(request.state, "routing_decision", None),
                        financial_denial=getattr(request.state, "learning_financial_denial", None),
                    )
                    verification = getattr(request.state, "verification_decision", None)
                    if verification is not None and verification.status == "local" and not recovery_applies:
                        await run_in_threadpool(learning.assessment, verification)
                except (SQLAlchemyError, ValueError):
                    logger.warning("Learning delivery evidence unavailable")

            request.state.learning_delivery = observe_learning
    if mode in ("shadow", "intelligent"):
        request.state.routing_timings = timings
        decision = await within_foreground(lambda: _routing_decision(
            request, mode, model_config, candidate_profiles, body, analysis, policy, timings, adaptive, snapshot, accounting_id,
        ))
        if mode == "intelligent":
            target = decision.execution_target
            if target is None:
                logger.info("Routing decision rejected", extra={"routing_decision": decision.diagnostics()})
                if decision.method == "blocked":
                    raise NoViableRouteError("No model satisfies the active routing policy.")
                raise ModelUnavailableError("The active routing decision is unavailable.")
            selected = MODEL_REGISTRY.get(target.alias)
            if (
                selected is None or not selected.enabled or ModelIdentity.from_model(selected) != target.identity
                or getattr(request.app.state, "candidate_credentials", {}).get(selected.provider) is False
            ):
                logger.info("Selected deployment unavailable", extra={"routing_decision": decision.diagnostics()})
                raise ModelUnavailableError("The selected deployment is unavailable.")
            model_config = selected
            reason = ("Selected by the active routing policy." if decision.method == "ranking"
                      else "Retained the compatible legacy model while prediction evidence is incomplete.")
    log_fields = {
        "prompt": prompt, "tier": classification.tier.value, "model_id": model_config.id, "provider": model_config.provider,
    }
    can_verify = scoped is None and model_config.id != JUDGE_MODEL_ID and body.prompt is not None and body.system_instruction is None
    accounted: AccountedAttempt | None = None
    verification_mode = getattr(request.app.state, "verification_mode", "legacy")
    verification_service = None
    if verification_mode != "legacy":
        state = request.app.state
        verification_service = SelectiveVerification(
            verification_mode, getattr(state, "verification_policy", None),
            JudgeEnvironment(MODEL_REGISTRY, state.providers, getattr(state, "candidate_credentials", {}),
                             state.pricing_config, state.pricing_registry),
            origin=getattr(state, "verification_origin", "authorized_observation"),
        )

    def publish_verification(result: VerificationDecision) -> None:
        request.state.verification_decision = result
        logger.info("Verification decision", extra={"verification": result.diagnostics()})

    def observe_delivery(parent: UUID, foreground: UUID, selection: UUID | None, selected: UUID | None) -> None:
        async def observe(state: DeliveryState, code: int | None) -> None:
            if ledger is not None:
                try:
                    await run_in_threadpool(
                        append_quality, ledger.sessions, parent, foreground, "delivery",
                        DeliveryReceipt(state=state, status_code=code, selection_id=selection, selected_attempt=selected),
                    )
                except (SQLAlchemyError, ValueError):
                    logger.warning("Delivery evidence could not be recorded")
        request.state.quality_delivery = observe

    async def audit_stream(result: VerificationDecision) -> None:
        if ledger is not None and result.accounting_id is not None and result.foreground_attempt is not None:
            try:
                await run_in_threadpool(
                    append_quality, ledger.sessions, result.accounting_id, result.foreground_attempt, "original_evaluation", result,
                )
            except (SQLAlchemyError, ValueError):
                logger.warning("Post-delivery quality evidence could not be recorded")

    async def verify_stream(service: SelectiveVerification, work: Work, authority: ProviderCallLedger) -> None:
        try:
            await service.run(work, authority, publish_verification)
        finally:
            with CancelScope(shield=True):
                await audit_stream(request.state.verification_decision)

    async def verify_learning(service: SelectiveVerification, work: Work, authority: ProviderCallLedger) -> None:
        await service.run(work, authority, publish_verification)
        result = getattr(request.state, "verification_decision", None)
        if result is not None and learning is not None:
            try:
                await run_in_threadpool(learning.assessment, result)
            except (SQLAlchemyError, ValueError):
                logger.warning("Learning assessment unavailable")

    async def close_request(
        row_id: int | None, outcome: str | None, answer: str | None, *, persisted: bool = True,
        observation: ProviderResponse | ProviderResponseChunk | None = None,
    ) -> RequestCostSummary:
        eligible = (
            verification_service is None and can_verify and outcome in ("completed", "truncated")
            and bool(answer and answer.strip())
        )
        work: Work | None = None
        candidate: Candidate | None = None
        if verification_service is not None:
            candidate = Candidate(
                body, answer or "", category, outcome or "incomplete", deployment(model_config),
                observed(observation.provider, observation.reported_model) if observation is not None else None,
                context.request_id, context.trace_id,
            )
            planned: Work = await run_in_threadpool(
                verification_service.plan, candidate,
                complexity=analysis.complexity.level if analysis is not None else "unknown",
                analysis_version=analysis.features.schema_version if analysis is not None else None,
                accounting_id=accounting_id, foreground_attempt=accounted.id if accounted else None,
                can_account=ledger is not None and persisted,
            )
            work = planned
            publish_verification(planned.decision)
        if ledger is None:
            if eligible and row_id is not None and answer is not None:
                background_tasks.add_task(verify_response, row_id, prompt, answer, classification.tier.value)
            return RequestCostSummary(status="disabled")
        if accounting_id is not None:
            claimed = False
            try:
                durable: Scheduling | None = getattr(request.app.state, "durable_verification", None)
                if durable is not None and scoped is not None:
                    durable = durable.for_ledger(scoped.ledger)
                if (durable is not None and not recovery_applies and persisted and work is not None and work.job is not None
                        and candidate is not None):
                    # No in-process verifier is enqueued on this path, including
                    # when the broker is unavailable or payload cannot be retained.
                    with CancelScope(shield=True):
                        try:
                            identity = await run_in_threadpool(durable.schedule, work, candidate, row_id)
                        except (ValueError, SQLAlchemyError, AccessDenied, AuthenticationRequired):
                            await run_in_threadpool(durable.publisher.jobs.reject, accounting_id, row_id)
                            publish_verification(work.decision.model_copy(update={
                                "status": "failed", "reason": "durable_scheduling_unavailable",
                            }))
                        else:
                            request.state.background_job_id = identity
                            background_tasks.add_task(durable.publisher.publish, identity)
                    return await run_in_threadpool(aggregate_request, ledger, accounting_id)
                with CancelScope(shield=True):
                    await run_in_threadpool(
                        ledger.close_foreground, accounting_id, row_id,
                        expects_verification=persisted and (eligible or work is not None and work.job is not None),
                    )
                claimed = True
                if work is not None and work.job is not None and verification_service is not None:
                    if body.stream and recovery_applies:
                        schedule(verify_stream, verification_service, work, ledger)
                    elif learning is not None:
                        schedule(verify_learning, verification_service, work, ledger)
                    else:
                        schedule(verification_service.run, work, ledger, publish_verification)
                elif eligible and persisted and row_id is not None and answer is not None and accounted is not None:
                    verification = VerificationAccounting(
                        ledger, accounting_id, accounted.id, context.request_id, context.trace_id,
                        request.app.state.pricing_config, accounted.registry, request.app.state.providers,
                    )
                    schedule(
                        verify_accounted_response, row_id, prompt, answer, classification.tier.value, verification,
                    )
                elif body.stream and recovery_applies and work is not None:
                    await audit_stream(work.decision)
                if persisted:
                    return await run_in_threadpool(aggregate_request, ledger, accounting_id)
            except (SQLAlchemyError, ValueError):
                logger.error("Request accounting remains unresolved", extra={"accounting_id": str(accounting_id)})
                if not claimed and work is not None and work.job is not None:
                    publish_verification(work.decision.model_copy(update={
                        "status": "failed", "reason": "verification_scheduling_unresolved",
                    }))
        return RequestCostSummary(
            accounting_id=accounting_id, status="unavailable", reasons=("accounting_persistence_unavailable",),
        )

    logger.info(
        "Routing completion request",
        extra={
            "tier": classification.tier.value,
            "model_id": model_config.id,
            "provider": model_config.provider,
            "reason": reason,
            "request_analysis": analysis.diagnostics() if analysis is not None else {"analysis_status": "unavailable"},
            "request_intelligence_mode": "shadow" if shadow_enabled else "off",
            "supervised": prediction.diagnostics(),
            "candidate_profiles": candidate_profiles.diagnostics(),
        },
    )

    initial_denial: CircuitOpenError | None = None
    try:
        limit = model_config.max_output_tokens
        if body.max_tokens is not None and limit is not None and body.max_tokens > limit:
            raise ProviderInvalidRequestError("Requested token limit exceeds the configured model limit.")
        provider_request = ProviderRequest(
            model=model_config.provider_model_name, prompt=body.prompt, messages=body.messages,
            system_instruction=body.system_instruction, temperature=body.temperature,
            max_tokens=body.max_tokens if body.max_tokens is not None else limit,
            stop_sequences=body.stop_sequences, request_id=context.request_id, trace_id=context.trace_id,
        )
        providers = request.app.state.providers
        provider = _get_provider(providers, model_config)
        if execution is not None:
            credentials = getattr(request.app.state, "candidate_credentials", {})
            snapshot = (model_config.provider, provider_request.model)
            if execution.runtime.policy.circuit.backend == "redis":
                request.state.provider_health = await within_foreground(lambda: run_in_threadpool(
                    execution.runtime.snapshot, snapshot, adapter=True, credential=credentials.get(model_config.provider),
                ))
            else:
                request.state.provider_health = execution.runtime.snapshot(
                    snapshot, adapter=True, credential=credentials.get(model_config.provider),
                )
        _validate_capabilities(model_config, provider, provider_request, stream=body.stream)
        pricing_registry = request.app.state.pricing_registry
        pricing_context = request.app.state.pricing_config.context_for(model_config.provider, provider_request.model)
        started_at = datetime.now(UTC)
        estimate_request = provider_request.model_copy(update={"max_tokens": body.max_tokens})
        estimate = estimate_cost(
            model_config, estimate_request, registry=pricing_registry, context=pricing_context, at=started_at,
            revision=model_config.model_revision if mode == "intelligent" else None,
        )
        if ledger is not None:
            started_intent = time.perf_counter()
            try:
                with CancelScope(shield=True):
                    if accounting_id is None:
                        accounting_id = getattr(request.state, "claimed_accounting_id", None)
                        if accounting_id is None:
                            accounting_id = await run_in_threadpool(ledger.create_request, context.request_id, context.trace_id)
            except SQLAlchemyError:
                raise LedgerUnavailableError("Accounting request could not be committed.") from None
            correlate(accounting=accounting_id)
            try:
                accounted = await prepare_accounted_attempt(
                    ledger, accounting_id, purpose="original", provider=model_config.provider,
                    requested_model=provider_request.model, registry=pricing_registry, context=pricing_context,
                    estimate=estimate, started_at=started_at, decision=decision,
                    provider_request=provider_request,
                )
            except CircuitOpenError as exc:
                if fallback_policy is None:
                    raise
                initial_denial = exc
            if decision is not None and accounted is not None:
                decision = decision.bind(accounting_id, accounted.id)
                request.state.routing_decision = decision
                timings["accounting_intent_ms"] = (time.perf_counter() - started_intent) * 1000
        if decision is not None:
            logger.info("Routing decision authorized", extra={"routing_decision": decision.diagnostics()})

        def financial_result(
            returned_model: str | None, usage: TokenUsage | None, observed_provider: str | None,
            summary: RequestCostSummary, settled: SettledAttempt | None,
        ) -> CompletionFinancials:
            actual = settled.actual if settled is not None else calculate_actual_cost(
                model_config.provider, provider_request.model, returned_model, usage,
                registry=pricing_registry, context=pricing_context, started_at=started_at,
                reported_provider=observed_provider,
            )
            return CompletionFinancials.from_costs(estimate, actual).model_copy(update={"request_accounting": summary})

        if body.stream:
            picked = accounted.id if accounted is not None else None
            started = time.monotonic()
            stream_total = None
            stream_request = provider_request
            if execution is not None and accounted is not None:
                policy_limits = execution.runtime.policy
                stream_total = execution.deadline.child(min(policy_limits.stream_total_seconds, provider.default_timeout), "stream_total")
                accounted.attempt_limit = stream_total.require()
                stream_request = provider_request.model_copy(update={"timeout": accounted.attempt_limit})
            if recovery_applies and accounting_id is not None and accounted is not None:
                observe_delivery(accounting_id, accounted.id, None, accounted.id)

            async def finalize_stream(
                chunk: ProviderResponseChunk | None, error: BaseException | None, answer: str | None,
            ) -> CompletionFinancials:
                nonlocal picked_complete
                picked_complete = error is None and chunk is not None and chunk.terminal and chunk.outcome == "completed"
                usage = chunk.usage if chunk is not None and chunk.terminal else None
                outcome = chunk.outcome if chunk else None
                error_code = None
                if error is not None:
                    if isinstance(error, ApplicationError):
                        error_code = error.error_code
                    else:
                        error_code = "STREAM_CANCELLED" if isinstance(error, asyncio.CancelledError) else "PROVIDER_EXECUTION_ERROR"
                if error_code is None and outcome not in ("completed", "truncated"):
                    error_code = f"STREAM_{(outcome or 'incomplete').upper()}"
                settled = None
                if accounted is not None:
                    settled = await accounted.failure(error, chunk) if error is not None else await accounted.settle(chunk, "completed")
                row_id = await record_legacy(
                    **log_fields, input_tokens=usage.input_tokens if usage else None,
                    output_tokens=usage.output_tokens if usage else None, cost_usd=_legacy_cost(model_config, usage),
                    latency_ms=chunk.latency_ms if chunk and chunk.latency_ms is not None
                    else (time.monotonic() - started) * 1000,
                    error=f"[{model_config.provider.upper()}] {error_code}" if error_code else None,
                )
                summary = await close_request(
                    row_id, outcome if error is None else None, answer, persisted=settled is None or settled.persisted,
                    observation=chunk if error is None and chunk is not None and chunk.terminal else None,
                )
                if ledger is not None and ledger.budgets is not None and settled is not None and not settled.persisted:
                    raise LedgerUnavailableError("Stream financial settlement is unavailable.")
                return financial_result(
                    chunk.reported_model if chunk else None, usage, chunk.provider if chunk else None, summary, settled,
                )

            return CompletionStreamResponse(completion_events(
                provider.stream(stream_request), provider_request, model_config.provider, finalize_stream,
                capture_for_verifier=(can_verify if verification_service is None else (
                    verification_mode in ("selective", "shadow") and verification_service.policy is not None
                    and verification_service.policy.allow_stream
                )),
                before_dispatch=accounted.dispatch if accounted is not None else None,
                execution=execution, total=stream_total, on_first_pull=partial(accounted.begin, "stream") if accounted is not None else None,
            ))
        async def generate_primary() -> tuple[ProviderResponse, SettledAttempt | None]:
            nonlocal accounted
            if initial_denial is not None:
                raise initial_denial
            settled = None
            if accounted is None:
                response = await dispatch_completion(providers, model_config, provider_request)
            elif (execution is not None and ledger is not None and accounting_id is not None and not recovery_applies
                  and provider.supports_accounted_retry and execution.runtime.policy.retry.max_attempts > 1):
                authority, parent = ledger, accounting_id

                async def prepare_retry(previous: UUID) -> AccountedAttempt:
                    stamp = datetime.now(UTC)
                    quote = estimate_cost(model_config, estimate_request, registry=pricing_registry, context=pricing_context, at=stamp,
                                          revision=model_config.model_revision if mode == "intelligent" else None)
                    return await prepare_accounted_attempt(
                        authority, parent, purpose="retry", provider=model_config.provider, requested_model=provider_request.model,
                        registry=pricing_registry, context=pricing_context, estimate=quote, started_at=stamp, predecessor=previous,
                        provider_request=provider_request,
                    )

                retry_steps: list[RetryStep] = []
                request.state.provider_retries = retry_steps
                response, settled, accounted = await generate_foreground(
                    accounted, provider, provider_request, prepare_retry, retry_steps,
                    max_attempts=fallback_policy.max_attempts if fallback_policy else None,
                )
            else:
                response, settled = await accounted.generate(provider, provider_request)
            return response, settled

        try:
            response, settled = await generate_primary()
        except ProviderError as primary_error:
            if fallback_policy is None or execution is None or ledger is None or accounting_id is None:
                raise
            state = request.app.state
            alternative = await fallback(
                fallback_policy, JudgeEnvironment(MODEL_REGISTRY, providers, getattr(state, "candidate_credentials", {}),
                                                  state.pricing_config, pricing_registry),
                execution, primary_error, ledger, accounting_id, original=model_config, body=body,
                request=provider_request, features=analysis.features if analysis else None,
                routing=decision,
            )
            if alternative is None:
                raise
            response, settled, accounted, plan = alternative
            assert plan.model is not None and plan.estimate is not None and plan.request is not None
            model_config, estimate, provider_request = plan.model, plan.estimate, plan.request
            log_fields.update(model_id=model_config.id, provider=model_config.provider)
            can_verify = scoped is None and model_config.id != JUDGE_MODEL_ID and body.prompt is not None and body.system_instruction is None
            reason = "An eligible fallback deployment supplied the response."
            request.state.fallback_decision = plan.decision
        if (execution is not None or ledger is not None and ledger.budgets is not None) and settled is not None and not settled.persisted:
            raise LedgerUnavailableError("The foreground attempt could not be settled.")
        outcome = response.metadata.get("outcome")
        if not isinstance(outcome, str) or outcome not in _OUTCOMES:
            raise ProviderExecutionError("Provider response has no recognized outcome.")
    except (ProviderError, LedgerUnavailableError, AccessDenied, AuthenticationRequired) as exc:
        row_id = await record_legacy(**log_fields, error=f"[{model_config.provider.upper()}] {exc.error_code}")
        if accounted is not None:
            if execution is not None and accounted.last_settlement is None and not accounted.dispatched:
                await accounted.failure(exc)
            await close_request(row_id, None, None, persisted=not isinstance(exc, LedgerUnavailableError))
        elif ledger is not None and accounting_id is not None and ledger.budgets is not None:
            await close_request(row_id, None, None, persisted=False)
        elif execution is not None and ledger is not None and accounting_id is not None:
            with CancelScope(shield=True):
                await run_in_threadpool(ledger.close_foreground, accounting_id, row_id, expects_verification=False)
        raise
    except asyncio.CancelledError:
        if accounted is not None:
            with CancelScope(shield=True):
                if execution is not None and accounted.last_settlement is None and not accounted.dispatched:
                    await accounted.failure(asyncio.CancelledError())
                await close_request(None, None, None)
        elif ledger is not None and accounting_id is not None and ledger.budgets is not None:
            with CancelScope(shield=True):
                await close_request(None, None, None, persisted=False)
        elif execution is not None and ledger is not None and accounting_id is not None:
            with CancelScope(shield=True):
                await run_in_threadpool(ledger.close_foreground, accounting_id, None, expects_verification=False)
        raise

    usage = response.usage
    input_tokens = usage.input_tokens if usage is not None else None
    output_tokens = usage.output_tokens if usage is not None else None
    cost = _legacy_cost(model_config, usage)
    row_id = await record_legacy(
        **log_fields, input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost,
        latency_ms=response.latency_ms,
    )

    logger.info(
        "Completion response recorded",
        extra={
            "request_log_id": row_id,
            "model_used": model_config.id,
            "tier": classification.tier.value,
            "outcome": outcome,
            "cost_usd": cost,
            "latency_ms": response.latency_ms,
        },
    )

    if recovery_applies and recovery_policy is not None:
        if any(item is None for item in (accounting_id, ledger, accounted, settled, verification_service)):
            raise QualityAuditUnavailable("Quality recovery accounting is unavailable.")
        assert accounting_id is not None and ledger is not None and accounted is not None
        assert settled is not None and verification_service is not None
        service = QualityRecovery(verification_service, recovery_policy, ledger)
        recovery = Execution(execution.runtime, execution.deadline.child(
            execution.runtime.policy.recovery_seconds, "recovery",
        )) if execution is not None else None
        with recovery.bind() if recovery is not None else nullcontext():
            replay = await service.run(
                body, provider_request, model_config, response, accounted, settled, accounting_id=accounting_id,
                row_id=row_id, analysis=analysis, routing_decision=decision.id if decision else None,
            )
        summary = await run_in_threadpool(aggregate_request, ledger, accounting_id)
        financial = financial_result(response.reported_model, usage, response.provider, summary, settled)
        choice = replay.decision
        request.state.quality_recovery = choice
        request.state.quality_recovery_timings = replay.timings_ms
        delivered_quality = choice.alternative_quality if choice.disposition == "alternative_selected" else choice.original_quality
        request.state.quality_headers = {
            "x-quality-recovery": choice.disposition,
            "x-quality-status": delivered_quality.status if delivered_quality else "indeterminate",
            "x-accounting-id": str(accounting_id),
            "x-original-model": model_config.id,
        }
        observed_attempt = choice.selected.attempt_id if choice.selected is not None else None
        picked = observed_attempt
        observe_delivery(accounting_id, accounted.id, choice.id, observed_attempt)
        if choice.disposition == "withheld":
            raise QualityRequirementsUnsatisfied("The pre-delivery quality policy withheld this response.")
        if choice.disposition == "alternative_selected":
            response, model_config = replay.selected.response, replay.model
            outcome = response.metadata["outcome"]
            reason = "The alternative answer satisfies the configured quality requirements."
            usage = response.usage
            input_tokens = usage.input_tokens if usage else None
            output_tokens = usage.output_tokens if usage else None
            cost = _legacy_cost(model_config, usage)
    else:
        picked = accounted.id if accounted is not None else None
        summary = await close_request(
            row_id, outcome, response.content, persisted=settled is None or settled.persisted, observation=response,
        )
        financial = financial_result(response.reported_model, usage, response.provider, summary, settled)

    picked_complete = outcome == "completed" and bool(response.content)
    return CompletionResponse(
        output="" if outcome == "blocked" else response.content,
        model_used=model_config.id,
        tier=classification.tier.value,
        reason=reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        latency_ms=response.latency_ms,
        model=response.model,
        provider=response.provider,
        finish_reason=response.finish_reason,
        outcome=outcome,
        usage=public_usage(usage),
        request_id=context.request_id,
        trace_id=context.trace_id,
        financial=financial,
    )


@router.get("/v1/models", response_model=ModelsResponse)
def get_models(request: Request) -> ModelsResponse:
    providers = getattr(request.app.state, "providers", {})

    def discovery(model: ModelConfig) -> ModelInfo:
        provider = providers.get(model.provider)
        effective = effective_capabilities(
            model.capabilities, provider.get_capabilities() if provider and provider.provider_name == model.provider else set(),
        )
        return ModelInfo(
            id=model.id,
            provider=model.provider,
            cost_per_input_token=model.cost_per_input_token,
            cost_per_output_token=model.cost_per_output_token,
            quality_tier=model.quality_tier.value,
            capabilities=sorted(effective, key=lambda cap: cap.value),
            model_capabilities={cap: model.capabilities.state(cap) for cap in Cap},
        )

    return ModelsResponse(
        models=[discovery(model) for model in list_models()]
    )


@router.get("/v1/stats", response_model=Stats)
def get_stats(request: Request) -> Stats:
    if getattr(request.state, "principal", None) is not None:
        raise AccessDenied()
    return compute_stats()


@router.put("/v1/routing-config", response_model=RoutingConfig)
def update_routing_config(new_config: RoutingConfig, request: Request) -> RoutingConfig:
    if getattr(request.state, "principal", None) is not None:
        raise AccessDenied()
    validate_routing_config(new_config)

    request.app.state.router = Router(new_config)
    logger.info(
        "Routing configuration updated successfully",
        extra={"routing": new_config.routing},
    )
    return new_config
