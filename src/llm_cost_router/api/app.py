import logging
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router import settings
from llm_cost_router.api.errors import register_exception_handlers
from llm_cost_router.api.authentication import AuthenticationMiddleware, ROUTES
from llm_cost_router.observability.config import TelemetryConfig
from llm_cost_router.observability.http import TelemetryMiddleware
from llm_cost_router.observability.telemetry import Telemetry
from llm_cost_router.api.console import console_router
from llm_cost_router.api.idempotency import RequestIdempotency
from llm_cost_router.api.request_context import RequestContextMiddleware
from llm_cost_router.api.routes import router
from llm_cost_router.api.tenant_routes import tenant_router
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.auth.secrets import EncryptionSettings, check_retained
from llm_cost_router.classifier import build_classifier
from llm_cost_router.classifier.heuristic import HeuristicClassifier
from llm_cost_router.classifier.supervised import MODEL_ROOT, load_shadow
from llm_cost_router.core.exceptions import ConfigurationError
from llm_cost_router.cost.activation import load_pricing
from llm_cost_router.cost.budget import configured_budgets
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.learning.feedback import LearningStore, Scope, check_schema as check_learning_schema
from llm_cost_router.learning.registry import PolicyRegistry
from llm_cost_router.learning.runtime import AdaptiveRuntime
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord, ExperimentRecord
from llm_cost_router.database.background_models import BackgroundJob, FallbackRecord
from llm_cost_router.database.idempotency_models import LogicalStep, RequestReplay
from llm_cost_router.database.quality_audit import check_quality_schema
from llm_cost_router.database.session import dispose_engine, get_db_session, get_session_factory
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.observability import get_logger, setup_logging
from llm_cost_router.providers import AnthropicAdapter, GeminiAdapter, OllamaAdapter, OpenAIAdapter, init_providers
from llm_cost_router.reliability.policy import load_policy as load_reliability_policy
from llm_cost_router.reliability.fallback import load_policy as load_fallback_policy
from llm_cost_router.reliability.degradation import load_policy as load_degradation_policy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import load_routing_config
from llm_cost_router.router.policy_config import load_operator_policy
from llm_cost_router.router.prediction_evidence import EvidenceBook, load_real_evidence
from llm_cost_router.router.router import Router
from llm_cost_router.storage.db import init_db
from llm_cost_router.verification.policy import load_policy as load_verification_policy
from llm_cost_router.verification.recovery_policy import load_recovery_policy

logger = get_logger("api.app")


class _PrivateAccessLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # ASGI server access records include unvalidated paths and query strings.
        # Application security events already log a bounded result code.
        return False


def check_background_schema(ledger: ProviderCallLedger) -> None:
    with get_db_session(ledger.sessions) as session:
        session.execute(select(BackgroundJob.id).limit(0))
        session.execute(select(FallbackRecord.id).limit(0))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not logging.getLogger("llm_cost_router").handlers:
        setup_logging()
    logger.info(
        "Starting LLM Cost Autopilot API",
        extra={
            "app_name": settings.get_settings().app_name,
            "environment": settings.ENVIRONMENT,
            "classifier": settings.CLASSIFIER,
        },
    )

    cfg = settings.get_settings()
    tenant_enabled = cfg.tenant_mode == "authenticated"
    app.state.tenant_required = cfg.is_production or tenant_enabled
    app.state.tenant_runtime = None
    app.state.request_quota = None
    if cfg.is_production and not tenant_enabled:
        raise ConfigurationError("Production requires authenticated tenant mode.")
    if cfg.is_production and (cfg.rate_limit_policy_file is None or not cfg.security_audit_enabled):
        raise ConfigurationError("Production requires shared ingress quota and durable security audit.")
    if cfg.security_audit_enabled and not tenant_enabled:
        raise ConfigurationError("Security audit requires authenticated tenant mode.")
    if cfg.rate_limit_policy_file is not None:
        if not tenant_enabled:
            raise ConfigurationError("Shared ingress quota requires authenticated tenant mode.")
        from llm_cost_router.auth.rate_limit import RedisQuota, load_policy
        from llm_cost_router.cache.redis import get_redis_client

        try:
            quota_policy = await run_in_threadpool(load_policy, cfg.rate_limit_policy_file)
        except (ValueError, OSError):
            raise ConfigurationError("Invalid shared ingress quota configuration.") from None
        app.state.request_quota = RedisQuota(quota_policy, get_redis_client(cfg))
    if tenant_enabled and (not settings.PROVIDER_LEDGER_ENABLED or cfg.verification_mode == "legacy"):
        raise ConfigurationError("Authenticated tenancy requires strict accounting and an explicit verification mode.")
    app.state.degradation_policy = None
    if cfg.degradation_policy_file is not None:
        try:
            app.state.degradation_policy = await run_in_threadpool(load_degradation_policy, cfg.degradation_policy_file)
        except (ValueError, OSError, RecursionError):
            raise ConfigurationError("The requested degradation policy is unavailable.") from None
    app.state.reliability = None
    if cfg.reliability_mode == "enforce":
        if not settings.PROVIDER_LEDGER_ENABLED:
            raise ConfigurationError("Provider reliability requires strict accounting.")
        try:
            reliability_policy = await run_in_threadpool(load_reliability_policy, cfg.reliability_policy_file)
        except (OSError, ValueError, RecursionError):
            raise ConfigurationError("The provider reliability policy is unavailable.") from None
        app.state.reliability = Reliability(reliability_policy)
    app.state.fallback_policy = None
    if cfg.fallback_mode == "json":
        if app.state.reliability is None:
            raise ConfigurationError("JSON fallback requires enforced reliability and strict accounting.")
        try:
            app.state.fallback_policy = await run_in_threadpool(load_fallback_policy, cfg.fallback_policy_file, MODEL_REGISTRY)
        except (OSError, ValueError, RecursionError):
            raise ConfigurationError("The fallback policy is unavailable.") from None
    app.state.recovery_policy = None
    if cfg.recovery_mode == "json":
        if cfg.verification_mode != "selective" or not settings.PROVIDER_LEDGER_ENABLED:
            raise ConfigurationError("JSON quality recovery requires selective verification and strict accounting.")
        try:
            app.state.recovery_policy = await run_in_threadpool(load_recovery_policy, cfg.recovery_policy_file, MODEL_REGISTRY)
        except (OSError, ValueError):
            raise ConfigurationError("The quality recovery policy is unavailable.") from None
    app.state.verification_mode = cfg.verification_mode
    app.state.verification_policy = None
    if cfg.verification_mode in ("selective", "shadow") or (
        cfg.verification_mode == "off" and cfg.verification_policy_file is not None
    ):
        try:
            verification_policy = await run_in_threadpool(load_verification_policy, cfg.verification_policy_file, MODEL_REGISTRY)
            if cfg.verification_mode == "off" and verification_policy.has_mandatory_scope:
                raise ValueError("Off mode conflicts with required verification scopes.")
            app.state.verification_policy = verification_policy
        except (OSError, ValueError, RecursionError):
            raise ConfigurationError("The verification policy is unavailable or incompatible with its mode.") from None
    app.state.routing_mode = cfg.routing_mode
    app.state.routing_policy = None
    if cfg.routing_mode != "legacy":
        try:
            app.state.routing_policy = await run_in_threadpool(load_operator_policy, cfg.routing_policy_file, MODEL_REGISTRY)
        except (OSError, ValueError, RecursionError):
            if cfg.routing_mode == "intelligent":
                raise ConfigurationError("The active intelligent routing policy is unavailable.") from None
            logger.warning("Shadow routing policy unavailable")

    routing_config = load_routing_config(settings.ROUTING_CONFIG_PATH)
    app.state.pricing_config, app.state.pricing_registry = load_pricing(settings.PRICING_CONFIG_PATH)
    provider_ledger = None
    if settings.PROVIDER_LEDGER_ENABLED:
        sessions = get_session_factory()
        try:
            if tenant_enabled:
                tenants = await run_in_threadpool(TenantRuntime, sessions, cfg, app.state.routing_policy)
                await run_in_threadpool(tenants.check_schema)
                app.state.tenant_runtime = tenants
                budgets = None
            else:
                budgets = await run_in_threadpool(configured_budgets, sessions, cfg)
        except (SQLAlchemyError, ValueError, OSError):
            dispose_engine()
            raise ConfigurationError("Guarded budgets require a migrated schema and valid configuration.") from None
        provider_ledger = ProviderCallLedger(sessions, budgets=budgets)
    elif cfg.budget_mode == "guarded" or cfg.budget_policy_file is not None:
        raise ConfigurationError("Guarded budgets require strict accounting.")
    app.state.provider_ledger = provider_ledger
    app.state.learning = None
    if cfg.learning_scope is not None:
        if provider_ledger is None:
            raise ConfigurationError("Learning evidence requires strict accounting.")
        try:
            scope = Scope(deployment=cfg.learning_scope)
            await run_in_threadpool(check_learning_schema, provider_ledger.sessions)
        except (ValueError, SQLAlchemyError):
            raise ConfigurationError("Learning evidence requires revision 010 and a valid scope.") from None
        app.state.learning = LearningStore(provider_ledger.sessions, scope, origin=cfg.learning_provenance)
    app.state.adaptive_runtime = None
    if cfg.routing_experiment_id is not None and not cfg.versioned_routing_enabled:
        raise ConfigurationError("A routing experiment requires versioned routing.")
    if cfg.versioned_routing_enabled and not tenant_enabled:
        if cfg.routing_mode != "intelligent" or provider_ledger is None or app.state.learning is None:
            raise ConfigurationError("Versioned routing requires intelligent mode, strict accounting and scoped learning.")
        financial_policy = provider_ledger.budgets.policy if provider_ledger.budgets is not None else None
        registry = PolicyRegistry(
            provider_ledger.sessions, app.state.learning.scope, app.state.routing_policy, MODEL_REGISTRY,
            finance=financial_policy.fingerprint if financial_policy is not None else None,
        )
        try:
            with get_db_session(provider_ledger.sessions) as session:
                session.execute(select(AdaptiveDecisionRecord.id).limit(0))
                session.execute(select(ExperimentRecord.id).limit(0))
            await run_in_threadpool(registry.resolve)
        except (SQLAlchemyError, ValueError):
            raise ConfigurationError("Versioned routing requires revision 011 and an approved compatible active policy.") from None
        app.state.adaptive_runtime = AdaptiveRuntime(registry, app.state.learning, experiment_id=cfg.routing_experiment_id)
    app.state.request_idempotency = None
    try:
        encryption = app.state.tenant_runtime.encryption if tenant_enabled else EncryptionSettings.load(cfg)
    except ValueError:
        raise ConfigurationError("Invalid application secret configuration.") from None
    if cfg.request_idempotency_mode != "off" or cfg.job_idempotency_mode == "guarded":
        if provider_ledger is None:
            raise ConfigurationError("Idempotency requires strict accounting.")
        try:
            with get_db_session(provider_ledger.sessions) as session:
                session.execute(select(RequestReplay.id).limit(0))
                session.execute(select(LogicalStep.id).limit(0))
            if cfg.request_idempotency_mode != "off":
                if cfg.request_idempotency_key is not None and cfg.request_idempotency_key == cfg.background_payload_key:
                    raise ValueError("Use separate keys for replay and verification.")
                replay = RequestIdempotency(
                    provider_ledger, cfg.request_idempotency_key, cfg.request_idempotency_mode,
                    cfg.request_idempotency_scope, cfg.request_replay_seconds,
                    encryption=encryption.replay,
                )
                if cfg.replay_keyring_file is not None:
                    replay.verify_key()
                with get_db_session(provider_ledger.sessions) as session:
                    check_retained(session, "replay", encryption.replay, versioned_only=cfg.replay_keyring_file is None)
                if not tenant_enabled:
                    app.state.request_idempotency = replay
        except (ValueError, SQLAlchemyError):
            raise ConfigurationError("Request idempotency requires migration 007 and valid configuration.") from None
    app.state.durable_verification = None
    job_producer = None
    if cfg.background_job_mode == "durable":
        if provider_ledger is None or app.state.reliability is None or cfg.verification_mode != "selective":
            raise ConfigurationError("Durable verification requires selective evaluation, enforced reliability and strict accounting.")
        from llm_cost_router.workers.celery_app import make_app, sender
        from llm_cost_router.workers.payload import PayloadCipher, PayloadUnavailable
        from llm_cost_router.workers.publisher import Publisher
        from llm_cost_router.workers.repository import Jobs
        from llm_cost_router.workers.scheduling import Scheduling

        try:
            cipher = PayloadCipher(cfg.background_payload_key, encryption=encryption.worker)
            with get_db_session(provider_ledger.sessions) as session:
                check_retained(session, "worker", encryption.worker, versioned_only=cfg.background_keyring_file is None)
        except (PayloadUnavailable, SQLAlchemyError, ValueError):
            raise ConfigurationError("Durable verification requires a valid payload encryption key.") from None
        jobs = Jobs(provider_ledger, guarded=cfg.job_idempotency_mode == "guarded")
        job_producer = make_app(cfg)
        app.state.durable_verification = Scheduling(
            Publisher(jobs, sender(job_producer)), cipher, cfg.background_queue_seconds,
            app.state.reliability.policy.verification_seconds,
        )
    if provider_ledger is not None and (app.state.fallback_policy is not None or app.state.durable_verification is not None):
        try:
            await run_in_threadpool(check_background_schema, provider_ledger)
        except SQLAlchemyError:
            if job_producer is not None:
                job_producer.close()
            dispose_engine()
            raise ConfigurationError("Apply migration 006 before enabling fallback or durable verification.") from None
    if app.state.recovery_policy is not None and provider_ledger is not None:
        try:
            await run_in_threadpool(check_quality_schema, provider_ledger.sessions)
        except SQLAlchemyError:
            dispose_engine()
            raise ConfigurationError("Apply the quality audit migration before enabling JSON recovery.") from None
    logger.info(
        "Routing configuration loaded",
        extra={"tiers": list(routing_config.routing.keys())},
    )

    init_providers()
    if not tenant_enabled:
        init_db()
    app.state.classifier_degradation = None
    try:
        app.state.classifier = build_classifier()
    except (OSError, ValueError, ImportError):
        policy = app.state.degradation_policy
        if policy is None or policy.resolve("classifier").action != "heuristic":
            raise
        app.state.classifier = HeuristicClassifier()
        app.state.classifier_degradation = policy.resolve("classifier")
        logger.warning("Classification uses the authorized heuristic", extra={"dependency": "classifier"})
    app.state.router = Router(routing_config)
    app.state.candidate_profile_mode = cfg.candidate_profile_mode
    app.state.candidate_history = EvidenceBook()
    app.state.candidate_credentials = {
        "openai": bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip()),
        "anthropic": bool(settings.ANTHROPIC_API_KEY and settings.ANTHROPIC_API_KEY.strip()),
        "gemini": bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip()),
    }
    if (cfg.candidate_profile_mode == "shadow" or cfg.routing_mode != "legacy") and cfg.candidate_evidence_file is not None:
        try:
            app.state.candidate_history = await run_in_threadpool(load_real_evidence, cfg.candidate_evidence_file)
        except (OSError, ValueError):
            app.state.candidate_history = EvidenceBook(source_unavailable=True)
            logger.warning("Candidate prediction evidence unavailable")
    app.state.shadow_enabled = cfg.request_intelligence_mode == "shadow"
    app.state.shadow_classifier = None
    if app.state.shadow_enabled:
        app.state.shadow_classifier = await run_in_threadpool(
            load_shadow, cfg.project_root / MODEL_ROOT, cfg.request_intelligence_bundle,
        )
        if app.state.shadow_classifier is None:
            logger.warning("Supplementary classifier artifact unavailable")

    logger.info("LLM Cost Autopilot API initialized successfully")
    from llm_cost_router.cache import close_redis_client

    try:
        async with AsyncExitStack() as stack:
            if tenant_enabled:
                access_log = logging.getLogger("uvicorn.access")
                private_access = _PrivateAccessLog()
                access_log.addFilter(private_access)
                stack.callback(access_log.removeFilter, private_access)
            if job_producer is not None:
                stack.callback(job_producer.close)
            providers = (
                OpenAIAdapter(default_timeout=settings.PROVIDER_TIMEOUT_SECONDS),
                AnthropicAdapter(default_timeout=settings.PROVIDER_TIMEOUT_SECONDS),
                GeminiAdapter(default_timeout=settings.PROVIDER_TIMEOUT_SECONDS),
                OllamaAdapter(base_url=cfg.ollama_base_url, default_timeout=settings.PROVIDER_TIMEOUT_SECONDS),
            )
            app.state.providers = {
                provider.provider_name: await stack.enter_async_context(provider) for provider in providers
            }
            try:
                yield
            finally:
                app.state.providers.clear()
    finally:
        logger.info("Shutting down LLM Cost Autopilot API")
        if app.state.provider_ledger is not None:
            dispose_engine()
        close_redis_client()


def create_app(*, telemetry: Telemetry | None = None) -> FastAPI:
    @asynccontextmanager
    async def application_lifespan(app: FastAPI):
        cfg = TelemetryConfig() if telemetry is None else None
        runtime = telemetry
        if cfg is not None and (cfg.tracing != "off" or cfg.metrics):
            runtime = Telemetry(cfg)
        app.state.telemetry = runtime
        try:
            async with lifespan(app):
                yield
        finally:
            if runtime is not None and runtime is not telemetry:
                await run_in_threadpool(runtime.close)
            app.state.telemetry = telemetry

    app = FastAPI(title="LLM Cost Router", lifespan=application_lifespan)
    app.state.telemetry = telemetry
    cfg = settings.get_settings()
    app.state.tenant_required = cfg.is_production or cfg.tenant_mode == "authenticated"
    register_exception_handlers(app)
    app.add_middleware(AuthenticationMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(TelemetryMiddleware)
    app.include_router(router)
    app.include_router(tenant_router)
    app.include_router(console_router)

    def openapi() -> dict:
        schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
        tenant_enabled = app.state.tenant_required or getattr(app.state, "tenant_runtime", None) is not None
        if tenant_enabled:
            components = schema.setdefault("components", {})
            components.setdefault("securitySchemes", {})["PlatformBearer"] = {
                "type": "http", "scheme": "bearer", "bearerFormat": "LLM Cost Autopilot API key",
            }
            for path, methods in schema["paths"].items():
                for method, operation in methods.items():
                    operation["security"] = [{"PlatformBearer": []}]
                    rule = ROUTES.get((method.upper(), path))
                    if rule and rule[0] is not None:
                        operation["x-required-permission"] = rule[0].value
                    if rule and rule[1]:
                        operation["x-project-required"] = True
                    elif path in ("/v1/requests/{identity}", "/v1/console/request"):
                        operation["x-required-permission-any"] = ["usage:read", "request:read_own"]
                        operation["x-project-required"] = True
                    elif path == "/v1/requests/{identity}/feedback":
                        operation["x-required-permission"] = "feedback:submit"
            for disabled in ("/v1/routing-config", "/v1/stats"):
                schema["paths"].pop(disabled, None)
        else:
            for path in tuple(schema["paths"]):
                if path.startswith("/v1/console/") or path in ("/v1/session", "/v1/projects"):
                    schema["paths"].pop(path)
            for tenant_path in ("/v1/usage", "/v1/requests/{identity}", "/v1/requests/{identity}/feedback"):
                schema["paths"].pop(tenant_path, None)
        return schema

    app.openapi = openapi
    return app


app = create_app()
