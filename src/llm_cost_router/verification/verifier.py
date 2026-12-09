import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from anyio import CancelScope
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from llm_cost_router.core.exceptions import ApplicationError, LedgerUnavailableError, ProviderExecutionError
from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.estimation import estimate_cost
from llm_cost_router.cost.execution import prepare_accounted_attempt
from llm_cost_router.cost.ledger import LedgerConflict, ProviderCallLedger
from llm_cost_router.cost.ledger_evidence import Purpose
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.models.registry import get_model
from llm_cost_router.models.types import ModelConfig, ProviderRequestError
from llm_cost_router.observability import get_logger
from llm_cost_router.providers import send_request
from llm_cost_router.providers.interface import BaseProvider, ProviderRequest, ProviderResponse
from llm_cost_router.storage.failures import record_classifier_failure
from llm_cost_router.storage.request_log import mark_escalated, update_quality_score

logger = get_logger("verification.verifier")

# The judge model doubles as the reference-answer generator: its own response
# to the prompt serves as the "what the best model would have said" baseline
# that the cheap model's candidate answer is graded against.
JUDGE_MODEL_ID = "claude-sonnet-5"

# Below this, the cheap model's answer is considered a routing failure and
# gets escalated.
ESCALATION_THRESHOLD = 3.0

_SCORE_RE = re.compile(r"[1-5]")


def _build_judge_prompt(prompt: str, candidate_answer: str, reference_answer: str) -> str:
    return (
        "You are grading whether a CANDIDATE answer adequately addresses a PROMPT, "
        "compared to a stronger REFERENCE answer from a top-tier model.\n\n"
        f"PROMPT:\n{prompt}\n\n"
        f"CANDIDATE:\n{candidate_answer}\n\n"
        f"REFERENCE:\n{reference_answer}\n\n"
        "Rate how well the CANDIDATE agrees with the REFERENCE on a scale of 1-5, "
        "where 5 means fully equivalent in correctness and completeness, and 1 "
        "means completely wrong or missing the point. Respond with ONLY the "
        "single digit, nothing else."
    )


def verify_response(request_id: int, prompt: str, candidate_output: str, original_tier: int) -> None:
    """Runs as a FastAPI BackgroundTask after a cheap-tier response has already
    been returned to the caller. Best-effort: any provider failure or unparsable
    judge output is swallowed rather than raised, since nothing is listening for
    the result by the time this runs - the row simply keeps quality_score=NULL.

    Escalation here is necessarily after-the-fact: the original HTTP response
    already went out to the caller by the time this background job runs, so
    "escalating" can only mean logging that a stronger model's answer was
    available and how much extra it would have cost - not re-delivering a
    better response to a request that's already closed. This deviates from
    the original spec's "re-run and return the better result if latency
    permits," which assumed escalation happens inside the original request.

    On escalation, also records a classifier_failures row (original_tier ->
    the judge model's tier) - the training example the feedback loop
    (classifier/retrain.py) uses to correct future routing of similar prompts.
    """
    judge_model = get_model(JUDGE_MODEL_ID)
    try:
        reference = send_request(prompt, judge_model)
        judge_prompt = _build_judge_prompt(prompt, candidate_output, reference.output_text)
        judge_response = send_request(judge_prompt, judge_model)
    except ProviderRequestError as exc:
        logger.warning(
            "Judge provider request failed during response verification",
            extra={
                "context": {
                    "request_id": request_id,
                    "judge_model_id": judge_model.id,
                    "parsing_failure_reason": "Judge provider request error",
                    "evaluation_status": "provider_error",
                    "error_code": exc.error_code,
                    "error_type": type(exc).__name__,
                }
            },
        )
        return

    _apply_score(request_id, prompt, original_tier, judge_model, judge_response.output_text, reference.cost_usd)


def _apply_score(
    request_id: int, prompt: str, original_tier: int, judge_model: ModelConfig, judge_output: str,
    reference_cost: float | None,
) -> bool:
    match = _SCORE_RE.search(judge_output)
    if not match:
        logger.warning(
            "Judge response did not contain a valid rating score",
            extra={
                "context": {
                    "request_id": request_id,
                    "judge_model_id": judge_model.id,
                    "parsing_failure_reason": "No score digit (1-5) found in output",
                    "output_length": len(judge_output),
                    "evaluation_status": "unparsable_rating",
                }
            },
        )
        return False

    score = float(match.group())
    update_quality_score(request_id, score)
    logger.info(
        "Response verification completed",
        extra={
            "context": {
                "request_id": request_id,
                "score": score,
                "judge_model_id": judge_model.id,
                "evaluation_status": "verified",
            }
        },
    )

    if score < ESCALATION_THRESHOLD:
        logger.warning(
            "Response score below threshold; marking request as escalated",
            extra={
                "context": {
                    "request_id": request_id,
                    "score": score,
                    "threshold": ESCALATION_THRESHOLD,
                    "escalated_model_id": judge_model.id,
                    "cost_delta": reference_cost,
                    "evaluation_status": "escalated",
                }
            },
        )
        mark_escalated(request_id, escalated_model_id=judge_model.id, cost_delta=reference_cost)
        record_classifier_failure(
            prompt=prompt,
            original_tier=original_tier,
            corrected_tier=judge_model.quality_tier.value,
            quality_score=score,
        )
    return True


@dataclass(frozen=True)
class VerificationAccounting:
    ledger: ProviderCallLedger
    accounting_id: UUID
    foreground_attempt_id: UUID
    request_id: str
    trace_id: str
    pricing: PricingConfiguration
    registry: PricingRegistry
    providers: Mapping[str, BaseProvider]


async def verify_accounted_response(
    request_id: int, prompt: str, candidate_output: str, original_tier: int, accounting: VerificationAccounting,
) -> None:
    """Run the existing two-call workflow using normalized, single-attempt adapters."""
    ledger = accounting.ledger
    identity = accounting.accounting_id
    try:
        await run_in_threadpool(ledger.transition_verification, identity, "running")
    except (SQLAlchemyError, LedgerConflict):
        logger.warning("Verification could not claim scheduled accounting")
        return

    success = False
    try:
        model = get_model(JUDGE_MODEL_ID)
        provider = accounting.providers[model.provider]

        async def generate(text: str, purpose: Purpose, predecessor: UUID) -> tuple[ProviderResponse, UUID]:
            request = ProviderRequest(
                model=model.provider_model_name, prompt=text, max_tokens=model.max_output_tokens or 1024,
                request_id=accounting.request_id, trace_id=accounting.trace_id,
            )
            at = datetime.now(UTC)
            pricing_context = accounting.pricing.context_for(model.provider, request.model)
            estimate = estimate_cost(
                model, request, registry=accounting.registry, context=pricing_context, at=at,
            )
            attempt = await prepare_accounted_attempt(
                ledger, identity, purpose=purpose, provider=model.provider, requested_model=request.model,
                registry=accounting.registry, context=pricing_context, estimate=estimate, started_at=at,
                predecessor=predecessor,
                provider_request=request,
            )
            response, settled = await attempt.generate(provider, request)
            if not settled.persisted:
                raise LedgerUnavailableError("Verification evidence could not be committed.")
            if settled.evidence.outcome not in ("completed", "truncated"):
                raise ProviderExecutionError("Verification generation did not return usable text.")
            return response, attempt.id

        reference, reference_id = await generate(prompt, "reference", accounting.foreground_attempt_id)
        judge_prompt = _build_judge_prompt(prompt, candidate_output, reference.content)
        judgment, _ = await generate(judge_prompt, "judge", reference_id)
        usage = reference.usage
        reference_cost = None
        if usage is not None and usage.input_tokens is not None and usage.output_tokens is not None:
            reference_cost = usage.input_tokens * model.cost_per_input_token + usage.output_tokens * model.cost_per_output_token
        success = await run_in_threadpool(
            _apply_score, request_id, prompt, original_tier, model, judgment.content, reference_cost,
        )
    except ApplicationError as exc:
        logger.warning("Accounted verification failed", extra={"error_code": exc.error_code})
    except Exception as exc:
        logger.error("Accounted verification failed", extra={"exception_type": type(exc).__name__})
    finally:
        with CancelScope(shield=True):
            try:
                await run_in_threadpool(ledger.transition_verification, identity, "completed" if success else "failed")
            except (SQLAlchemyError, LedgerConflict):
                logger.error("Verification accounting remains unresolved")
