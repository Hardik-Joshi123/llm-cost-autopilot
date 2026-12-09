import io
import json
from unittest.mock import patch

from llm_cost_router.models.types import ProviderRequestError, Response
from llm_cost_router.observability import setup_logging
from llm_cost_router.settings import Settings
from llm_cost_router.storage.db import get_connection, init_db
from llm_cost_router.storage.failures import load_classifier_failures
from llm_cost_router.storage.request_log import log_request
from llm_cost_router.verification.verifier import verify_response
import pytest

pytestmark = [pytest.mark.unit]


def _fake_response(text: str) -> Response:
    return Response(
        output_text=text,
        model_id="claude-sonnet-5",
        provider="anthropic",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.0001,
        latency_ms=100.0,
    )


def test_verify_response_writes_quality_score() -> None:
    init_db()
    request_id = log_request(
        prompt="What is the capital of France?",
        tier=1,
        model_id="gpt-4o-mini",
        provider="openai",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.000005,
        latency_ms=200.0,
    )

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=[_fake_response("Paris is the capital of France."), _fake_response("5")],
    ):
        verify_response(request_id, "What is the capital of France?", "Paris", 1)

    with get_connection() as conn:
        row = conn.execute(
            "SELECT quality_score FROM request_log WHERE id = ?", (request_id,)
        ).fetchone()

    assert row[0] == 5.0


def test_verify_response_escalates_on_low_score() -> None:
    init_db()
    request_id = log_request(
        prompt="p", tier=1, model_id="gpt-4o-mini", provider="openai"
    )

    reference_response = _fake_response("a much better reference answer")
    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=[reference_response, _fake_response("2")],
    ):
        verify_response(request_id, "p", "a weak candidate answer", 1)

    with get_connection() as conn:
        row = conn.execute(
            "SELECT quality_score, escalated, escalated_model_id, cost_delta "
            "FROM request_log WHERE id = ?",
            (request_id,),
        ).fetchone()

    assert row == (2.0, 1, "claude-sonnet-5", reference_response.cost_usd)

    failures = load_classifier_failures()
    assert failures == [{"prompt": "p", "tier": 3}]


def test_verify_response_no_escalation_on_high_score() -> None:
    init_db()
    request_id = log_request(
        prompt="p", tier=1, model_id="gpt-4o-mini", provider="openai"
    )

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=[_fake_response("a good reference answer"), _fake_response("4")],
    ):
        verify_response(request_id, "p", "a solid candidate answer", 1)

    with get_connection() as conn:
        row = conn.execute(
            "SELECT quality_score, escalated FROM request_log WHERE id = ?",
            (request_id,),
        ).fetchone()

    assert row == (4.0, 0)


def test_verify_response_unparsable_judge_output_leaves_score_null() -> None:
    init_db()
    request_id = log_request(
        prompt="p", tier=1, model_id="gpt-4o-mini", provider="openai"
    )

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=[_fake_response("some reference"), _fake_response("not a score")],
    ):
        verify_response(request_id, "p", "candidate", 1)

    with get_connection() as conn:
        row = conn.execute(
            "SELECT quality_score FROM request_log WHERE id = ?", (request_id,)
        ).fetchone()

    assert row[0] is None


def test_verify_response_provider_error_is_swallowed() -> None:
    init_db()
    request_id = log_request(
        prompt="p", tier=1, model_id="gpt-4o-mini", provider="openai"
    )

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=ProviderRequestError("boom"),
    ):
        verify_response(request_id, "p", "candidate", 1)  # must not raise

    with get_connection() as conn:
        row = conn.execute(
            "SELECT quality_score FROM request_log WHERE id = ?", (request_id,)
        ).fetchone()

    assert row[0] is None


def test_verify_response_never_logs_raw_judge_output_or_sensitive_text() -> None:
    init_db()
    stream = io.StringIO()
    settings = Settings(environment="production", log_level="INFO", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)

    request_id = log_request(
        prompt="Secret user prompt that must not be logged",
        tier=1,
        model_id="gpt-4o-mini",
        provider="openai",
    )

    sensitive_judge_output = "CONFIDENTIAL_JUDGE_OUTPUT_9988: No numeric rating given"

    with patch(
        "llm_cost_router.verification.verifier.send_request",
        side_effect=[
            _fake_response("Reference answer containing sensitive snippet"),
            _fake_response(sensitive_judge_output),
        ],
    ):
        verify_response(request_id, "Secret user prompt that must not be logged", "Candidate answer", 1)

    log_output = stream.getvalue()
    # Ensure sensitive judge output and request payloads are completely absent from logs
    assert sensitive_judge_output not in log_output
    assert "CONFIDENTIAL_JUDGE_OUTPUT_9988" not in log_output
    assert "Secret user prompt" not in log_output
    assert "Candidate answer" not in log_output
    assert "raw_judge_output" not in log_output

    # Parse JSON log and verify safe diagnostic metadata
    log_record = json.loads(log_output.strip().splitlines()[-1])
    assert log_record["level"] == "WARNING"
    assert log_record["logger"] == "llm_cost_router.verification.verifier"
    assert "valid rating score" in log_record["message"]
    ctx = log_record["context"]
    assert ctx["request_id"] == request_id
    assert ctx["judge_model_id"] == "claude-sonnet-5"
    assert ctx["parsing_failure_reason"] == "No score digit (1-5) found in output"
    assert ctx["output_length"] == len(sensitive_judge_output)
    assert ctx["evaluation_status"] == "unparsable_rating"

