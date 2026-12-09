"""Tests for structured logging system (T011)."""

import io
import json
import logging
import pytest
from llm_cost_router.observability import (
    DevelopmentConsoleFormatter,
    StructuredJsonFormatter,
    get_logger,
    redact_sensitive_object,
    setup_logging,
)
from llm_cost_router.settings import Settings

pytestmark = [pytest.mark.unit]


def test_get_logger_namespacing() -> None:
    """Verify that get_logger properly prefixes names under llm_cost_router."""
    log1 = get_logger("api.routes")
    assert log1.name == "llm_cost_router.api.routes"

    log2 = get_logger("llm_cost_router.storage")
    assert log2.name == "llm_cost_router.storage"


def test_setup_logging_idempotence() -> None:
    """Repeated calls to setup_logging should not accumulate duplicate handlers."""
    stream1 = io.StringIO()
    setup_logging(force_json=True, stream=stream1)

    app_logger = logging.getLogger("llm_cost_router")
    assert len(app_logger.handlers) == 1

    stream2 = io.StringIO()
    setup_logging(force_json=True, stream=stream2)
    assert len(app_logger.handlers) == 1


def test_json_formatter_fields_and_validity() -> None:
    """Verify JSON formatter outputs parseable JSON containing all required core fields."""
    stream = io.StringIO()
    settings = Settings(
        app_name="llm-cost-autopilot-test",
        environment="production",
        log_level="DEBUG",
        postgres_password="test_production_pw",
    )
    setup_logging(settings=settings, force_json=True, stream=stream)
    logger = get_logger("test.json")

    logger.info("Test routing event", extra={"context": {"model": "gpt-4o", "cost": 0.005}})

    output = stream.getvalue().strip()
    assert output, "Output should not be empty"

    data = json.loads(output)
    assert data["app"] == "llm-cost-autopilot-test"
    assert data["environment"] == "production"
    assert data["level"] == "INFO"
    assert data["logger"] == "llm_cost_router.test.json"
    assert data["message"] == "Test routing event"
    assert data["timestamp"].endswith("Z")
    assert "module" in data
    assert "function" in data
    assert "line" in data
    assert "process_id" in data
    assert "thread_name" in data
    assert data["context"]["model"] == "gpt-4o"
    assert data["context"]["cost"] == 0.005


def test_console_formatter_output() -> None:
    """Verify human-readable console formatter produces legible output with extras."""
    stream = io.StringIO()
    settings = Settings(
        app_name="llm-cost-autopilot-test",
        environment="development",
        log_level="INFO",
    )
    setup_logging(settings=settings, force_json=False, stream=stream)
    logger = get_logger("test.console")

    logger.info("Server started", extra={"port": 8000, "host": "127.0.0.1"})

    output = stream.getvalue()
    assert "[INFO   ]" in output
    assert "[llm_cost_router.test.console]" in output
    assert "Server started" in output
    assert "port=8000" in output
    assert "host=127.0.0.1" in output


def test_log_level_filtering() -> None:
    """Verify that records below the configured log level are not emitted."""
    stream = io.StringIO()
    settings = Settings(log_level="WARNING")
    setup_logging(settings=settings, force_json=True, stream=stream)
    logger = get_logger("test.level")

    logger.debug("Debug message")
    logger.info("Info message")
    assert stream.getvalue() == ""

    logger.warning("Warning message")
    assert "Warning message" in stream.getvalue()


def test_sensitive_data_redaction_patterns() -> None:
    """Verify redaction of OpenAI, Anthropic, Gemini keys, and Bearer tokens."""
    stream = io.StringIO()
    settings = Settings(log_level="INFO")
    setup_logging(settings=settings, force_json=True, stream=stream)
    logger = get_logger("test.redaction")

    openai_key = "sk-123456789012345678901234567890"
    anthropic_key = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456789"
    gemini_key = "AIzaSyD-1234567890abcdefghijklmnopqrstuv"
    bearer_token = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.token"

    logger.info(
        "Sending request with openai=%s, anthropic=%s, gemini=%s and auth=%s",
        openai_key,
        anthropic_key,
        gemini_key,
        bearer_token,
    )

    output = stream.getvalue()
    assert openai_key not in output
    assert anthropic_key not in output
    assert gemini_key not in output
    assert bearer_token not in output
    assert "[REDACTED]" in output


def test_sensitive_data_in_context_and_nested_structures() -> None:
    """Verify redaction works on extra context dictionaries and nested structures."""
    stream = io.StringIO()
    setup_logging(force_json=True, stream=stream)
    logger = get_logger("test.nested")

    secret_key = "sk-proj-supersecretkey123456789012345"
    logger.info(
        "Request logged",
        extra={
            "context": {
                "headers": {"Authorization": f"Bearer {secret_key}"},
                "nested_list": [secret_key, "safe_val"],
            }
        },
    )

    output = stream.getvalue()
    assert secret_key not in output
    data = json.loads(output)
    assert "[REDACTED]" in data["context"]["headers"]["Authorization"]
    assert data["context"]["nested_list"][0] == "[REDACTED]"
    assert data["context"]["nested_list"][1] == "safe_val"


def test_custom_secret_redaction() -> None:
    """Verify dynamic custom secrets from settings are redacted even without standard prefix."""
    stream = io.StringIO()
    custom_secret = "my-custom-private-token-998877"
    settings = Settings(openai_api_key=custom_secret)
    setup_logging(settings=settings, force_json=True, stream=stream)
    logger = get_logger("test.custom_secret")

    logger.info("Connecting using custom secret: %s", custom_secret)

    output = stream.getvalue()
    assert custom_secret not in output
    assert "[REDACTED]" in output


def test_exception_logging_and_stacktrace_scrubbing() -> None:
    """Verify exceptions are captured with structured data and stack traces are scrubbed."""
    stream = io.StringIO()
    leak_key = "sk-11112222333344445555666677778888"
    setup_logging(force_json=True, stream=stream)
    logger = get_logger("test.exception")

    try:
        raise ValueError(f"Connection failed for key {leak_key}")
    except ValueError:
        logger.exception("An unhandled error occurred")

    output = stream.getvalue()
    assert leak_key not in output
    data = json.loads(output)
    assert "exception" in data
    assert data["exception"]["type"] == "ValueError"
    assert leak_key not in data["exception"]["message"]
    assert "[REDACTED]" in data["exception"]["message"]
    assert leak_key not in data["exception"]["stacktrace"]
    assert "[REDACTED]" in data["exception"]["stacktrace"]


def test_redact_sensitive_object_primitives() -> None:
    """Verify redact_sensitive_object handles non-string primitives without error."""
    assert redact_sensitive_object(123) == 123
    assert redact_sensitive_object(None) is None
    assert redact_sensitive_object(True) is True
    assert redact_sensitive_object(3.14) == 3.14


def test_environment_consistency_and_formatter_selection() -> None:
    """Verify that all four T010 supported environments configure appropriate formatters."""
    import pydantic

    # 1. Production defaults to StructuredJsonFormatter
    stream_prod = io.StringIO()
    cfg_prod = Settings(environment="production", postgres_password="test_production_pw")
    setup_logging(settings=cfg_prod, stream=stream_prod)
    app_logger = logging.getLogger("llm_cost_router")
    assert isinstance(app_logger.handlers[0].formatter, StructuredJsonFormatter)

    # 2. Staging defaults to StructuredJsonFormatter
    stream_staging = io.StringIO()
    cfg_staging = Settings(environment="staging")
    setup_logging(settings=cfg_staging, stream=stream_staging)
    assert isinstance(app_logger.handlers[0].formatter, StructuredJsonFormatter)

    # 3. Development defaults to DevelopmentConsoleFormatter
    stream_dev = io.StringIO()
    cfg_dev = Settings(environment="development")
    setup_logging(settings=cfg_dev, stream=stream_dev)
    assert isinstance(app_logger.handlers[0].formatter, DevelopmentConsoleFormatter)

    # 4. Testing defaults to DevelopmentConsoleFormatter
    stream_testing = io.StringIO()
    cfg_testing = Settings(environment="testing")
    setup_logging(settings=cfg_testing, stream=stream_testing)
    assert isinstance(app_logger.handlers[0].formatter, DevelopmentConsoleFormatter)

    # 5. Overriding with force_json=True uses StructuredJsonFormatter even in testing
    setup_logging(settings=cfg_testing, force_json=True, stream=stream_testing)
    assert isinstance(app_logger.handlers[0].formatter, StructuredJsonFormatter)

    # 6. Verify that an unsupported environment name like "test" is rejected by Settings
    with pytest.raises(pydantic.ValidationError) as exc_info:
        Settings(environment="test")  # type: ignore[arg-type]
    assert "Input should be 'development', 'testing', 'staging' or 'production'" in str(exc_info.value)


def test_safe_diagnostic_metadata_logging() -> None:
    """Verify that only safe diagnostic metadata is logged and raw response text is excluded."""
    stream = io.StringIO()
    settings = Settings(environment="production", postgres_password="test_production_pw")
    setup_logging(settings=settings, force_json=True, stream=stream)
    logger = get_logger("verification.verifier")

    # Simulate logging failure diagnostic metadata without raw output
    logger.warning(
        "Judge response did not contain a valid rating score",
        extra={
            "context": {
                "request_id": 42,
                "judge_model_id": "claude-sonnet-5",
                "parsing_failure_reason": "No score digit (1-5) found in output",
                "output_length": 158,
                "evaluation_status": "unparsable_rating",
            }
        },
    )

    output = stream.getvalue().strip()
    data = json.loads(output)

    assert data["level"] == "WARNING"
    assert data["context"]["request_id"] == 42
    assert data["context"]["judge_model_id"] == "claude-sonnet-5"
    assert data["context"]["parsing_failure_reason"] == "No score digit (1-5) found in output"
    assert data["context"]["output_length"] == 158
    assert data["context"]["evaluation_status"] == "unparsable_rating"
    assert "raw_judge_output" not in data["context"]
    assert "raw_judge_output" not in output

