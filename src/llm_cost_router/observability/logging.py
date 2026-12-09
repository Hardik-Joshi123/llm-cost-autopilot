"""Structured logging subsystem for LLM Cost Autopilot.

Provides centralized configuration, machine-readable JSON formatting for production,
human-readable formatting for development, and automated sensitive data redaction.
"""

from datetime import datetime, timezone
import json
import logging
import re
import sys
import traceback
from typing import Any, TextIO

from llm_cost_router.core.request_context import current_request
from llm_cost_router.settings import Settings, get_settings

# Standard regex patterns for API keys, tokens, and authorization headers
_REDACTION_PATTERNS = [
    re.compile(r"llm22_[0-9a-f]{32}_[A-Za-z0-9_-]{43}", re.ASCII),
    re.compile(r"(?i)((?:redis|rediss|postgresql(?:\+[a-z0-9]+)?|postgres|amqps?)://)[^\s/@]*@"),
    # OpenAI API Key: sk-... or sk-proj-...
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    # Anthropic API Key: sk-ant-...
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    # Google GenAI / Gemini Key: AIza...
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    # Authorization header / Bearer token
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*"),
    # Generic key-value secret patterns (e.g. api_key="...", password="...")
    re.compile(
        r"(?i)(authorization|api[-_]?key|secret|password|token)\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{8,})['\"]?"
    ),
]

_REDACTION_PLACEHOLDER = "[REDACTED]"

# Standard attributes present on logging.LogRecord that should not be dumped into extra context
_STANDARD_RECORD_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
    "asctime",
}


def redact_sensitive_text(text: str, custom_secrets: set[str] | None = None) -> str:
    """Scrub known API key patterns, authorization tokens, and configured secrets from text."""
    if not text:
        return text

    # Redact dynamic custom secrets from settings first
    if custom_secrets:
        for secret in custom_secrets:
            if secret and len(secret) >= 4:
                text = text.replace(secret, _REDACTION_PLACEHOLDER)

    # Redact pattern-matched credentials
    for pattern in _REDACTION_PATTERNS:
        if pattern.groups == 2:
            # Key-value pattern: preserve key name, redact value
            text = pattern.sub(r"\1: " + _REDACTION_PLACEHOLDER, text)
        else:
            text = pattern.sub(_REDACTION_PLACEHOLDER, text)

    return text


def redact_sensitive_object(obj: Any, custom_secrets: set[str] | None = None) -> Any:
    """Recursively scrub secrets from strings, dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_sensitive_text(obj, custom_secrets)
    if isinstance(obj, dict):
        return {k: redact_sensitive_object(v, custom_secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_sensitive_object(item, custom_secrets) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_sensitive_object(item, custom_secrets) for item in obj)
    return obj


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts sensitive credentials and tokens from log records."""

    def __init__(self, custom_secrets: set[str] | None = None) -> None:
        super().__init__()
        self.custom_secrets = custom_secrets or set()

    def filter(self, record: logging.LogRecord) -> bool:
        request = current_request.get()
        if request is not None:
            context = getattr(record, "context", None)
            scoped = dict(context) if isinstance(context, dict) else {}
            scoped.update(request_id=request.request_id, trace_id=request.trace_id)
            record.context = scoped
            record.__dict__.pop("request_id", None)
            record.__dict__.pop("trace_id", None)
        # Redact main message string
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg, self.custom_secrets)

        # Redact positional/keyword args if present
        if record.args:
            record.args = redact_sensitive_object(record.args, self.custom_secrets)

        # Redact custom extra attributes attached to record
        for key in list(record.__dict__.keys()):
            if key not in _STANDARD_RECORD_ATTRS:
                record.__dict__[key] = redact_sensitive_object(record.__dict__[key], self.custom_secrets)

        return True


class StructuredJsonFormatter(logging.Formatter):
    """Machine-readable JSON log formatter for production environments."""

    def __init__(
        self,
        app_name: str = "llm-cost-autopilot",
        environment: str = "production",
        custom_secrets: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.app_name = app_name
        self.environment = environment
        self.custom_secrets = custom_secrets or set()

    def format(self, record: logging.LogRecord) -> str:
        created_dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        timestamp_str = created_dt.isoformat().replace("+00:00", "Z")

        log_data: dict[str, Any] = {
            "timestamp": timestamp_str,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "app": self.app_name,
            "environment": self.environment,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process_id": record.process,
            "thread_name": record.threadName,
        }

        # Structured exception reporting
        if record.exc_info:
            exc_type, exc_val, _ = record.exc_info
            log_data["exception"] = {
                "type": exc_type.__name__ if exc_type else "Exception",
                "message": redact_sensitive_text(str(exc_val), self.custom_secrets),
                "stacktrace": redact_sensitive_text(
                    "".join(traceback.format_exception(*record.exc_info)),
                    self.custom_secrets,
                ),
            }
        elif record.exc_text:
            log_data["exception"] = {
                "message": redact_sensitive_text(record.exc_text, self.custom_secrets),
            }

        # Structured context extras
        extra_fields: dict[str, Any] = {}
        for key, val in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and key != "context":
                try:
                    json.dumps(val)
                    extra_fields[key] = val
                except (TypeError, OverflowError):
                    extra_fields[key] = str(val)

        if "context" in record.__dict__ and isinstance(record.__dict__["context"], dict):
            extra_fields.update(record.__dict__["context"])

        if extra_fields:
            log_data["context"] = extra_fields

        return json.dumps(log_data, ensure_ascii=False)


class DevelopmentConsoleFormatter(logging.Formatter):
    """Human-readable console log formatter for development and testing environments."""

    def __init__(
        self,
        app_name: str = "llm-cost-autopilot",
        custom_secrets: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.app_name = app_name
        self.custom_secrets = custom_secrets or set()

    def format(self, record: logging.LogRecord) -> str:
        created_dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        time_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")

        # Collect extra contextual attributes
        extras = []
        for key, val in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and key != "context":
                extras.append(f"{key}={val}")
        if "context" in record.__dict__ and isinstance(record.__dict__["context"], dict):
            for k, v in record.__dict__["context"].items():
                extras.append(f"{k}={v}")

        context_str = f" [{', '.join(extras)}]" if extras else ""

        formatted = (
            f"[{time_str} UTC] [{record.levelname:<7}] [{record.name}] "
            f"{record.getMessage()}{context_str}"
        )

        if record.exc_info:
            formatted += "\n" + redact_sensitive_text(
                "".join(traceback.format_exception(*record.exc_info)).strip(),
                self.custom_secrets,
            )

        return formatted


def setup_logging(
    settings: Settings | None = None,
    force_json: bool | None = None,
    stream: TextIO | None = None,
    log_level: str | None = None,
) -> logging.Logger:
    """Configure centralized structured logging for the application.

    Idempotent: clears existing handlers on the target logger hierarchy before attaching
    the new configured handler to prevent duplicate log emissions.
    """
    cfg = settings or get_settings()
    level_name = (log_level or cfg.log_level).upper()
    level = getattr(logging, level_name, logging.INFO)

    use_json = force_json if force_json is not None else (cfg.is_production or cfg.environment == "staging")

    # Dynamic secrets extracted from settings for redaction
    custom_secrets: set[str] = set()
    from llm_cost_router.auth.secrets import SECRET_FIELDS, load_keyring

    for key_attr in SECRET_FIELDS:
        val = cfg.get_secret_value(key_attr)
        if val:
            custom_secrets.add(val)
    for path in (cfg.replay_keyring_file, cfg.background_keyring_file):
        try:
            ring = load_keyring(path)
        except ValueError:
            # Startup handles invalid configuration using a controlled error.
            continue
        if ring is not None:
            custom_secrets.update(key.get_secret_value() for key in ring.keys.values())

    formatter: logging.Formatter
    if use_json:
        formatter = StructuredJsonFormatter(
            app_name=cfg.app_name,
            environment=cfg.environment,
            custom_secrets=custom_secrets,
        )
    else:
        formatter = DevelopmentConsoleFormatter(
            app_name=cfg.app_name,
            custom_secrets=custom_secrets,
        )

    redaction_filter = SensitiveDataFilter(custom_secrets=custom_secrets)

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(redaction_filter)

    app_logger = logging.getLogger("llm_cost_router")

    # Clear previous handlers to avoid duplicates on re-initialization
    for h in list(app_logger.handlers):
        app_logger.removeHandler(h)

    app_logger.addHandler(handler)
    app_logger.setLevel(level)
    app_logger.propagate = False

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger instance scoped under the llm_cost_router namespace."""
    if not name.startswith("llm_cost_router"):
        name = f"llm_cost_router.{name}"
    return logging.getLogger(name)
