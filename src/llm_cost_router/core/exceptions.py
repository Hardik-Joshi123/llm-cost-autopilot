"""Centralized application exception hierarchy for LLM Cost Autopilot.

Establishes a unified base exception (ApplicationError) and domain-specific
exceptions mapping to HTTP status codes, machine-readable error codes, and RFC 7807
Problem Details. Internal diagnostic messages are strictly segregated from safe
client-facing response details.
"""

import re
from typing import Any

_ERROR_CODE_RE = re.compile(r"^[A-Z0-9_]{3,64}$")


class ApplicationError(Exception):
    """Base exception for all domain and application errors in LLM Cost Autopilot."""

    http_status: int = 500
    error_code: str = "APPLICATION_ERROR"
    title: str = "Internal Application Error"
    default_client_detail: str = "An internal application error occurred."

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        http_status: int | None = None,
        title: str | None = None,
        safe_detail: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        # Retain safe_detail on the instance for interface backward compatibility,
        # but do not expose arbitrary caller-supplied strings to clients.
        self.safe_detail = safe_detail

        if http_status is not None:
            if not isinstance(http_status, int) or http_status < 400 or http_status > 599:
                raise ValueError(
                    "Invalid HTTP status code for ApplicationError. "
                    "Must be an integer between 400 and 599."
                )
            self.http_status = http_status

        if error_code is not None:
            if not isinstance(error_code, str) or not _ERROR_CODE_RE.match(error_code.strip()):
                raise ValueError(
                    "Invalid error_code for ApplicationError. "
                    "Must be an uppercase alphanumeric string with underscores (3-64 characters)."
                )
            self.error_code = error_code.strip()

        if title is not None:
            if (
                not isinstance(title, str)
                or not title.strip()
                or len(title.strip()) > 100
                or any(c in title for c in ("\r", "\n", "\0", "\t"))
            ):
                raise ValueError(
                    "Invalid title for ApplicationError. "
                    "Must be a non-empty string up to 100 characters without control characters."
                )
            self.title = title.strip()

        self.context: dict[str, Any] = context or {}
        self.logged: bool = False

    @property
    def client_detail(self) -> str:
        """Return safe message suitable for public API responses.

        Safe by construction: client-facing messages always originate from predefined,
        controlled messages mapped to the exception class or error code. Arbitrary
        caller-supplied strings are never exposed to clients.
        """
        return getattr(self, "default_client_detail", "An internal application error occurred.")

    def to_problem_details(self, instance: str = "") -> dict[str, Any]:
        """Convert this exception to an RFC 7807 Problem Details representation."""
        type_uri = f"https://llm-cost-autopilot/errors/{self.error_code.lower().replace('_', '-')}"
        return {
            "type": type_uri,
            "title": self.title,
            "status": self.http_status,
            "detail": self.client_detail,
            "instance": instance,
            "error_code": self.error_code,
        }


# --- Configuration Exceptions ---


class QualityRequirementsUnsatisfied(ApplicationError):
    http_status = 502
    error_code = "QUALITY_REQUIREMENTS_UNSATISFIED"
    title = "Quality Requirements Unsatisfied"
    default_client_detail = "The configured quality requirements could not be satisfied."


class QualityAuditUnavailable(ApplicationError):
    http_status = 503
    error_code = "QUALITY_AUDIT_UNAVAILABLE"
    title = "Quality Audit Unavailable"
    default_client_detail = "The required quality evidence could not be recorded."


class QualityStreamingUnsupported(ApplicationError):
    http_status = 400
    error_code = "QUALITY_STREAMING_UNSUPPORTED"
    title = "Streaming Unavailable Under the Quality Policy"
    default_client_detail = "This quality policy requires a JSON completion."


class ConfigurationError(ApplicationError):
    """Raised when application configuration or settings are invalid."""

    http_status = 500
    error_code = "CONFIGURATION_ERROR"
    title = "Configuration Error"
    default_client_detail = "A server configuration error occurred."


# --- Validation Exceptions ---


class ValidationAppError(ApplicationError):
    """Raised when application-level validation fails."""

    http_status = 422
    error_code = "VALIDATION_ERROR"
    title = "Validation Error"
    default_client_detail = "Request validation failed."


# --- Resource Exceptions ---


class ResourceNotFoundError(ApplicationError):
    """Raised when a requested resource is not found."""

    http_status = 404
    error_code = "RESOURCE_NOT_FOUND"
    title = "Resource Not Found"
    default_client_detail = "The requested resource was not found."


class ModelNotFoundError(ResourceNotFoundError, KeyError):
    """Raised when a requested model ID is not present in the model registry."""

    http_status = 404
    error_code = "MODEL_NOT_FOUND"
    title = "Model Not Found"
    default_client_detail = "The requested model was not found."


# --- Routing Exceptions ---


class RoutingError(ApplicationError):
    """Base exception for prompt routing and model selection failures."""

    http_status = 500
    error_code = "ROUTING_ERROR"
    title = "Routing Error"
    default_client_detail = "A routing error occurred."


class InvalidRoutingConfigError(RoutingError, ValueError):
    """Raised when routing configuration contains invalid tier keys or unknown models."""

    http_status = 422
    error_code = "INVALID_ROUTING_CONFIG"
    title = "Invalid Routing Configuration"
    default_client_detail = "The routing configuration is invalid."


class ModelUnavailableError(RoutingError):
    """Raised when a routed model is temporarily unavailable or out of capacity."""

    http_status = 503
    error_code = "MODEL_UNAVAILABLE"
    title = "Model Unavailable"
    default_client_detail = "The requested model is temporarily unavailable."


class NoViableRouteError(RoutingError):
    """Raised when no viable model route satisfies the request constraints."""

    http_status = 500
    error_code = "NO_VIABLE_ROUTE"
    title = "No Viable Route"
    default_client_detail = "No viable model route satisfies the request constraints."


# --- Provider Exceptions ---


class ProviderError(ApplicationError):
    """Base exception for upstream LLM provider communication errors."""

    http_status = 502
    error_code = "PROVIDER_ERROR"
    title = "Provider Error"
    default_client_detail = "An upstream model provider error occurred."

    def __init__(
        self, message: str, *, upstream_status: int | None = None, transport_failure: bool = False,
        retry_after: float | None = None, **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.upstream_status = upstream_status
        self.transport_failure = transport_failure
        self.retry_after = retry_after


class ProviderRequestError(ProviderError):
    """Raised when a provider adapter fails to complete a request."""

    http_status = 502
    error_code = "PROVIDER_REQUEST_FAILED"
    title = "Provider Request Failed"
    default_client_detail = "Upstream model provider request failed."


class UnsupportedProviderError(ProviderError):
    """Raised when no adapter is registered for a ModelConfig's provider."""

    http_status = 502
    error_code = "UNSUPPORTED_PROVIDER"
    title = "Unsupported Provider"
    default_client_detail = "The requested model provider is not supported."


class ProviderAuthenticationError(ProviderError):
    """Raised when authentication with an upstream LLM provider fails."""

    http_status = 502
    error_code = "PROVIDER_AUTHENTICATION_ERROR"
    title = "Provider Authentication Error"
    default_client_detail = "Upstream model provider authentication failed."


class ProviderRateLimitError(ProviderError):
    """Raised when an upstream LLM provider rate limit is exceeded."""

    http_status = 429
    error_code = "PROVIDER_RATE_LIMIT_EXCEEDED"
    title = "Provider Rate Limit Exceeded"
    default_client_detail = "Upstream model provider rate limit exceeded."


class ProviderTimeoutError(ProviderError):
    """Raised when an upstream LLM provider request times out."""

    http_status = 504
    error_code = "PROVIDER_TIMEOUT"
    title = "Provider Timeout"
    default_client_detail = "Upstream model provider request timed out."


class ExecutionDeadlineExceeded(ProviderTimeoutError):
    error_code = "EXECUTION_DEADLINE_EXCEEDED"
    default_client_detail = "The model execution deadline expired."

    def __init__(self, boundary: str) -> None:
        super().__init__("The execution allowance has expired.")
        self.boundary = boundary


class ProviderUnavailableError(ProviderError):
    """Raised when an upstream LLM provider is service-unavailable or down."""

    http_status = 503
    error_code = "PROVIDER_UNAVAILABLE"
    title = "Provider Unavailable"
    default_client_detail = "Upstream model provider is temporarily unavailable."


class CircuitOpenError(ProviderUnavailableError):
    error_code = "PROVIDER_CIRCUIT_OPEN"
    default_client_detail = "The selected model is temporarily unavailable."


class ReliabilityStateUnavailable(ProviderUnavailableError):
    error_code = "RELIABILITY_STATE_UNAVAILABLE"
    default_client_detail = "Provider admission is temporarily unavailable."


class ProviderInvalidRequestError(ProviderError):
    """Raised when an upstream LLM provider rejects a request as malformed or invalid."""

    http_status = 400
    error_code = "PROVIDER_INVALID_REQUEST"
    title = "Provider Invalid Request"
    default_client_detail = "Invalid request sent to model provider."


class UnsupportedCapabilityError(ProviderError):
    """Raised when a requested capability or parameter is unsupported by a provider."""

    http_status = 400
    error_code = "UNSUPPORTED_CAPABILITY"
    title = "Unsupported Capability"
    default_client_detail = "The requested model capability is not supported by the provider."


class ProviderExecutionError(ProviderError):
    """Raised when an upstream LLM provider encounters an internal execution error."""

    http_status = 502
    error_code = "PROVIDER_EXECUTION_ERROR"
    title = "Provider Execution Error"
    default_client_detail = "Upstream model provider encountered an internal execution error."


class IncompleteProviderStreamError(ProviderExecutionError):
    """The provider stream ended without a recognized terminal response."""


# --- Storage Exceptions ---


class StorageError(ApplicationError):
    """Base exception for database and persistence operations."""

    http_status = 500
    error_code = "STORAGE_ERROR"
    title = "Storage Error"
    default_client_detail = "A persistent storage error occurred."


class DatabaseConnectionError(StorageError):
    """Raised when connection to persistent storage cannot be established."""

    http_status = 500
    error_code = "DATABASE_CONNECTION_ERROR"
    title = "Database Connection Error"
    default_client_detail = "Database connection failed."


class LedgerUnavailableError(StorageError):
    """Strict accounting could not authorize a potentially billable invocation."""

    http_status = 503
    error_code = "ACCOUNTING_UNAVAILABLE"
    title = "Accounting Unavailable"
    default_client_detail = "Provider execution is unavailable while accounting storage is unavailable."


class DatabaseQueryError(StorageError):
    """Raised when a persistence query fails."""

    http_status = 500
    error_code = "DATABASE_QUERY_ERROR"
    title = "Database Query Error"
    default_client_detail = "A database error occurred."
