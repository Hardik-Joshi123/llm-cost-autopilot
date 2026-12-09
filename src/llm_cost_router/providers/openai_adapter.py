"""OpenAI provider adapter conforming to the unified BaseProvider contract.

Implements asynchronous completions via AsyncOpenAI, safe parameter translation,
token usage extraction, capability enforcement, and standardized error mapping.
"""

import asyncio
from collections.abc import AsyncGenerator
import time
from typing import Any

import openai
from openai import AsyncOpenAI

from llm_cost_router import settings
from llm_cost_router.core.exceptions import (
    ProviderError,
    ProviderAuthenticationError,
    ProviderExecutionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedCapabilityError,
)
from llm_cost_router.observability import get_logger, redact_sensitive_text
from llm_cost_router.providers.interface import (
    BaseProvider,
    ProviderCapability,
    ProviderName,
    ProviderRequest,
    ProviderResponse,
    ProviderResponseChunk,
    TokenUsage,
)
from llm_cost_router.providers.normalization import normalize_response
from llm_cost_router.providers.streaming import StreamState, close_on_exit
from llm_cost_router.providers.usage import normalize_usage
from llm_cost_router.reliability.retry import parse_retry_after

logger = get_logger("providers.openai")

# Explicit set of adapter-controlled / reserved parameter names.
# Callers cannot override, duplicate, or silently replace these via extra_params.
OPENAI_RESERVED_PARAMS: frozenset[str] = frozenset({
    "model",
    "messages",
    "timeout",
    "stream",
    "stream_options",
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "stop",
})


class OpenAIAdapter(BaseProvider):
    """Asynchronous OpenAI provider adapter conforming to BaseProvider."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        organization: str | None = None,
        default_timeout: float = 30.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        self._api_key = api_key if api_key is not None else settings.OPENAI_API_KEY
        self._base_url = base_url
        self._organization = organization
        self._injected_client = client
        self._client: AsyncOpenAI | None = client

    @property
    def provider_name(self) -> str:
        """Return the canonical provider identifier for OpenAI."""
        return ProviderName.OPENAI.value

    @property
    def supports_accounted_retry(self) -> bool:
        return self._injected_client is None

    def get_capabilities(self) -> set[ProviderCapability]:
        """Return capabilities supported by the OpenAI adapter."""
        return {
            ProviderCapability.CHAT,
            ProviderCapability.COMPLETION,
            ProviderCapability.STREAMING,
            ProviderCapability.SYSTEM_INSTRUCTION,
            ProviderCapability.TEMPERATURE,
            ProviderCapability.MAX_TOKENS,
            ProviderCapability.STOP_SEQUENCES,
            ProviderCapability.JSON_MODE,
            ProviderCapability.TOOLS,
            ProviderCapability.VISION,
        }

    def _get_client(self) -> AsyncOpenAI:
        """Return or lazily construct the AsyncOpenAI SDK client.

        Avoids opening network connections or initializing HTTP sockets at import time.
        Disables silent SDK-internal retries (max_retries=0) to guarantee that every
        gateway attempt corresponds to exactly one upstream provider request.
        """
        if self._client is None:
            if not self._api_key:
                raise ProviderAuthenticationError(
                    "OpenAI API key is missing. Set OPENAI_API_KEY in the environment or settings.",
                    context={"provider": self.provider_name},
                )
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                organization=self._organization,
                max_retries=0,
                timeout=self.default_timeout,
                http_client=openai.DefaultAsyncHttpxClient(follow_redirects=False),
            )
        return self._client

    def _translate_request(self, request: ProviderRequest) -> dict[str, Any]:
        """Translate a provider-neutral ProviderRequest into OpenAI SDK keyword arguments."""
        # 1. Capability pre-validation
        self.validate_request(request)

        # 2. Guard against reserved / adapter-controlled parameters in extra_params
        if request.extra_params:
            for k, v in request.extra_params.items():
                k_lower = k.lower()
                # Streaming is controlled by the dedicated adapter method.
                if k_lower == "stream" and bool(v):
                    raise UnsupportedCapabilityError(
                        "Use the dedicated streaming method instead of extra_params.",
                        context={
                            "provider": self.provider_name,
                            "model": request.model,
                            "rejected_param": k,
                        },
                    )
                if k_lower in OPENAI_RESERVED_PARAMS:
                    raise ProviderInvalidRequestError(
                        f"Parameter '{k}' in extra_params is adapter-controlled and cannot be overridden. "
                        "Use standard ProviderRequest fields instead.",
                        http_status=400,
                        context={
                            "provider": self.provider_name,
                            "model": request.model,
                            "rejected_param": k,
                        },
                    )

        # Detect reasoning models (o1, o3 families) which differ in parameter contracts
        is_reasoning_model = request.model.lower().startswith(("o1", "o3"))

        # 3. Build messages list preserving roles and system instructions
        messages: list[dict[str, Any]] = []

        if request.system_instruction:
            # Reasoning models use developer role instead of system role
            system_role = "developer" if is_reasoning_model else "system"
            messages.append({"role": system_role, "content": request.system_instruction})

        for msg in request.get_effective_messages():
            msg_dict: dict[str, Any] = {
                "role": msg.role.value,
                "content": msg.content,
            }
            if msg.name:
                msg_dict["name"] = msg.name
            messages.append(msg_dict)

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
        }

        # 4. Handle token limits (reasoning models require max_completion_tokens)
        if request.max_tokens is not None:
            if is_reasoning_model:
                kwargs["max_completion_tokens"] = request.max_tokens
            else:
                kwargs["max_tokens"] = request.max_tokens

        # 5. Handle temperature (reasoning models disallow custom temperature != 1.0)
        if request.temperature is not None:
            if is_reasoning_model and request.temperature != 1.0:
                raise UnsupportedCapabilityError(
                    f"OpenAI reasoning model '{request.model}' does not support temperature customization. "
                    f"Requested temperature={request.temperature}, only default 1.0 is supported.",
                    context={
                        "provider": self.provider_name,
                        "model": request.model,
                        "temperature": request.temperature,
                    },
                )
            kwargs["temperature"] = request.temperature

        # 6. Stop sequences
        if request.stop_sequences:
            kwargs["stop"] = request.stop_sequences

        # 7. Merge legitimate supported extra parameters (e.g. top_p, seed, response_format, tools)
        if request.extra_params:
            for k, v in request.extra_params.items():
                kwargs[k] = v

        return kwargs

    def _normalize_response(
        self,
        raw_resp: Any,
        request: ProviderRequest,
        latency_ms: float,
    ) -> ProviderResponse:
        """Convert a raw OpenAI ChatCompletion response into the unified ProviderResponse contract."""
        choices = getattr(raw_resp, "choices", None) or []
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        finish_reason = getattr(choice, "finish_reason", None)
        non_text = any(getattr(message, field, None) for field in ("tool_calls", "function_call", "audio"))

        # Extract usage information without inventing missing token counts
        usage = self._extract_usage(getattr(raw_resp, "usage", None), self._served_tier(raw_resp))

        metadata: dict[str, Any] = {}
        resp_id = getattr(raw_resp, "id", None)
        if isinstance(resp_id, str) and resp_id:
            metadata["id"] = resp_id
        sys_fp = getattr(raw_resp, "system_fingerprint", None)
        if isinstance(sys_fp, str) and sys_fp:
            metadata["system_fingerprint"] = sys_fp

        return normalize_response(
            provider=self.provider_name,
            request=request,
            model=getattr(raw_resp, "model", None),
            content=content if isinstance(content, str) else "",
            finish_reason=finish_reason,
            blocked=bool(getattr(message, "refusal", None)),
            has_candidate=choice is not None,
            unfinished=choice is not None and message is None,
            non_text=non_text or (content is not None and not isinstance(content, str)),
            usage=usage,
            latency_ms=latency_ms,
            metadata=metadata,
            raw_response=raw_resp,
        )

    @staticmethod
    def _served_tier(response: Any) -> str | None:
        tier = getattr(response, "service_tier", None)
        if not isinstance(tier, str):
            return None
        return tier if tier in {"auto", "default", "flex", "scale", "priority", "fast"} else "unknown"

    @staticmethod
    def _extract_usage(raw_usage: Any, service_tier: str | None = None) -> TokenUsage | None:
        if raw_usage is None:
            return None
        usage_dict = (
            raw_usage.model_dump(mode="json")
            if hasattr(raw_usage, "model_dump")
            else dict(getattr(raw_usage, "__dict__", {}))
        )
        if service_tier is not None:
            usage_dict["openai_service_tier"] = service_tier
        return normalize_usage(
            "openai", input_tokens=getattr(raw_usage, "prompt_tokens", None),
            output_tokens=getattr(raw_usage, "completion_tokens", None),
            reported_total=getattr(raw_usage, "total_tokens", None), raw_usage=usage_dict,
        )

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[ProviderResponseChunk, None]:
        kwargs = self._translate_request(request)
        if any(key.lower() == "extra_body" for key in request.extra_params):
            raise ProviderInvalidRequestError("Raw body overrides are unavailable for streaming.")
        timeout = self.get_effective_timeout(request)
        state = StreamState(self.provider_name, request, timeout)
        raw_usage = None
        service_tier = None
        try:
            upstream = await state.wait(lambda: self._get_client().chat.completions.create(
                **kwargs, timeout=timeout, stream=True, stream_options={"include_usage": True},
            ))
            async with close_on_exit(upstream.close):
                async for event in state.read(aiter(upstream)):
                    state.model = event.model or state.model
                    state.response_id = state.response_id or getattr(event, "id", None)
                    tier = self._served_tier(event)
                    if tier not in (None, "auto"):
                        service_tier = tier if service_tier in (None, "auto", tier) else "conflict"
                    elif service_tier is None:
                        service_tier = tier
                    if event.usage is not None:
                        raw_usage = event.usage
                    for choice in event.choices:
                        if choice.index != 0:
                            continue
                        delta = choice.delta
                        state.finish_reason = choice.finish_reason or state.finish_reason
                        state.blocked |= bool(delta.refusal) or choice.finish_reason == "content_filter"
                        state.non_text |= bool(delta.tool_calls or delta.function_call or getattr(delta, "audio", None))
                        if delta.content and not state.blocked:
                            yield state.delta(delta.content)
        except ProviderError:
            raise
        except Exception as exc:
            self._map_and_raise_error(exc, request)
            raise  # The mapper always raises.
        ended = state.finish_reason is not None or state.blocked
        yield state.terminal(self._extract_usage(raw_usage, service_tier) if ended else None, ended=ended)

    def _map_and_raise_error(self, exc: Exception, request: ProviderRequest) -> None:
        """Translate upstream OpenAI SDK exceptions into the unified application exception hierarchy.

        Preserves cooperative cancellation (asyncio.CancelledError) without swallowing it.
        Sanitizes diagnostic messages to prevent credential and token exposure.
        Maps upstream 400 Bad Request to HTTP 502 to avoid falsely blaming caller API requests.
        """
        if isinstance(exc, asyncio.CancelledError):
            raise exc

        sanitized_msg = redact_sensitive_text(str(exc))
        context = {
            "provider": self.provider_name,
            "model": request.model,
            "request_id": request.request_id,
        }

        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            raise ProviderAuthenticationError(
                f"OpenAI authentication failed: {sanitized_msg}",
                context=context,
                upstream_status=exc.status_code,
            ) from exc

        if isinstance(exc, openai.RateLimitError):
            raise ProviderRateLimitError(
                f"OpenAI rate limit exceeded: {sanitized_msg}",
                context=context,
                upstream_status=429,
                retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
            ) from exc

        if isinstance(exc, openai.APITimeoutError):
            raise ProviderTimeoutError(
                f"OpenAI request timed out: {sanitized_msg}",
                context=context,
            ) from exc

        if isinstance(exc, openai.APIConnectionError):
            raise ProviderRequestError(
                f"OpenAI connection failure: {sanitized_msg}",
                context=context,
                transport_failure=True,
            ) from exc

        if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
            # Upstream rejected the request: treat as 502 Bad Gateway so local client is not blamed
            raise ProviderInvalidRequestError(
                f"Upstream OpenAI rejected request: {sanitized_msg}",
                http_status=502,
                context=context,
            ) from exc

        if isinstance(exc, openai.InternalServerError):
            status_code = getattr(exc, "status_code", 500)
            if status_code == 503:
                raise ProviderUnavailableError(
                    f"OpenAI service unavailable (503): {sanitized_msg}",
                    context=context,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            raise ProviderExecutionError(
                f"OpenAI upstream execution failure ({status_code}): {sanitized_msg}",
                context=context,
                upstream_status=status_code,
                retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
            ) from exc

        if isinstance(exc, openai.APIStatusError):
            status_code = getattr(exc, "status_code", 500)
            if status_code == 503:
                raise ProviderUnavailableError(
                    f"OpenAI service unavailable (503): {sanitized_msg}",
                    context=context,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            if status_code >= 500:
                raise ProviderExecutionError(
                    f"OpenAI upstream server error ({status_code}): {sanitized_msg}",
                    context=context,
                    upstream_status=status_code,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            raise ProviderRequestError(
                f"OpenAI upstream error ({status_code}): {sanitized_msg}",
                context=context,
            ) from exc

        if isinstance(exc, openai.OpenAIError):
            raise ProviderRequestError(
                f"OpenAI request failed: {sanitized_msg}",
                context=context,
            ) from exc

        # Unhandled unexpected exception
        raise ProviderExecutionError(
            f"Unexpected failure during OpenAI execution: {sanitized_msg}",
            context=context,
        ) from exc

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        """Execute an asynchronous completion request against OpenAI.

        Validates capabilities, formats messages, enforces request-level timeouts,
        and normalizes response objects.
        """
        create_kwargs = self._translate_request(request)
        effective_timeout = self.get_effective_timeout(request)
        create_kwargs["timeout"] = effective_timeout

        client = self._get_client()

        logger.info(
            "Sending OpenAI completion request",
            extra={
                "context": {
                    "provider": self.provider_name,
                    "model": request.model,
                    "request_id": request.request_id,
                    "timeout_seconds": effective_timeout,
                }
            },
        )

        start_time = time.monotonic()

        async def _execute() -> ProviderResponse:
            try:
                raw_resp = await client.chat.completions.create(**create_kwargs)
            except Exception as exc:
                self._map_and_raise_error(exc, request)
                raise  # Unreachable but aids static analyzers

            latency_ms = (time.monotonic() - start_time) * 1000
            response = self._normalize_response(raw_resp, request, latency_ms)

            logger.info(
                "OpenAI completion request succeeded",
                extra={
                    "context": {
                        "provider": self.provider_name,
                        "model": response.model,
                        "latency_ms": response.latency_ms,
                        "request_id": response.request_id,
                        "outcome": response.metadata["outcome"],
                    }
                },
            )
            return response

        return await self.execute_with_timeout(request, _execute)

    async def check_health(self) -> bool:
        """Verify OpenAI API accessibility and authentication."""
        if not self._api_key and self._client is None:
            return False
        try:
            client = self._get_client()
            async with asyncio.timeout(5.0):
                await client.models.list()
            return True
        except Exception:
            return False

    async def aclose(self) -> None:
        """Close the underlying asynchronous client and release network resources."""
        if self._client is not None:
            await self._client.close()
            if self._injected_client is None:
                self._client = None


__all__ = ["OpenAIAdapter", "OPENAI_RESERVED_PARAMS"]
