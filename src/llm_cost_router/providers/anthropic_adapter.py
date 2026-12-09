"""Anthropic provider adapter conforming to the unified BaseProvider contract.

Implements asynchronous completions via AsyncAnthropic, safe parameter translation,
token usage extraction, capability enforcement, and standardized error mapping.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime
import time
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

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
    MessageRole,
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

logger = get_logger("providers.anthropic")

# Explicit set of adapter-controlled / reserved parameter names.
# Callers cannot override, duplicate, or silently replace these via extra_params.
ANTHROPIC_RESERVED_PARAMS: frozenset[str] = frozenset({
    "model",
    "messages",
    "system",
    "system_instruction",
    "max_tokens",
    "temperature",
    "stop_sequences",
    "timeout",
    "stream",
    "api_key",
    "auth_token",
    "base_url",
    "default_headers",
    "max_retries",
    "http_client",
})

# Direct kwargs recognized on AsyncMessages.create() in anthropic SDK
_ANTHROPIC_DIRECT_KWARGS: frozenset[str] = frozenset({
    "metadata",
    "tools",
    "tool_choice",
    "thinking",
    "cache_control",
    "container",
    "diagnostics",
    "inference_geo",
    "output_config",
    "service_tier",
    "speed",
    "user_profile_id",
    "workspace_id",
    "extra_headers",
    "extra_query",
})

DEFAULT_ANTHROPIC_MAX_TOKENS = 4096


class AnthropicAdapter(BaseProvider):
    """Asynchronous Anthropic provider adapter conforming to BaseProvider."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        default_timeout: float = settings.PROVIDER_TIMEOUT_SECONDS,
        default_max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
        client: AsyncAnthropic | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        resolved_key = api_key if api_key is not None else settings.ANTHROPIC_API_KEY
        if resolved_key is not None and not resolved_key.strip():
            resolved_key = None
        self._api_key = resolved_key
        self._base_url = base_url
        self._default_max_tokens = default_max_tokens
        self._injected_client = client
        self._client: AsyncAnthropic | None = client

    @property
    def provider_name(self) -> str:
        """Return the canonical provider identifier for Anthropic."""
        return ProviderName.ANTHROPIC.value

    @property
    def supports_accounted_retry(self) -> bool:
        return self._injected_client is None

    def get_capabilities(self) -> set[ProviderCapability]:
        """Return capabilities supported by the Anthropic adapter.

        Conservative capability policy:
        - TEMPERATURE is omitted because current Anthropic models/APIs do not universally
          support sampling temperature (removed from Messages API generated methods);
          model-specific capability routing is deferred to roadmap task T028.
        - VISION is omitted because the T018 ProviderRequest/ChatMessage schema is text-only.
        """
        return {
            ProviderCapability.CHAT,
            ProviderCapability.COMPLETION,
            ProviderCapability.STREAMING,
            ProviderCapability.SYSTEM_INSTRUCTION,
            ProviderCapability.MAX_TOKENS,
            ProviderCapability.STOP_SEQUENCES,
            ProviderCapability.TOOLS,
        }

    def _get_client(self) -> AsyncAnthropic:
        """Return or lazily construct the AsyncAnthropic SDK client.

        Avoids opening network connections or initializing HTTP sockets at import time.
        Disables silent SDK-internal retries (max_retries=0) to guarantee that every
        gateway attempt corresponds to exactly one upstream provider request.
        """
        if self._client is None:
            if not self._api_key:
                raise ProviderAuthenticationError(
                    "Anthropic API key is missing. Set ANTHROPIC_API_KEY in the environment or settings.",
                    context={"provider": self.provider_name},
                )
            self._client = AsyncAnthropic(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self.default_timeout,
                max_retries=0,
                http_client=anthropic.DefaultAsyncHttpxClient(follow_redirects=False),
            )
        return self._client

    def _translate_request(self, request: ProviderRequest) -> dict[str, Any]:
        """Translate a unified ProviderRequest into Anthropic SDK arguments.

        Validates capabilities, reserved parameter collisions, message roles,
        and translates system instructions into the top-level 'system' parameter.
        """
        self.validate_request(request)

        # 1. Guard against reserved / adapter-controlled parameters in extra_params
        if request.extra_params:
            for k, v in request.extra_params.items():
                k_lower = k.lower()
                if k_lower == "stream" and bool(v):
                    raise UnsupportedCapabilityError(
                        "Use the dedicated streaming method instead of extra_params.",
                        http_status=400,
                        context={"provider": self.provider_name, "capability": "streaming"},
                    )
                if k_lower in ANTHROPIC_RESERVED_PARAMS:
                    raise ProviderInvalidRequestError(
                        f"Parameter '{k}' is reserved and adapter-controlled. "
                        f"Specify it through dedicated ProviderRequest fields instead of extra_params.",
                        http_status=400,
                        context={"provider": self.provider_name, "parameter": k},
                    )

        # 2. Message and System Instruction Translation
        system_parts: list[str] = []
        if request.system_instruction:
            system_parts.append(request.system_instruction)

        anthropic_messages: list[dict[str, Any]] = []
        effective_messages = request.get_effective_messages()

        for msg in effective_messages:
            if msg.role == MessageRole.SYSTEM:
                system_parts.append(msg.content)
            elif msg.role == MessageRole.USER:
                anthropic_messages.append({"role": "user", "content": msg.content})
            elif msg.role == MessageRole.ASSISTANT:
                anthropic_messages.append({"role": "assistant", "content": msg.content})
            else:
                raise ProviderInvalidRequestError(
                    f"Unsupported message role '{msg.role}' for Anthropic adapter.",
                    http_status=400,
                    context={"provider": self.provider_name, "role": str(msg.role)},
                )

        if not anthropic_messages:
            raise ProviderInvalidRequestError(
                "Anthropic requires at least one user or assistant message.",
                http_status=400,
                context={"provider": self.provider_name},
            )

        max_tokens = (
            request.max_tokens if request.max_tokens is not None else self._default_max_tokens
        )

        create_kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
        }

        if system_parts:
            create_kwargs["system"] = "\n\n".join(system_parts)

        if request.stop_sequences:
            create_kwargs["stop_sequences"] = request.stop_sequences

        # 3. Pass-through parameters and body parameters (top_p, top_k, etc.)
        extra_body: dict[str, Any] = {}

        if request.extra_params:
            for k, v in request.extra_params.items():
                k_lower = k.lower()
                if k_lower in _ANTHROPIC_DIRECT_KWARGS:
                    create_kwargs[k_lower] = v
                else:
                    extra_body[k] = v

        if extra_body:
            create_kwargs["extra_body"] = extra_body

        return create_kwargs

    def _normalize_response(
        self,
        raw_resp: Any,
        request: ProviderRequest,
        latency_ms: float,
    ) -> ProviderResponse:
        """Normalize Anthropic SDK Message object into ProviderResponse."""
        actual_model = getattr(raw_resp, "model", None)
        stop_reason = getattr(raw_resp, "stop_reason", None)

        raw_content = getattr(raw_resp, "content", []) or []
        text_parts: list[str] = []
        tool_calls: list[dict[str, str]] = []
        unsupported_block = False
        thinking = False

        for block in raw_content:
            block_type = getattr(block, "type", None)
            if block_type == "text" and isinstance(getattr(block, "text", None), str):
                text_parts.append(block.text)
            elif block_type in ("thinking", "redacted_thinking"):
                thinking = True
            else:
                unsupported_block = True
                if block_type == "tool_use":
                    tool_calls.append({
                        field: value for field in ("id", "name")
                        if isinstance(value := getattr(block, field, None), str)
                    })

        text_content = "".join(text_parts)

        metadata: dict[str, Any] = {}
        resp_id = getattr(raw_resp, "id", None)
        if isinstance(resp_id, str) and resp_id:
            metadata["id"] = resp_id
        resp_type = getattr(raw_resp, "type", None)
        if isinstance(resp_type, str) and resp_type:
            metadata["type"] = resp_type
        resp_role = getattr(raw_resp, "role", None)
        if isinstance(resp_role, str) and resp_role:
            metadata["role"] = resp_role
        container = getattr(raw_resp, "container", None)
        container_id = getattr(container, "id", None)
        expires_at = getattr(container, "expires_at", None)
        if isinstance(container_id, str) and isinstance(expires_at, datetime):
            metadata["container"] = {"id": container_id, "expires_at": expires_at.isoformat()}
        if tool_calls:
            metadata["tool_calls"] = tool_calls
            metadata["tool_use"] = tool_calls

        # Usage extraction
        token_usage: TokenUsage | None = None
        usage_obj = getattr(raw_resp, "usage", None)
        if usage_obj is not None:
            input_tokens = getattr(usage_obj, "input_tokens", None)
            output_tokens = getattr(usage_obj, "output_tokens", None)

            raw_usage: dict[str, Any] = {}
            if hasattr(usage_obj, "model_dump"):
                try:
                    raw_usage = usage_obj.model_dump(mode="json")
                except Exception:
                    pass
            elif hasattr(usage_obj, "__dict__"):
                raw_usage = {
                    k: v for k, v in usage_obj.__dict__.items() if not k.startswith("_")
                }

            if not raw_usage:
                if input_tokens is not None:
                    raw_usage["input_tokens"] = input_tokens
                if output_tokens is not None:
                    raw_usage["output_tokens"] = output_tokens

            for cache_attr in ("cache_creation_input_tokens", "cache_read_input_tokens"):
                val = getattr(usage_obj, cache_attr, None)
                if val is not None and cache_attr not in raw_usage:
                    raw_usage[cache_attr] = val

            token_usage = normalize_usage(
                "anthropic",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                raw_usage=raw_usage,
            )

        return normalize_response(
            provider=self.provider_name,
            request=request,
            model=actual_model,
            content=text_content,
            finish_reason=stop_reason,
            non_text=unsupported_block or (thinking and not text_content.strip()),
            usage=token_usage,
            latency_ms=latency_ms,
            metadata=metadata,
            raw_response=raw_resp,
        )

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[ProviderResponseChunk, None]:
        kwargs = self._translate_request(request)
        if any(key.lower() == "extra_body" for key in request.extra_params):
            raise ProviderInvalidRequestError("Raw body overrides are unavailable for streaming.")
        timeout = self.get_effective_timeout(request)
        state = StreamState(self.provider_name, request, timeout)
        usage: dict[str, Any] = {}
        text_block: int | None = None
        started = ended = saw_usage = thinking = False
        try:
            upstream = await state.wait(lambda: self._get_client().messages.create(**kwargs, timeout=timeout, stream=True))
            async with close_on_exit(upstream.close):
                async for event in state.read(aiter(upstream)):
                    kind = event.type
                    if kind == "message_start":
                        started = True
                        state.model = event.message.model
                        state.response_id = getattr(event.message, "id", None)
                        if event.message.usage is not None:
                            usage.update(event.message.usage.model_dump(mode="json", exclude_none=True))
                            saw_usage = True
                    elif kind == "content_block_start":
                        block = event.content_block
                        text_block = None
                        if block.type == "text":
                            text_block = event.index
                            if block.text:
                                yield state.delta(block.text)
                        elif block.type in ("thinking", "redacted_thinking"):
                            thinking = True
                        else:
                            state.non_text = True
                    elif kind == "content_block_delta":
                        if event.index == text_block and event.delta.type == "text_delta" and event.delta.text:
                            yield state.delta(event.delta.text)
                    elif kind == "content_block_stop":
                        text_block = None
                    elif kind == "message_delta":
                        state.finish_reason = event.delta.stop_reason or state.finish_reason
                        if event.usage is not None:
                            usage.update(event.usage.model_dump(mode="json", exclude_none=True))
                            saw_usage = True
                    elif kind == "message_stop":
                        ended = started
                        break
        except ProviderError:
            raise
        except Exception as exc:
            self._map_and_raise_error(exc, request)
            raise
        state.non_text |= thinking and not state.has_text
        normalized = normalize_usage(
            "anthropic", input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"), raw_usage=usage,
        ) if ended and saw_usage else None
        yield state.terminal(normalized, ended=ended)

    def _map_and_raise_error(self, exc: Exception, request: ProviderRequest) -> None:
        """Map Anthropic SDK exceptions to centralized application exceptions.

        Preserves asyncio.CancelledError.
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

        if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
            raise ProviderAuthenticationError(
                f"Anthropic authentication failed: {sanitized_msg}",
                context=context,
                upstream_status=exc.status_code,
            ) from exc

        if isinstance(exc, anthropic.RateLimitError):
            raise ProviderRateLimitError(
                f"Anthropic rate limit exceeded: {sanitized_msg}",
                context=context,
                upstream_status=429,
                retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
            ) from exc

        if isinstance(exc, anthropic.APITimeoutError):
            raise ProviderTimeoutError(
                f"Anthropic request timed out: {sanitized_msg}",
                context=context,
            ) from exc

        if isinstance(exc, anthropic.APIConnectionError):
            raise ProviderRequestError(
                f"Anthropic connection failure: {sanitized_msg}",
                context=context,
                transport_failure=True,
            ) from exc

        if isinstance(exc, (anthropic.BadRequestError, anthropic.UnprocessableEntityError)):
            # Upstream rejected the request: treat as 502 Bad Gateway so local client is not blamed
            raise ProviderInvalidRequestError(
                f"Upstream Anthropic rejected request: {sanitized_msg}",
                http_status=502,
                context=context,
            ) from exc

        if isinstance(exc, anthropic.NotFoundError):
            raise ProviderRequestError(
                f"Upstream Anthropic resource not found (404): {sanitized_msg}",
                context=context,
            ) from exc

        if isinstance(exc, (anthropic.OverloadedError, anthropic.ServiceUnavailableError)):
            raise ProviderUnavailableError(
                f"Anthropic service unavailable or overloaded: {sanitized_msg}",
                context=context,
                retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
            ) from exc

        if isinstance(exc, anthropic.InternalServerError):
            status_code = getattr(exc, "status_code", 500)
            if status_code in (503, 529):
                raise ProviderUnavailableError(
                    f"Anthropic service unavailable ({status_code}): {sanitized_msg}",
                    context=context,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            raise ProviderExecutionError(
                f"Anthropic upstream execution failure ({status_code}): {sanitized_msg}",
                context=context,
                upstream_status=status_code,
                retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
            ) from exc

        if isinstance(exc, anthropic.APIStatusError):
            status_code = getattr(exc, "status_code", 500)
            if status_code in (503, 529):
                raise ProviderUnavailableError(
                    f"Anthropic service unavailable ({status_code}): {sanitized_msg}",
                    context=context,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            if status_code >= 500:
                raise ProviderExecutionError(
                    f"Anthropic upstream server error ({status_code}): {sanitized_msg}",
                    context=context,
                    upstream_status=status_code,
                    retry_after=parse_retry_after(exc.response.headers.get("Retry-After")),
                ) from exc
            raise ProviderRequestError(
                f"Anthropic upstream error ({status_code}): {sanitized_msg}",
                context=context,
            ) from exc

        if isinstance(exc, anthropic.AnthropicError):
            raise ProviderRequestError(
                f"Anthropic request failed: {sanitized_msg}",
                context=context,
            ) from exc

        # Unhandled unexpected exception
        raise ProviderExecutionError(
            f"Unexpected failure during Anthropic execution: {sanitized_msg}",
            context=context,
        ) from exc

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        """Execute an asynchronous completion request against Anthropic.

        Validates capabilities, formats messages, enforces request-level timeouts,
        and normalizes response objects.
        """
        create_kwargs = self._translate_request(request)
        effective_timeout = self.get_effective_timeout(request)
        create_kwargs["timeout"] = effective_timeout

        client = self._get_client()

        logger.info(
            "Sending Anthropic completion request",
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
                raw_resp = await client.messages.create(**create_kwargs)
            except Exception as exc:
                self._map_and_raise_error(exc, request)
                raise  # Unreachable but aids static analyzers

            latency_ms = (time.monotonic() - start_time) * 1000
            response = self._normalize_response(raw_resp, request, latency_ms)

            logger.info(
                "Anthropic completion request succeeded",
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
        """Verify Anthropic API accessibility and authentication."""
        if not self._api_key and self._client is None:
            return False
        try:
            client = self._get_client()
            async with asyncio.timeout(5.0):
                await client.models.list(limit=1)
            return True
        except Exception:
            return False

    async def aclose(self) -> None:
        """Close the underlying asynchronous client and release network resources."""
        if self._client is not None:
            await self._client.close()
            if self._injected_client is None:
                self._client = None


__all__ = ["AnthropicAdapter", "ANTHROPIC_RESERVED_PARAMS", "DEFAULT_ANTHROPIC_MAX_TOKENS"]
