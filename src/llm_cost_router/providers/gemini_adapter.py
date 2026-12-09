"""Async, text-only Gemini adapter for the unified provider contract."""

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
import math
import time
from typing import cast
import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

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
from llm_cost_router.providers.interface import (
    BaseProvider,
    MessageRole,
    ProviderCapability,
    ProviderRequest,
    ProviderResponse,
    ProviderResponseChunk,
    TokenUsage,
)
from llm_cost_router.providers.normalization import classify_outcome, normalize_response
from llm_cost_router.providers.streaming import StreamState, close_on_exit
from llm_cost_router.providers.usage import normalize_usage
from llm_cost_router.reliability.retry import parse_retry_after

# Everything else, including aliases, nested configuration, and streaming, is rejected.
GEMINI_EXTRA_PARAMS = frozenset({"top_p", "top_k", "seed"})


class GeminiAdapter(BaseProvider):
    """Lazy Gemini Developer API adapter; injected clients remain caller-owned."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        default_timeout: float = settings.PROVIDER_TIMEOUT_SECONDS,
        client: genai.Client | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        self._api_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        self._client = client
        self._owns_client = client is None
        self._closed = False

    @property
    def provider_name(self) -> str:
        return "gemini"

    def get_capabilities(self) -> set[ProviderCapability]:
        return {
            ProviderCapability.CHAT,
            ProviderCapability.COMPLETION,
            ProviderCapability.STREAMING,
            ProviderCapability.SYSTEM_INSTRUCTION,
            ProviderCapability.TEMPERATURE,
            ProviderCapability.MAX_TOKENS,
            ProviderCapability.STOP_SEQUENCES,
        }

    def _new_client(self, http: httpx.AsyncClient | None = None) -> genai.Client:
        if self._closed:
            raise ProviderExecutionError("Gemini adapter is closed.")
        if not self._api_key or not self._api_key.strip():
            raise ProviderAuthenticationError("Gemini API key is unavailable.")
        try:
            return genai.Client(
                api_key=self._api_key, vertexai=False,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1),
                    client_args={"follow_redirects": False},
                    httpx_async_client=http or httpx.AsyncClient(follow_redirects=False),
                ),
            )
        except Exception:
            raise ProviderExecutionError("Gemini client initialization failed.") from None

    def _get_client(self) -> genai.Client:
        if self._closed:
            raise ProviderExecutionError("Gemini adapter is closed.")
        if self._client is None:
            self._client = self._new_client()
        return self._client

    def _translate_request(self, request: ProviderRequest) -> tuple[list[types.Content], types.GenerateContentConfig]:
        self.validate_request(request)
        if any(key not in GEMINI_EXTRA_PARAMS for key in request.extra_params):
            raise UnsupportedCapabilityError("Unsupported Gemini extra parameter.")

        systems = [request.system_instruction] if request.system_instruction else []
        contents: list[types.Content] = []
        for message in request.get_effective_messages():
            if message.name is not None:
                raise UnsupportedCapabilityError("Gemini adapter does not support message names.")
            if message.role == MessageRole.SYSTEM:
                if contents:
                    raise UnsupportedCapabilityError("System messages must precede conversation messages.")
                systems.append(message.content)
            elif message.role in (MessageRole.USER, MessageRole.ASSISTANT):
                role = "user" if message.role == MessageRole.USER else "model"
                contents.append(types.Content(role=role, parts=[types.Part(text=message.content)]))
            else:
                raise UnsupportedCapabilityError("Unsupported Gemini message role.")
        if not contents:
            raise ProviderInvalidRequestError("Gemini requires a conversation message.")

        try:
            config = types.GenerateContentConfig(
                system_instruction="\n\n".join(systems) if systems else None,
                temperature=request.temperature,
                max_output_tokens=request.max_tokens,
                stop_sequences=request.stop_sequences,
                http_options=types.HttpOptions(
                    timeout=max(1, math.ceil(self.get_effective_timeout(request) * 1000)),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                automatic_continuation=False,
                **request.extra_params,
            )
        except (ValueError, TypeError, ValidationError):
            raise ProviderInvalidRequestError("Invalid Gemini generation configuration.") from None
        return contents, config

    def _normalize_response(self, raw: types.GenerateContentResponse, request: ProviderRequest, latency: float) -> ProviderResponse:
        usage = self._usage(raw.usage_metadata.model_dump(exclude_none=True, mode="json")
                            if raw.usage_metadata is not None else None)

        candidate = raw.candidates[0] if raw.candidates else None
        reason = candidate.finish_reason if candidate else None
        parts = candidate.content.parts if candidate and candidate.content else None
        text_parts, unsupported_parts = self._part_signals(parts or [])
        answer = "".join(text_parts)
        block = self._prompt_block(raw)

        return normalize_response(
            provider=self.provider_name,
            request=request,
            model=raw.model_version,
            content=answer,
            finish_reason=reason,
            block_reason=block,
            has_candidate=candidate is not None,
            non_text=unsupported_parts or bool(parts and not text_parts),
            usage=usage,
            latency_ms=latency,
            raw_response=raw,
        )

    @staticmethod
    def _usage(raw: dict | None) -> TokenUsage | None:
        if raw is None:
            return None
        return normalize_usage(
            "gemini", input_tokens=raw.get("prompt_token_count"), output_tokens=raw.get("candidates_token_count"),
            reported_total=raw.get("total_token_count"), raw_usage=raw,
        )

    @staticmethod
    def _prompt_block(raw: types.GenerateContentResponse) -> types.BlockedReason | None:
        block = raw.prompt_feedback.block_reason if raw.prompt_feedback else None
        return None if block in ("BLOCKED_REASON_UNSPECIFIED", "BLOCK_REASON_UNSPECIFIED") else block

    @staticmethod
    def _part_signals(parts: list[types.Part]) -> tuple[list[str], bool]:
        text = [part.text for part in parts if isinstance(part.text, str) and not part.thought]
        unsupported = any(
            part.function_call is not None or part.function_response is not None
            or part.tool_call is not None or part.tool_response is not None
            or part.executable_code is not None or part.code_execution_result is not None
            or part.inline_data is not None or part.file_data is not None
            for part in parts if not part.thought
        )
        return text, unsupported

    @asynccontextmanager
    async def _stream_client(self) -> AsyncGenerator[genai.Client, None]:
        if not self._owns_client:
            yield self._get_client()
            return

        # The SDK nests async generators without closing their children on
        # GeneratorExit. Own the HTTP response and pool for this call so an
        # early exit never closes another request's connection.
        async with AsyncExitStack() as stack:
            async def remember(response: httpx.Response) -> None:
                await stack.enter_async_context(close_on_exit(response.aclose))

            http = httpx.AsyncClient(follow_redirects=False, event_hooks={"response": [remember]})
            await stack.enter_async_context(close_on_exit(http.aclose))
            client = self._new_client(http)
            stack.callback(client.close)
            await stack.enter_async_context(close_on_exit(client.aio.aclose))
            yield client

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[ProviderResponseChunk, None]:
        contents, config = self._translate_request(request)
        state = StreamState(self.provider_name, request, self.get_effective_timeout(request))
        usage: dict | None = None
        saw_candidate = saw_nonanswer = False
        try:
            async with self._stream_client() as client:
                source = await state.wait(lambda: client.aio.models.generate_content_stream(
                    model=request.model, contents=contents, config=config,
                ))
                upstream = cast(AsyncGenerator[types.GenerateContentResponse, None], source)
                async with close_on_exit(upstream.aclose):
                    async for event in state.read(upstream):
                        state.model = event.model_version or state.model
                        state.response_id = state.response_id or getattr(event, "response_id", None)
                        state.block_reason = self._prompt_block(event) or state.block_reason
                        if event.usage_metadata is not None:
                            usage = {
                                **(usage or {}),
                                **event.usage_metadata.model_dump(exclude_none=True, mode="json"),
                            }
                        candidates = event.candidates or []
                        candidate = next((item for item in candidates if item.index == 0), None)
                        if candidate is None and candidates and candidates[0].index is None:
                            candidate = candidates[0]
                        if candidate is None:
                            continue
                        saw_candidate = True
                        state.finish_reason = candidate.finish_reason or state.finish_reason
                        parts = candidate.content.parts if candidate.content else None
                        text, unsupported = self._part_signals(parts or [])
                        state.non_text |= unsupported
                        saw_nonanswer |= bool(parts and not text)
                        # Once a restriction is known, do not publish text from it.
                        outcome, _, _ = classify_outcome(
                            provider=self.provider_name, has_text=state.has_text, finish_reason=state.finish_reason,
                            block_reason=state.block_reason,
                        )
                        state.blocked |= outcome == "blocked"
                        if not state.blocked:
                            for part in text:
                                if part:
                                    yield state.delta(part)
        except ProviderError:
            raise
        except Exception as exc:
            self._raise_mapped(exc)
            raise
        state.non_text |= saw_nonanswer and not state.has_text
        ended = bool(state.block_reason or state.finish_reason not in (None, "FINISH_REASON_UNSPECIFIED"))
        yield state.terminal(self._usage(usage) if ended else None, ended=ended, has_candidate=saw_candidate)

    @staticmethod
    def _raise_mapped(exc: Exception) -> None:
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            raise ProviderTimeoutError("Gemini request timed out.") from None
        if isinstance(exc, errors.APIError):
            code = exc.code
            guidance = parse_retry_after((getattr(exc.response, "headers", None) or {}).get("Retry-After"))
            if code in (401, 403):
                raise ProviderAuthenticationError("Gemini authentication or permission failed.", upstream_status=code) from None
            if code == 429:
                raise ProviderRateLimitError("Gemini rate limit exceeded.", upstream_status=429, retry_after=guidance) from None
            if code in (408, 504):
                raise ProviderTimeoutError("Gemini request timed out.") from None
            if code in (400, 422):
                raise ProviderInvalidRequestError("Gemini rejected the upstream request.", http_status=502) from None
            if code in (503, 529):
                raise ProviderUnavailableError("Gemini service unavailable.", retry_after=guidance) from None
            if isinstance(code, int) and code >= 500:
                raise ProviderExecutionError("Gemini upstream execution failed.", upstream_status=code, retry_after=guidance) from None
            raise ProviderRequestError("Gemini upstream request failed.") from None
        if isinstance(exc, (httpx.TransportError, ConnectionError, OSError)):
            raise ProviderRequestError("Gemini connection failed.", transport_failure=True) from None
        raise ProviderExecutionError("Gemini execution failed.") from None

    @property
    def supports_accounted_retry(self) -> bool:
        return self._owns_client

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        contents, config = self._translate_request(request)
        client = self._get_client()
        start = time.monotonic()

        async def execute() -> ProviderResponse:
            try:
                raw = await client.aio.models.generate_content(model=request.model, contents=contents, config=config)
            except Exception as exc:
                self._raise_mapped(exc)
                raise AssertionError("unreachable")
            return self._normalize_response(raw, request, (time.monotonic() - start) * 1000)

        return await self.execute_with_timeout(request, execute)

    async def check_health(self) -> bool:
        """Report local readiness only; no service or authentication probe is made."""
        return not self._closed and (self._client is not None or bool(self._api_key and self._api_key.strip()))

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client and self._client is not None:
            try:
                await self._client.aio.aclose()
            finally:
                self._client.close()


__all__ = ["GeminiAdapter", "GEMINI_EXTRA_PARAMS"]
