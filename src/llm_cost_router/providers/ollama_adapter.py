"""Ollama chat adapter using the existing HTTPX dependency."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
import json
import math
import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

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
from llm_cost_router.providers.normalization import normalize_response
from llm_cost_router.providers.streaming import StreamState, close_on_exit
from llm_cost_router.providers.usage import normalize_usage
from llm_cost_router.reliability.retry import parse_retry_after

OLLAMA_EXTRA_PARAMS = frozenset({"top_p", "top_k", "seed"})
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?(?::[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_METRICS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration", "prompt_eval_cached_count")
_MAX_RECORD_BYTES = 256 * 1024


async def _read_records(chunks: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    buffer = bytearray()
    async for chunk in chunks:
        offset = 0
        while offset < len(chunk):
            newline = chunk.find(b"\n", offset)
            end = len(chunk) if newline == -1 else newline
            if len(buffer) + end - offset > _MAX_RECORD_BYTES:
                raise ProviderExecutionError("Ollama stream record exceeds the size limit.")
            buffer.extend(chunk[offset:end])
            if newline == -1:
                break
            if buffer.strip():
                yield bytes(buffer)
            buffer.clear()
            offset = end + 1
    if buffer.strip():
        yield bytes(buffer)


class OllamaAdapter(BaseProvider):
    """Chat via a fixed operator-configured server; injected clients remain caller-owned."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        default_timeout: float = settings.PROVIDER_TIMEOUT_SECONDS,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        configured_url = settings.OLLAMA_BASE_URL if base_url is None else base_url
        try:
            parts = urlsplit(configured_url)
            valid = (
                parts.scheme in ("http", "https") and bool(parts.hostname)
                and parts.username is None and parts.password is None
                and parts.path in ("", "/") and not parts.query and not parts.fragment
                and not any(c.isspace() or ord(c) < 32 for c in configured_url)
                and not any(c in configured_url for c in ("?", "#", "\\"))
            )
            _ = parts.port
            httpx.URL(configured_url)
        except (TypeError, ValueError, httpx.InvalidURL):
            valid = False
        if not valid:
            raise ValueError("Ollama base URL must be an HTTP(S) origin without credentials, path, query, or fragment.")
        self._base_url = configured_url.rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._closed = False

    @property
    def provider_name(self) -> str:
        return "ollama"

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

    def _get_client(self) -> httpx.AsyncClient:
        if self._closed:
            raise ProviderExecutionError("Ollama adapter is closed.")
        if self._client is None:
            self._client = httpx.AsyncClient(follow_redirects=False, trust_env=False)
        return self._client

    def _translate_request(self, request: ProviderRequest) -> dict[str, Any]:
        self.validate_request(request)
        # Ollama cloud models can be reached even through a local daemon. Reject
        # conventional cloud names; the operator must also disable cloud server-side.
        if (not _MODEL_NAME.fullmatch(request.model)
                or request.model.lower().endswith((":cloud", "-cloud"))):
            raise ProviderInvalidRequestError("Unsupported Ollama model identifier.")
        if any(key not in OLLAMA_EXTRA_PARAMS for key in request.extra_params):
            raise UnsupportedCapabilityError("Unsupported Ollama extra parameter.")
        options: dict[str, Any] = {}
        for key, value in request.extra_params.items():
            if key in ("top_k", "seed"):
                if isinstance(value, bool) or not isinstance(value, int) or (key == "top_k" and value < 0):
                    raise ProviderInvalidRequestError("Invalid Ollama generation option.")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ProviderInvalidRequestError("Invalid Ollama generation option.")
            options[key] = value
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop_sequences is not None:
            options["stop"] = request.stop_sequences

        messages = []
        if request.system_instruction is not None:
            messages.append({"role": "system", "content": request.system_instruction})
        for message in request.get_effective_messages():
            if message.name is not None or message.role not in (MessageRole.USER, MessageRole.ASSISTANT, MessageRole.SYSTEM):
                raise UnsupportedCapabilityError("Unsupported Ollama message shape or role.")
            messages.append({"role": message.role.value, "content": message.content})
        return {"model": request.model, "messages": messages, "stream": False, "options": options}

    @staticmethod
    def _validate_record(raw: Any, *, streaming: bool = False) -> tuple[dict, str | None, str | None]:
        def malformed() -> ProviderExecutionError:
            return ProviderExecutionError("Ollama returned a malformed response.")

        if not isinstance(raw, dict) or type(raw.get("done")) is not bool:
            raise malformed()
        message = raw.get("message")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or not isinstance(message.get("content"), str)
                or (message.get("tool_calls") and not streaming)
                or (message.get("tool_calls") is not None and not isinstance(message["tool_calls"], list))):
            raise malformed()
        model = raw.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise malformed()
        reason = raw.get("done_reason")
        if reason is not None and not isinstance(reason, str):
            raise malformed()
        return message, model, reason

    @staticmethod
    def _usage(raw: dict) -> TokenUsage | None:
        counts = {
            name: raw[name] for name in ("prompt_eval_count", "eval_count", "prompt_eval_cached_count")
            if raw.get(name) is not None
        }
        return normalize_usage(
            "ollama", input_tokens=counts.get("prompt_eval_count"),
            output_tokens=counts.get("eval_count"), raw_usage=counts,
        ) if counts else None

    @staticmethod
    def _normalize(raw: Any, request: ProviderRequest, latency: float) -> ProviderResponse:
        message, model, reason = OllamaAdapter._validate_record(raw)
        usage = OllamaAdapter._usage(raw)
        metrics = {}
        for name in _METRICS:
            value = raw.get(name)
            if value is not None:
                if type(value) is not int or value < 0:
                    raise ProviderExecutionError("Ollama returned a malformed response.")
                metrics[name] = value
        content = message["content"]
        return normalize_response(
            provider="ollama", request=request, model=model, content=content, finish_reason=reason,
            usage=usage, latency_ms=latency, unfinished=not raw["done"],
            non_text=bool(message.get("images") or (not content.strip() and message.get("thinking"))),
            metadata=metrics, raw_response=raw,
        )

    @staticmethod
    def _check_status(status: int, retry_after: str | None = None) -> None:
        if 200 <= status < 300:
            return
        if status in (401, 403):
            raise ProviderAuthenticationError("Ollama authentication or permission failed.", upstream_status=status)
        if status == 404:
            raise ProviderRequestError("Ollama model or endpoint not found.")
        if status in (400, 422):
            raise ProviderInvalidRequestError("Ollama rejected the upstream request.", http_status=502)
        if status == 429:
            raise ProviderRateLimitError("Ollama rate limit exceeded.", upstream_status=429, retry_after=parse_retry_after(retry_after))
        if status in (408, 504):
            raise ProviderTimeoutError("Ollama request timed out.")
        if status == 503:
            raise ProviderUnavailableError("Ollama service unavailable.", retry_after=parse_retry_after(retry_after))
        if status >= 500:
            raise ProviderExecutionError("Ollama server failed.", upstream_status=status, retry_after=parse_retry_after(retry_after))
        raise ProviderRequestError("Ollama request failed.")

    @property
    def supports_accounted_retry(self) -> bool:
        return self._owns_client

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        body = self._translate_request(request)
        client = self._get_client()
        timeout = self.get_effective_timeout(request)
        start = time.monotonic()

        async def execute() -> ProviderResponse:
            try:
                response = await client.post(self._base_url + "/api/chat", json=body, timeout=timeout, follow_redirects=False)
            except httpx.TimeoutException:
                raise ProviderTimeoutError("Ollama request timed out.") from None
            except httpx.TransportError:
                raise ProviderUnavailableError("Ollama server is unavailable.", transport_failure=True) from None
            self._check_status(response.status_code, response.headers.get("Retry-After"))
            try:
                raw = response.json()
            except ValueError:
                raise ProviderExecutionError("Ollama returned a malformed response.") from None
            return self._normalize(raw, request, (time.monotonic() - start) * 1000)

        return await self.execute_with_timeout(request, execute)

    async def check_health(self) -> bool:
        """Check only server reachability and a valid model-list response, without inference."""
        if self._closed:
            return False
        timeout = min(self.default_timeout, 5.0)
        try:
            async with asyncio.timeout(timeout):
                response = await self._get_client().get(
                    self._base_url + "/api/tags", timeout=timeout, follow_redirects=False,
                )
                if response.status_code != 200:
                    return False
                data = response.json()
                return isinstance(data, dict) and isinstance(data.get("models"), list)
        except (httpx.HTTPError, ValueError, TimeoutError):
            return False

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[ProviderResponseChunk, None]:
        body = self._translate_request(request)
        body["stream"] = True
        timeout = self.get_effective_timeout(request)
        state = StreamState(self.provider_name, request, timeout)
        client = self._get_client()
        usage = None
        ended = thinking = False
        try:
            outgoing = client.build_request(
                "POST", self._base_url + "/api/chat", json=body, timeout=timeout,
                headers={"Accept-Encoding": "identity"},
            )
            upstream = await state.wait(lambda: client.send(outgoing, stream=True, follow_redirects=False))
            async with close_on_exit(upstream.aclose):
                self._check_status(upstream.status_code, upstream.headers.get("Retry-After"))
                records = _read_records(upstream.aiter_bytes())
                async with close_on_exit(records.aclose):
                    async for record in state.read(records):
                        try:
                            raw = json.loads(record)
                        except (ValueError, RecursionError):
                            raise ProviderExecutionError("Ollama returned malformed stream JSON.") from None
                        if isinstance(raw, dict) and "error" in raw:
                            raise ProviderExecutionError("Ollama reported a stream failure.")
                        message, model, reason = self._validate_record(raw, streaming=True)
                        state.model = model or state.model
                        state.finish_reason = reason if reason is not None else state.finish_reason
                        state.non_text |= bool(message.get("images") or message.get("tool_calls"))
                        thinking |= bool(message.get("thinking"))
                        if message["content"]:
                            yield state.delta(message["content"])
                        if raw["done"]:
                            ended = True
                            usage = self._usage(raw)
                            break
        except httpx.TimeoutException:
            raise ProviderTimeoutError("Ollama stream timed out.") from None
        except httpx.TransportError:
            raise ProviderUnavailableError("Ollama server is unavailable.", transport_failure=True) from None
        except ProviderError:
            raise
        except Exception:
            raise ProviderExecutionError("Ollama stream failed.") from None
        state.non_text |= thinking and not state.has_text
        yield state.terminal(usage, ended=ended)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client and self._client is not None:
            await self._client.aclose()


__all__ = ["OllamaAdapter", "OLLAMA_EXTRA_PARAMS"]
