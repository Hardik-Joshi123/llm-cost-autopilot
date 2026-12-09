from llm_cost_router import settings
from llm_cost_router.observability import get_logger
from llm_cost_router.providers.anthropic_adapter import AnthropicAdapter
from llm_cost_router.providers.anthropic_provider import AnthropicProvider
from llm_cost_router.providers.base import (
    PROVIDER_ADAPTERS,
    ProviderAdapter,
    register_provider,
    send_request,
)
from llm_cost_router.providers.gemini_provider import GeminiProvider
from llm_cost_router.providers.gemini_adapter import GeminiAdapter
from llm_cost_router.providers.interface import (
    BaseProvider,
    ChatMessage,
    MessageRole,
    ProviderCapability,
    ProviderName,
    ProviderRequest,
    ProviderResponse,
    ProviderResponseChunk,
    TokenUsage,
)
from llm_cost_router.providers.openai_adapter import OpenAIAdapter
from llm_cost_router.providers.openai_provider import OpenAIProvider
from llm_cost_router.providers.ollama_adapter import OllamaAdapter

logger = get_logger("providers")

__all__ = [
    "BaseProvider",
    "ChatMessage",
    "MessageRole",
    "ProviderCapability",
    "ProviderName",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderResponseChunk",
    "TokenUsage",
    "OpenAIAdapter",
    "AnthropicAdapter",
    "GeminiAdapter",
    "OllamaAdapter",
    "PROVIDER_ADAPTERS",
    "ProviderAdapter",
    "register_provider",
    "send_request",
    "init_providers",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
]


def init_providers() -> None:
    """Construct and register the OpenAI, Anthropic, and Ollama adapters.

    Called once at process startup (API app factory, baseline script). Adapters
    are constructed even if their API key env var is unset - the underlying SDK
    only raises once a real call is made, which surfaces as a clean
    ProviderRequestError at request time rather than an import-time crash.
    """
    logger.info("Initializing LLM provider adapters")
    register_provider("openai", OpenAIProvider(settings.OPENAI_API_KEY))
    register_provider("anthropic", AnthropicProvider(settings.ANTHROPIC_API_KEY))
    register_provider("gemini", GeminiProvider(settings.GEMINI_API_KEY))
    logger.info(
        "LLM provider adapters registered successfully",
        extra={"context": {"registered_providers": list(PROVIDER_ADAPTERS.keys())}},
    )
