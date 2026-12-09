"""Local UTF-8 sizing shared by financial estimates and request features."""

from collections.abc import Iterable

from llm_cost_router.providers.interface import ChatMessage, MessageRole


def utf8_size(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))


def framed_input_tokens(messages: Iterable[ChatMessage], system_instruction: str | None) -> int:
    """B05 heuristic: three tokens per envelope/frame, separately rounded text fields."""
    def estimate(text: str) -> int:
        return (utf8_size(text) + 2) // 3

    count = 3
    for message in messages:
        count += 3 + estimate(message.role.value) + estimate(message.content)
        if message.name:
            count += estimate(message.name)
    if system_instruction:
        count += 3 + estimate(MessageRole.SYSTEM.value) + estimate(system_instruction)
    return count
