"""Versioned observations about one validated text request."""

from collections import Counter
import re
from typing import Annotated, Literal, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from llm_cost_router.models.capabilities import ProviderCapability as Cap
from llm_cost_router.providers.input_estimation import framed_input_tokens, utf8_size
from llm_cost_router.providers.interface import ChatMessage, MessageRole

if TYPE_CHECKING:
    from llm_cost_router.api.schemas import CompletionRequest

INTENT_LIMIT = 4096
NAME_BUDGET = 4096
Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]
Signal = Literal[
    "summarize", "translate", "rewrite", "extract", "classify", "math", "proof", "compare", "debug",
    "generate_code", "design", "create", "reason", "question", "fix_reference",
]
OutputFormat = Literal["json", "table", "list"]
Limitation = Literal["missing_current_user", "intent_window", "system_window", "name_budget"]

# Stronger cues precede generic verbs within a clause. All patterns are anchored and
# operate only on bounded directive text, never on a supplied document.
_COMMAND_PATTERNS: tuple[tuple[Signal, str], ...] = (
        ("summarize", r"(?:summari[sz]e|give\s+(?:me\s+)?a\s+summary|résume[rz]?|resum[ea]\s+(?:el|la|este|esta|lo|los|las))\b"),
        ("translate", r"(?:translate|tradu[cz](?:e|ca|ir|is|ire|isez)|traduc(?:e|ir)|übersetze[n]?)\b"),
        ("rewrite", r"(?:rewrite|rephrase|edit|proofread|paraphrase|correct\s+the\s+grammar)\b"),
        ("extract", r"(?:extract|pull\s+out|identify\s+all|list\s+all)\b"),
        ("classify", r"(?:classify|categori[sz]e|label\s+each|tag\s+each)\b"),
        ("proof", r"(?:prove|derive|disprove|show\s+that)\b"),
        ("math", r"(?:calculate|compute|evaluate\s+the\s+(?:sum|integral|expression)|solve\s+(?:for|the\s+equation)|what\s+is\s+[-+−]?\d)\b"),
        ("compare", r"(?:compare|contrast|what(?:\s+is|'s)\s+the\s+difference|how\s+do(?:es)?\b.{0,100}\bdiffer)\b"),
        ("debug", r"(?:debug|troubleshoot|(?:fix|diagnose|explain|review)\b.{0,140}\b(?:code|implementation|function|bug|"
                  r"stack\s+trace|traceback|exception|test\s+failure|python|javascript|sql))\b"),
        ("fix_reference", r"fix\s+(?:it|that|this|the\s+(?:above|previous|earlier))\b"),
        ("design", r"(?:design|architect|plan|propose\s+an?\s+(?:architecture|design|plan))\b"),
        ("generate_code", r"(?:implement|code|program|(?:write|create|generate|build)\b.{0,150}\b"
                          r"(?:function|script|program|algorithm|class|sql|python|javascript|unit\s+tests?))\b"),
        ("create", r"(?:draft|compose|brainstorm|(?:write|generate|create)\b.{0,140}\b(?:story|poem|email|letter|essay|dialogue))\b"),
        ("reason", r"(?:analy[sz]e|justify|deduce|infer|reason\s+(?:about|through)|evaluate\s+(?:why|whether|how))\b"),
        ("question", r"(?:who|what|where|when|why|how|which|explain|define|tell\s+me)\b"),
)
_COMMANDS = tuple((signal, re.compile(pattern, re.IGNORECASE)) for signal, pattern in _COMMAND_PATTERNS)
_MATH = re.compile(r"^\s*[-+−]?\d+(?:[.,]\d+)?(?:[ \t]*[+*×/÷−^%=-][ \t]*[-+−]?\d+(?:[.,]\d+)?)+[ \t]*[?=]?\s*$")
_PAYLOAD = re.compile(r"\x60{3}|(?m:^[ \t]*[>\"\u201c])|\n[ \t]*\n|"
                      r"\b(?:document|article|text|passage|input|source|context)\s*:|"
                      r":(?![ \t]*(?:json|table|bullet\s+points?|numbered\s+list)\b)(?=[ \t\n\"'\u201c\x60\[{])",
                      re.IGNORECASE)
_HEADER = re.compile(r"^\s*(?:task|request|question|instruction):[ \t]*", re.IGNORECASE)
_QUOTED = re.compile(r'''"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|(?<!\w)'[^'\n]*'(?!\w)|\x60[^\x60\n]*\x60''')
_CONNECTOR = r"(?:and(?:[ \t]+then)?|then|or)"
_SEPARATORS = re.compile(rf"([.!?;]\s+|\n+|,\s+(?:{_CONNECTOR}[ \t]+)?|(?<!\s)\s+{_CONNECTOR}\s+)", re.IGNORECASE)
_WRAPPER = re.compile(r"^\s*(?:then\s+)?(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?", re.IGNORECASE)
_REFERENCE = re.compile(r"\b(?:above|earlier|previous|continue|as\s+before)\b|^\s*fix\s+(?:it|that|this)\b", re.IGNORECASE)
_CODE = re.compile(r"\x60{3}|\b(?:def\s+\w+\(|function\s+\w+\(|traceback|syntaxerror)\b", re.IGNORECASE)
_STEPS = re.compile(r"\b(?:step[ -]by[ -]step|multi[ -]step|show\s+(?:your|the)\s+work|derive|prove)\b", re.IGNORECASE)
_CONSTRAINTS = re.compile(r"\b(?:trade[ -]?offs?|constraints?|invariants?|concurren(?:t|cy)|consistency|"
                          r"fault[ -]toleran(?:t|ce)|without\b.{1,60}\bwhile)\b", re.IGNORECASE)
_TECHNICAL = re.compile(r"\b(?:architect(?:ure|ural)?|distributed|algorithm|deadlocks?|race\s+condition|"
                        r"concurren(?:t|cy)|state\s+machine|security\s+model|proof)\b", re.IGNORECASE)
_DETAIL = re.compile(r"\b(?:in\s+detail|detailed|comprehensive|long[ -]form|exhaustive)\b", re.IGNORECASE)
_FORMAT = re.compile(r"\b(?:return|respond|reply|output|format|present|give|use)\b[^.;!?\n]{0,42}"
                     r"\b(json|table|bullet\s+points?|numbered\s+list)\b", re.IGNORECASE)


class RequestFeatures(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["request-features-v1"] = "request-features-v1"
    extraction_version: Literal["directive-prefix-v1"] = "directive-prefix-v1"
    token_method: Literal["utf8_bytes_v1"] = "utf8_bytes_v1"
    form: Literal["prompt", "messages"]
    characters: Count
    utf8_bytes: Count
    words: Count
    lines: Count
    code_fences: Count
    estimated_input_tokens: Count | None
    message_count: Count
    user_messages: Count
    assistant_messages: Count
    system_messages: Count
    separate_system_instruction: bool
    current_characters: Count | None
    has_prior_context: bool
    prior_code: bool
    context_reference: bool
    streaming: bool
    output_limit: PositiveCount | None
    required_capabilities: tuple[Cap, ...]
    output_formats: tuple[OutputFormat, ...]
    signals: tuple[Signal, ...]
    directive_count: Annotated[int, Field(strict=True, ge=0, le=3)]
    alternatives: bool
    stepwise: bool
    interacting_constraints: bool
    technical_depth: bool
    detailed_output: bool
    limitations: tuple[Limitation, ...]


def _directive(text: str) -> tuple[str, bool]:
    sample = _HEADER.sub("", text[:INTENT_LIMIT])
    payload = _PAYLOAD.search(sample)
    prefix = sample[:payload.start()] if payload else sample
    return _QUOTED.sub(" ", prefix).strip(), len(text) > INTENT_LIMIT and payload is None


def actionable_text(request: "CompletionRequest") -> str | None:
    if request.prompt is not None:
        return request.prompt
    for message in reversed(request.messages or []):
        if message.role != MessageRole.SYSTEM:
            return message.content if message.role == MessageRole.USER else None
    return None


def actionable_directive(request: "CompletionRequest") -> str:
    return _directive(actionable_text(request) or "")[0]


def _operation(clause: str) -> Signal | None:
    text = _WRAPPER.sub("", clause).strip()
    if _MATH.fullmatch(text):
        return "math"
    return next((code for code, pattern in _COMMANDS if pattern.match(text)), None)


def _signals(directive: str, *, clipped: bool) -> tuple[tuple[Signal, ...], int, bool]:
    clauses = _SEPARATORS.split(directive)
    if clipped and len(clauses) > 1:
        clauses = clauses[:-2]  # The final slice may end mid-word or mid-operation.
    signals: dict[Signal, None] = {}
    seen: set[str] = set()
    alternatives = False
    for index in range(0, len(clauses), 2):
        clause = clauses[index]
        signal = _operation(clause)
        if signal is not None:
            alternatives |= bool(signals and index and clauses[index - 1].strip(", \t\n").casefold() == "or")
            signals[signal] = None
            if len(seen) < 3:
                seen.add(" ".join(_WRAPPER.sub("", clause).casefold().rstrip(" .?!;,").split()))
    return tuple(signals), len(seen), alternatives


def _formats(directive: str) -> set[OutputFormat]:
    formats: set[OutputFormat] = set()
    for match in _FORMAT.finditer(directive):
        value = match[1].casefold()
        formats.add("json" if value == "json" else "table" if value == "table" else "list")
    return formats


def extract_features(request: "CompletionRequest") -> RequestFeatures:
    """Measure validated contents and inspect the final user turn for requested work."""
    messages = request.messages or [ChatMessage(role=MessageRole.USER, content=request.prompt or "")]
    roles = Counter(message.role for message in messages)
    systems = [message.content for message in messages if message.role == MessageRole.SYSTEM]
    conversation = [message for message in messages if message.role != MessageRole.SYSTEM]
    current = actionable_text(request)
    history = conversation[:-1] if current is not None else conversation
    system = request.system_instruction
    if system is not None:
        systems.append(system)
    texts = [message.content for message in messages]
    if system is not None:
        texts.append(system)

    limitations: list[Limitation] = []
    directive, intent_clipped = _directive(current or "")
    if current is None:
        limitations.append("missing_current_user")
    if intent_clipped:
        limitations.append("intent_window")

    formats = _formats(directive)
    system_remaining = INTENT_LIMIT
    for content in systems:
        prefix, clipped = _directive(content[:system_remaining])
        formats.update(_formats(prefix))
        if clipped or len(content) > system_remaining:
            limitations.append("system_window")
            break
        system_remaining -= len(content)

    name_size = sum(len(message.name or "") for message in messages)
    if name_size > NAME_BUDGET:
        limitations.append("name_budget")

    required = [Cap.CHAT if request.messages is not None else Cap.COMPLETION]
    if systems:
        required.append(Cap.SYSTEM_INSTRUCTION)
    if request.stream:
        required.append(Cap.STREAMING)
    for value, capability in ((request.temperature, Cap.TEMPERATURE), (request.max_tokens, Cap.MAX_TOKENS),
                              (request.stop_sequences, Cap.STOP_SEQUENCES)):
        if value is not None:
            required.append(capability)

    signals, count, alternatives = _signals(directive, clipped=intent_clipped)
    reference = bool(_REFERENCE.search(directive))
    return RequestFeatures(
        form="messages" if request.messages is not None else "prompt",
        characters=sum(map(len, texts)), utf8_bytes=sum(map(utf8_size, texts)),
        words=sum(len(text.split()) for text in texts), lines=sum(text.count("\n") + 1 for text in texts),
        code_fences=sum(text.count("\x60\x60\x60") for text in texts),
        estimated_input_tokens=framed_input_tokens(messages, system) if name_size <= NAME_BUDGET else None,
        message_count=len(messages), user_messages=roles[MessageRole.USER], assistant_messages=roles[MessageRole.ASSISTANT],
        system_messages=roles[MessageRole.SYSTEM], separate_system_instruction=system is not None,
        current_characters=len(current) if current is not None else None, has_prior_context=bool(history),
        prior_code=reference and any(_CODE.search(message.content) for message in history),
        context_reference=reference, streaming=request.stream, output_limit=request.max_tokens,
        required_capabilities=tuple(sorted(required, key=lambda cap: cap.value)), output_formats=tuple(sorted(formats)),
        signals=signals, directive_count=count, alternatives=alternatives, stepwise=bool(_STEPS.search(directive)),
        interacting_constraints=bool(_CONSTRAINTS.search(directive)), technical_depth=bool(_TECHNICAL.search(directive)),
        detailed_output=bool(_DETAIL.search(directive)), limitations=tuple(limitations),
    )
