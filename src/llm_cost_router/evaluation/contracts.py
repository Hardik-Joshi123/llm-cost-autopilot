"""Versioned, private evaluation inputs and content-free measurement results."""

from decimal import Decimal
from typing import Annotated, Literal, Protocol, Self, get_args
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.core.request_context import correlation_id
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.providers.interface import Outcome, ProviderResponse, ProviderResponseChunk

MAX_TEXT = 20_000
MAX_METRICS = 10
Identifier = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")]
Text = Annotated[str, Field(strict=True, min_length=1, max_length=MAX_TEXT)]
Short = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
UnitScore = Annotated[Decimal, Field(ge=0, le=1, allow_inf_nan=False)]
Quantity = Annotated[Decimal, Field(allow_inf_nan=False)]
Status = Literal[
    "evaluated", "unavailable", "not_applicable", "invalid_reference", "invalid_input", "evaluation_error",
    "unsupported", "incomplete", "limited",
]
Provenance = Literal["synthetic_fixture", "authorized_observation"]
ResponseOutcome = Literal["completed", "truncated", "blocked", "empty", "incomplete", "non_text", "no_candidates", "unknown"]
_ORIGINAL_OUTCOMES = frozenset(get_args(Outcome))


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Versioned(Frozen):
    id: Identifier
    version: Identifier = "1"


class Normalization(Frozen):
    version: Literal["unicode-nfc-v1"] = "unicode-nfc-v1"
    whitespace: Literal["preserve", "strip", "collapse"] = "strip"
    case_fold: bool = False


class MetricSpec(Frozen):
    id: Identifier
    normalization: Normalization = Normalization()


class TextReference(Frozen):
    type: Literal["text"] = "text"
    accepted: Annotated[tuple[Text, ...], Field(min_length=1, max_length=8)]
    label_space: Annotated[tuple[Short, ...], Field(max_length=16)] = ()

    @model_validator(mode="after")
    def valid_alternatives(self) -> Self:
        if any(not value.strip() for value in self.accepted) or len(set(self.accepted)) != len(self.accepted):
            raise ValueError("Text alternatives must be distinct and nonblank.")
        if any(not value.strip() for value in self.label_space) or len(set(self.label_space)) != len(self.label_space):
            raise ValueError("Class labels must be distinct and nonblank.")
        return self


class NumberReference(Frozen):
    type: Literal["number"] = "number"
    expected: Short
    unit: Short | None = None
    absolute: Annotated[Decimal, Field(ge=0, le=1_000_000, allow_inf_nan=False)] = Decimal(0)
    relative: Annotated[Decimal, Field(ge=0, le=1, allow_inf_nan=False)] = Decimal(0)


class ItemsReference(Frozen):
    type: Literal["items"] = "items"
    expected: Annotated[tuple[Short, ...], Field(max_length=128)]
    semantics: Literal["set", "multiset", "ordered"] = "set"


class JSONField(Frozen):
    key: Identifier
    type: Literal["object", "array", "string", "number", "boolean", "null"]
    required: bool = True


class JSONReference(Frozen):
    type: Literal["json"] = "json"
    expected: Text
    root: Literal["object", "array"] = "object"
    fields: Annotated[tuple[JSONField, ...], Field(max_length=32)] = ()
    allow_extra: bool = False


class CodeReference(Frozen):
    type: Literal["python"] = "python"
    function: Identifier
    parameters: Annotated[tuple[Identifier, ...], Field(max_length=12)]
    example_output: Short | None = None

    @model_validator(mode="after")
    def python_names(self) -> Self:
        import keyword

        names = (self.function, *self.parameters)
        if any(not item.isidentifier() or keyword.iskeyword(item) for item in names):
            raise ValueError("Function and parameter names must be Python identifiers.")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError("Code parameters must be distinct.")
        return self


Reference = Annotated[TextReference | NumberReference | ItemsReference | JSONReference | CodeReference, Field(discriminator="type")]


class Constraint(Frozen):
    id: Identifier
    kind: Literal["heading", "required_term", "prohibited_term", "max_words", "min_words", "list_count"]
    target: Short | Annotated[int, Field(strict=True, ge=0, le=100_000)]

    @model_validator(mode="after")
    def target_type(self) -> Self:
        if isinstance(self.target, str) != (self.kind in ("heading", "required_term", "prohibited_term")):
            raise ValueError("Constraint value must match its check kind.")
        if isinstance(self.target, str) and not self.target.strip():
            raise ValueError("Constraint text must have content.")
        return self


class Rubric(Versioned):
    metrics: Annotated[tuple[MetricSpec, ...], Field(min_length=1, max_length=MAX_METRICS)]
    constraints: Annotated[tuple[Constraint, ...], Field(max_length=12)] = ()

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({item.id for item in self.metrics}) != len(self.metrics):
            raise ValueError("Metric IDs must be unique in a rubric.")
        if len({item.id for item in self.constraints}) != len(self.constraints):
            raise ValueError("Constraint IDs must be unique in a rubric.")
        return self


class EvaluationCase(Frozen):
    id: Identifier
    family: Identifier
    dataset: Versioned
    request: CompletionRequest = Field(repr=False)
    category: Category
    category_source: Literal["author", "operator", "unknown"] = "author"
    language: Literal["en", "es", "hi", "hi-Latn", "mixed"]
    split: Literal["development", "validation", "challenge"]
    difficulty: Literal["basic", "intermediate", "challenge"]
    provenance: Literal["codex-synthetic-author-v1", "operator-reference-v1"]
    annotation: Short
    source_supplies_answer: bool = False
    reference: Reference | None = Field(default=None, repr=False)
    rubric: Rubric


class ObservedModel(Frozen):
    provider: Identifier
    native_model: Identifier
    revision: Identifier | None = None

    @model_validator(mode="after")
    def safe_identity(self) -> Self:
        if any(value is not None and not safe_identifier(value) for value in (self.provider, self.native_model, self.revision)):
            raise ValueError("Unsafe evaluated model identity.")
        return self


def _observed_model(provider: str | None, model: str | None) -> ObservedModel | None:
    if not provider or not model:
        return None
    try:
        return ObservedModel(provider=provider, native_model=model)
    except ValueError:
        return None


def _correlation(value: str | None) -> str | None:
    if value and len(value) == 32 and correlation_id([value]) == value and safe_identifier(value):
        return value
    return None


class EvaluationInput(Frozen):
    id: Identifier
    case: EvaluationCase = Field(exclude=True, repr=False)
    answer: str = Field(strict=True, exclude=True, repr=False)
    outcome: ResponseOutcome
    provenance: Provenance
    mode: Literal["unary", "stream"]
    population: Literal["fixture_suite", "documented_all", "selective", "unknown"] = "unknown"
    observed_at: AwareDatetime | None = None
    request_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    trace_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    accounting_id: UUID | None = None
    attempt_id: UUID | None = None
    actual_model: ObservedModel | None = None

    @model_validator(mode="after")
    def provenance_and_identity(self) -> Self:
        if self.provenance == "authorized_observation" and self.observed_at is None:
            raise ValueError("Observed evaluations require an evaluation time.")
        if self.provenance == "synthetic_fixture" and (self.attempt_id is not None or self.accounting_id is not None):
            raise ValueError("Synthetic fixtures cannot claim durable provider attempts.")
        ids = (self.id, self.case.id, self.case.dataset.id, self.case.dataset.version,
               self.case.rubric.id, self.case.rubric.version, self.request_id, self.trace_id,
               *(item.id for item in self.case.rubric.metrics), *(item.id for item in self.case.rubric.constraints))
        if any(value is not None and not safe_identifier(value) for value in ids):
            raise ValueError("Unsafe evaluation correlation or identifier.")
        return self

    @classmethod
    def from_response(
        cls, case: EvaluationCase, response: ProviderResponse, *, identity: str,
        at: AwareDatetime, accounting_id: UUID | None = None, attempt_id: UUID | None = None,
        provenance: Provenance = "authorized_observation",
    ) -> Self:
        outcome = response.metadata.get("outcome")
        return cls(
            id=identity, case=case, answer=response.content if outcome != "blocked" else "",
            outcome=outcome if isinstance(outcome, str) and outcome in _ORIGINAL_OUTCOMES else "unknown",
            provenance=provenance, mode="unary", observed_at=at, accounting_id=accounting_id, attempt_id=attempt_id,
            request_id=_correlation(response.request_id), trace_id=_correlation(response.trace_id),
            actual_model=_observed_model(response.provider, response.reported_model),
        )

    @classmethod
    def from_stream(
        cls, case: EvaluationCase, answer: str, terminal: ProviderResponseChunk, *, identity: str,
        at: AwareDatetime, accounting_id: UUID | None = None, attempt_id: UUID | None = None,
        provenance: Provenance = "authorized_observation",
    ) -> Self:
        return cls(
            id=identity, case=case, answer=answer if terminal.terminal and terminal.outcome != "blocked" else "",
            outcome=(terminal.outcome or "incomplete") if terminal.terminal else "incomplete", provenance=provenance,
            mode="stream", observed_at=at, accounting_id=accounting_id, attempt_id=attempt_id,
            request_id=_correlation(terminal.request_id), trace_id=_correlation(terminal.trace_id),
            actual_model=_observed_model(terminal.provider, terminal.reported_model) if terminal.terminal else None,
        )


class Check(Frozen):
    id: Identifier
    passed: bool


class MetricResult(Frozen):
    metric: Versioned
    normalization: Normalization
    status: Status
    score: UnitScore | None = None
    passed: bool | None = None
    raw_value: Quantity | None = None
    unit: Literal["ratio", "binary", "absolute_error"] | None = None
    direction: Literal["higher", "lower"] | None = None
    checks: tuple[Check, ...] = ()
    measures: tuple[tuple[Identifier, Quantity | None], ...] = ()
    reason: Identifier | None = None
    limitations: tuple[Identifier, ...] = ()
    duration_ns: Annotated[int, Field(ge=0)] = Field(default=0, exclude=True)

    @model_validator(mode="after")
    def valid_measurement(self) -> Self:
        known = self.status == "evaluated"
        if known != (self.raw_value is not None and self.unit is not None and self.direction is not None):
            raise ValueError("Evaluated results require a finite value, range and unit.")
        if known and self.score is None and self.passed is None:
            raise ValueError("An evaluated metric requires a score or an explicit check outcome.")
        if not known and any(item is not None for item in (self.score, self.raw_value, self.passed, self.unit, self.direction)):
            raise ValueError("Unavailable results cannot carry scores or pass decisions.")
        return self


class EvaluationSummary(Frozen):
    id: Identifier
    case_id: Identifier
    category: Category
    category_source: Literal["author", "operator", "unknown"]
    language: Literal["en", "es", "hi", "hi-Latn", "mixed"]
    evaluator: Versioned
    dataset: Versioned
    rubric: Versioned
    status: Literal["evaluated", "partial", "unavailable", "invalid_reference", "invalid_input", "evaluation_error"]
    reference: Literal["provided", "missing"]
    reference_type: Literal["text", "number", "items", "json", "python"] | None
    outcome: ResponseOutcome
    metrics: tuple[MetricResult, ...]
    requested: int
    evaluated: int
    failed_checks: tuple[Identifier, ...] = ()
    limitations: tuple[Identifier, ...]
    provenance: Provenance
    population: Literal["fixture_suite", "documented_all", "selective", "unknown"]
    mode: Literal["unary", "stream"]
    actual_model: ObservedModel | None = None
    observed_at: AwareDatetime | None = None
    request_id: str | None = None
    trace_id: str | None = None
    accounting_id: UUID | None = None
    attempt_id: UUID | None = None
    overall_score: None = None


class Evaluator(Protocol):
    identity: Versioned

    def evaluate(self, request: EvaluationInput) -> EvaluationSummary: ...
