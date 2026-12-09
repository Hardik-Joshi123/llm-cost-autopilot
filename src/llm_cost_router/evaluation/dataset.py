"""Validate bounded, synthetic case and response files independently."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Annotated, Literal, TypeVar
import unicodedata

from pydantic import BaseModel, Field, ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.evaluation.contracts import (
    MAX_METRICS, MAX_TEXT, EvaluationCase, Frozen, Identifier, ItemsReference, JSONReference, NumberReference,
    ResponseOutcome, Status, TextReference, UnitScore,
)
from llm_cost_router.evaluation.parsing import json_kind, numeric, structured
from llm_cost_router.evaluation.specifications import RULES

MAX_FILE = 2_000_000
MAX_CASES = 420
MAX_FIXTURES = 1600
_ANSWER_KEY = re.compile(r"(?im)^\s*(?:answer key|reference answer|ground truth)\s*:")
_TOKEN = re.compile(r"\w+", re.UNICODE)


class Expectation(Frozen):
    metric: Identifier
    status: Status = "evaluated"
    passed: bool | None = None
    minimum_score: UnitScore | None = None


class AnswerFixture(Frozen):
    id: Identifier
    version: Literal["b12-responses-v1"] = "b12-responses-v1"
    origin: Literal["codex-synthetic-fixture-v1"] = "codex-synthetic-fixture-v1"
    case_id: Identifier
    kind: Literal["positive", "negative", "partial", "challenge"]
    answer: Annotated[str, Field(strict=True, max_length=MAX_TEXT)]
    outcome: ResponseOutcome = "completed"
    expect: Annotated[tuple[Expectation, ...], Field(min_length=1, max_length=MAX_METRICS)]


@dataclass(frozen=True)
class Corpus:
    cases: tuple[EvaluationCase, ...]
    fixtures: tuple[AnswerFixture, ...]
    case_sha256: str
    fixture_sha256: str
    protected_inputs: int


T = TypeVar("T", bound=BaseModel)


def _load(path: Path, model: type[T], limit: int) -> tuple[tuple[T, ...], str]:
    with path.open("rb") as source:
        raw = source.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Dataset exceeds its byte limit.")
    lines = raw.splitlines()
    if not 1 <= len(lines) <= limit:
        raise ValueError("Dataset exceeds its row limit or is empty.")
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            # Apply strict structural bounds and reject ambiguous duplicate keys
            # before parsing with Pydantic's JSON input rules.
            structured(line.decode("utf-8"))
            rows.append(model.model_validate_json(line))
        except (ValueError, ValidationError):
            raise ValueError(f"Dataset row {number} has invalid structure or schema.") from None
    return tuple(rows), sha256(raw).hexdigest()


def text_input(request: CompletionRequest) -> str:
    return "\n".join(filter(None, (
        request.system_instruction, request.prompt, *(message.content for message in (request.messages or [])),
    )))


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(unicodedata.normalize("NFC", text).casefold()))


def _contains(source: tuple[str, ...], expected: tuple[str, ...]) -> bool:
    return bool(expected) and any(source[i:i + len(expected)] == expected for i in range(len(source) - len(expected) + 1))


def _near(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 8 or 100 * min(len(left), len(right)) < 85 * max(len(left), len(right)):
        return False
    a, b = set(left), set(right)
    return 100 * len(a & b) >= 85 * len(a | b)


def read_protected_inputs(root: Path) -> tuple[CompletionRequest, ...]:
    b07 = root / "benchmarks/fixtures/baseline-v1.json"
    b09 = root / "data/classifier/b09-v1/examples.jsonl"
    with b07.open("rb") as source:
        workload = source.read(65_537)
    with b09.open("rb") as source:
        classifier = source.read(MAX_FILE + 1)
    if len(workload) > 65_536 or len(classifier) > MAX_FILE:
        raise ValueError("Protected comparison inputs exceed their documented bounds.")
    old = [row["request"] for row in json.loads(workload)["cases"]]
    old.extend(json.loads(line)["request"] for line in classifier.splitlines())
    return tuple(CompletionRequest.model_validate(row) for row in old)


def validate_case(case: EvaluationCase) -> None:
    reference = case.reference
    for spec in case.rubric.metrics:
        rule = RULES.get(spec.id)
        if rule is None:
            raise ValueError("Unknown metric.")
        if rule.references is not None and (reference is None or reference.type not in rule.references):
            raise ValueError("Incompatible reference.")
        if spec.id == "constraints" and not case.rubric.constraints:
            raise ValueError("Constraint metric needs explicit checks.")
        if spec.id == "classification" and isinstance(reference, TextReference):
            if len(reference.label_space) < 2 or not set(reference.accepted).issubset(reference.label_space):
                raise ValueError("Class references require an explicit compatible label space.")
    if isinstance(reference, NumberReference):
        _, unit = numeric(reference.expected)
        if unit is not None:
            raise ValueError("Reference unit belongs in its unit field.")
    elif isinstance(reference, JSONReference):
        value = structured(reference.expected)
        if json_kind(value) != reference.root or (reference.root == "array" and reference.fields):
            raise ValueError("Wrong reference root or array field schema.")
        declared = {spec.key: spec for spec in reference.fields}
        if len(declared) != len(reference.fields):
            raise ValueError("Duplicate JSON schema field.")
        if isinstance(value, dict):
            for key, spec_field in declared.items():
                if key not in value and spec_field.required or key in value and json_kind(value[key]) != spec_field.type:
                    raise ValueError("Expected JSON does not satisfy its field schema.")
            if reference.fields and not reference.allow_extra and value.keys() - declared.keys():
                raise ValueError("Unexpected reference key.")
    elif isinstance(reference, ItemsReference) and any(not item.strip() for item in reference.expected):
        raise ValueError("Extraction items must have content.")

    raw = text_input(case.request)
    if len(raw) > MAX_TEXT or _ANSWER_KEY.search(raw):
        raise ValueError("Unbounded request or embedded answer annotation.")
    if isinstance(reference, TextReference) and not case.source_supplies_answer:
        prompt = _tokens(raw)
        if any(_contains(prompt, _tokens(answer)) for answer in reference.accepted):
            raise ValueError("Reference appears in the model-facing input without source provenance.")


def _validate_cases(cases: tuple[EvaluationCase, ...], protected: Iterable[CompletionRequest]) -> dict[str, EvaluationCase]:
    seen: dict[str, EvaluationCase] = {}
    groups: set[str] = set()
    prompts: list[tuple[str, ...]] = []
    protected_text = tuple(_tokens(text_input(request)) for request in protected)
    versions = {row.dataset for row in cases}
    if len(versions) != 1:
        raise ValueError("Dataset must have a single version.")
    for index, row in enumerate(cases, 1):
        try:
            validate_case(row)
        except ValueError:
            raise ValueError(f"Case row {index} has invalid annotations.") from None
        if row.id in seen or row.family in groups:
            raise ValueError(f"Case row {index} duplicates a case or semantic family.")
        tokens = _tokens(text_input(row.request))
        if any(_near(tokens, value) for value in protected_text):
            raise ValueError(f"Case row {index} overlaps a protected evaluation input.")
        if any(_near(tokens, value) for value in prompts):
            raise ValueError(f"Case row {index} duplicates or closely matches another request.")
        seen[row.id] = row
        groups.add(row.family)
        prompts.append(tokens)
    return seen


def load_corpus(cases_path: Path, fixtures_path: Path, *, protected: Iterable[CompletionRequest] = ()) -> Corpus:
    cases, case_hash = _load(cases_path, EvaluationCase, MAX_CASES)
    fixtures, fixture_hash = _load(fixtures_path, AnswerFixture, MAX_FIXTURES)
    protected = tuple(protected)
    items = _validate_cases(cases, protected)
    seen: set[str] = set()
    for index, fixture in enumerate(fixtures, 1):
        if fixture.id in seen or fixture.case_id not in items:
            raise ValueError(f"Fixture row {index} has duplicate or unknown identity.")
        expected = {spec.metric for spec in fixture.expect}
        if len(expected) != len(fixture.expect) or not expected.issubset(
            spec.id for spec in items[fixture.case_id].rubric.metrics
        ):
            raise ValueError(f"Fixture row {index} has duplicate or unconfigured metric expectations.")
        if any(spec.status != "evaluated" and (spec.passed is not None or spec.minimum_score is not None) for spec in fixture.expect):
            raise ValueError(f"Fixture row {index} expects a score for unavailable evidence.")
        seen.add(fixture.id)
    coverage = Counter(fixture.case_id for fixture in fixtures)
    if coverage.keys() != items.keys():
        raise ValueError("Every case needs an independently annotated response fixture.")
    return Corpus(cases, fixtures, case_hash, fixture_hash, len(protected))


def split_manifest(cases: Iterable[EvaluationCase]) -> Mapping[str, list[str]]:
    splits: dict[str, list[str]] = {"development": [], "validation": [], "challenge": []}
    for case in cases:
        splits[case.split].append(case.id)
    return {key: sorted(values) for key, values in splits.items()}
