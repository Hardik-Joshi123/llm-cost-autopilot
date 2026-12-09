"""Text, exact arithmetic and extraction metrics."""

from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
import unicodedata

from llm_cost_router.evaluation.contracts import (
    Check, EvaluationInput, ItemsReference, MetricResult, MetricSpec, Normalization, NumberReference, TextReference, Versioned,
)
from llm_cost_router.evaluation.engine import Unmeasurable
from llm_cost_router.evaluation.parsing import InputLimit, numeric, structured

MAX_TOKENS = 2_048
MAX_LCS_CELLS = 200_000


def normalize(text: str, options: Normalization) -> str:
    text = unicodedata.normalize("NFC", text)
    if options.whitespace == "collapse":
        text = " ".join(text.split())
    elif options.whitespace == "strip":
        text = text.strip()
    return unicodedata.normalize("NFC", text.casefold()) if options.case_fold else text


def words(text: str) -> tuple[str, ...]:
    """Retain attached Unicode marks and split at punctuation and whitespace."""
    result: list[str] = []
    current: list[str] = []
    for char in text:
        category = unicodedata.category(char)[0]
        if category in ("L", "N") or category == "M" and current:
            current.append(char)
        elif current:
            result.append("".join(current))
            current.clear()
    if current:
        result.append("".join(current))
    return tuple(result)


def ratio(numerator: int, denominator: int) -> Decimal | None:
    if denominator == 0:
        return None
    return as_decimal(Fraction(numerator, denominator))


def as_decimal(value: Fraction) -> Decimal:
    with localcontext() as precision:
        precision.prec = 40
        precision.rounding = ROUND_HALF_EVEN
        return Decimal(value.numerator) / Decimal(value.denominator)


def binary(
    spec: MetricSpec, identity: Versioned, checks: Iterable[Check], *, limitations: tuple[str, ...] = (),
) -> MetricResult:
    checks = tuple(checks)
    passed = all(check.passed for check in checks)
    value = Decimal(int(passed))
    return MetricResult(
        metric=identity, normalization=spec.normalization, status="evaluated", score=value, raw_value=value,
        unit="binary", direction="higher", passed=passed, checks=checks, limitations=limitations,
    )


def exact(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    assert isinstance(reference, TextReference)
    value = normalize(request.answer, spec.normalization)
    match = any(value == normalize(candidate, spec.normalization) for candidate in reference.accepted)
    return binary(spec, identity, (Check(id="accepted_answer", passed=match),))


def number(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    assert isinstance(reference, NumberReference)
    try:
        expected, reference_unit = numeric(reference.expected)
    except ValueError:
        raise Unmeasurable("invalid_reference", "numeric_reference_invalid") from None
    if reference_unit is not None:
        raise Unmeasurable("invalid_reference", "numeric_reference_unit_embedded")
    try:
        actual, unit = numeric(normalize(request.answer, spec.normalization.model_copy(update={"case_fold": False})))
    except InputLimit:
        raise Unmeasurable("limited", "numeric_limit") from None
    except ValueError as exc:
        raise Unmeasurable("invalid_input", str(exc)) from None
    units_match = unit == reference.unit
    if not units_match:
        return binary(spec, identity, (Check(id="unit", passed=False),),
                      limitations=("no_numeric_comparison_across_units",))
    tolerance = max(Fraction(reference.absolute), abs(expected) * Fraction(reference.relative))
    error = abs(actual - expected)
    passes = error <= tolerance
    return MetricResult(
        metric=identity, normalization=spec.normalization, status="evaluated", score=int(passes), passed=passes,
        raw_value=as_decimal(error), unit="absolute_error", direction="lower",
        checks=(Check(id="unit", passed=True), Check(id="within_tolerance", passed=passes)),
        measures=(("absolute_tolerance", reference.absolute), ("relative_tolerance", reference.relative),
                  ("effective_tolerance", as_decimal(tolerance)),
                  ("relative_error", as_decimal(error / abs(expected)) if expected else None)),
    )


def _overlap(
    spec: MetricSpec, identity: Versioned, matched: int, candidate_count: int, reference_count: int,
    *, lexical: bool = False, extra: tuple[str, ...] = (),
) -> MetricResult:
    precision = ratio(matched, candidate_count)
    recall = ratio(matched, reference_count)
    f1 = ratio(2 * matched, candidate_count + reference_count)
    checks: tuple[Check, ...] = ()
    passed = None
    if not lexical:
        passed = matched == candidate_count == reference_count
        checks = (Check(id="all_required_items_match", passed=passed),)
    if f1 is None and lexical:
        raise Unmeasurable("unavailable", "lexical_empty_population")
    return MetricResult(
        metric=identity, normalization=spec.normalization, status="evaluated", score=f1, passed=passed,
        raw_value=f1 if f1 is not None else Decimal(1), unit="ratio" if f1 is not None else "binary",
        direction="higher", checks=checks,
        measures=(("precision", precision), ("recall", recall), ("f1", f1), ("matched", Decimal(matched)),
                  ("predicted_count", Decimal(candidate_count)), ("reference_count", Decimal(reference_count))),
        limitations=extra + (("lexical_similarity_only",) if lexical else ()),
    )


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) * len(b) > MAX_LCS_CELLS:
        raise Unmeasurable("limited", "lcs_work_limit")
    if len(b) > len(a):
        a, b = b, a
    row = [0] * (len(b) + 1)
    for value in a:
        diagonal = 0
        for index, item in enumerate(b, 1):
            previous = row[index]
            row[index] = diagonal + 1 if value == item else max(row[index], row[index - 1])
            diagonal = previous
    return row[-1]


def extraction(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    assert isinstance(reference, ItemsReference)
    try:
        parsed = structured(request.answer)
    except InputLimit:
        raise Unmeasurable("limited", "extraction_input_limit") from None
    except ValueError:
        raise Unmeasurable("invalid_input", "extraction_requires_json_array") from None
    if not isinstance(parsed, list) or any(not isinstance(item, str) or not item.strip() or len(item) > 128 for item in parsed):
        raise Unmeasurable("invalid_input", "extraction_requires_string_items")
    if len(parsed) > 128:
        raise Unmeasurable("limited", "extraction_item_limit")
    if any(not item.strip() for item in reference.expected):
        raise Unmeasurable("invalid_reference", "extraction_reference_blank_item")
    predicted = tuple(normalize(value, spec.normalization) for value in parsed)
    expected = tuple(normalize(value, spec.normalization) for value in reference.expected)
    if reference.semantics == "ordered":
        return _overlap(spec, identity, _lcs(predicted, expected), len(predicted), len(expected), extra=("ordered_items",))
    if reference.semantics == "set":
        a, b = set(predicted), set(expected)
        return _overlap(spec, identity, len(a & b), len(a), len(b), extra=("distinct_items",))
    return _overlap(spec, identity, sum((Counter(predicted) & Counter(expected)).values()),
                    len(predicted), len(expected), extra=("duplicate_sensitive",))


def lexical(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    assert isinstance(reference, TextReference)
    predicted = words(normalize(request.answer, spec.normalization))
    expected = tuple(words(normalize(candidate, spec.normalization)) for candidate in reference.accepted)
    if max(len(predicted), *(len(candidate) for candidate in expected)) > MAX_TOKENS:
        raise Unmeasurable("limited", "token_count_limit")
    if any(not candidate for candidate in expected):
        raise Unmeasurable("invalid_reference", "lexical_reference_without_tokens")
    measurements = []
    for candidate in expected:
        matches = (_lcs(predicted, candidate) if spec.id == "rouge_l"
                   else sum((Counter(predicted) & Counter(candidate)).values()))
        measurements.append((Fraction(2 * matches, len(predicted) + len(candidate)), matches, len(candidate)))
    # Select the highest F1, preserving annotation order for exact ties.
    _, matches, length = max(measurements, key=lambda value: value[0])
    return _overlap(spec, identity, matches, len(predicted), length, lexical=True)
