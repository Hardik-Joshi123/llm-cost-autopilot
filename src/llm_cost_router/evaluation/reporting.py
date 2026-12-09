"""Coverage-aware summaries for compatible evaluation populations."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from decimal import ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Any

from llm_cost_router.evaluation.contracts import EvaluationSummary, MetricResult
from llm_cost_router.evaluation.text_metrics import as_decimal, ratio


def _counts(summaries: Iterable[EvaluationSummary]) -> dict[str, int]:
    counts = Counter(row.status for row in summaries)
    return {
        "requested": sum(counts.values()), "with_measurements": counts["evaluated"] + counts["partial"],
        "fully_evaluated": counts["evaluated"], "partially_evaluated": counts["partial"], "unavailable": counts["unavailable"],
        "invalid_reference": counts["invalid_reference"], "invalid_input": counts["invalid_input"],
        "evaluation_error": counts["evaluation_error"],
    }


def _distribution(rows: Sequence[MetricResult]) -> dict[str, Any]:
    scores = sorted(row.score for row in rows if row.score is not None)
    median = None
    if scores:
        middle = len(scores) // 2
        with localcontext() as precise:
            precise.prec = 40
            precise.rounding = ROUND_HALF_EVEN
            median = scores[middle] if len(scores) % 2 else (scores[middle] + scores[middle - 1]) / 2
    checks = Counter(row.passed for row in rows if row.passed is not None)
    return {
        "scored": len(scores), "min": scores[0] if scores else None, "median": median, "max": scores[-1] if scores else None,
        "passed": checks[True], "failed": checks[False],
    }


def aggregate(summaries: Sequence[EvaluationSummary]) -> dict[str, Any]:
    by_category: dict[str, list[EvaluationSummary]] = defaultdict(list)
    by_language: dict[str, list[EvaluationSummary]] = defaultdict(list)
    by_metric: dict[tuple[str, str, str, str, str, str], list[MetricResult]] = defaultdict(list)
    methods: dict[tuple[str, str, str, str, str, str], dict[tuple[str, str, bool], list[MetricResult]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in summaries:
        by_category[row.category].append(row)
        by_language[row.language].append(row)
        for metric in row.metrics:
            key = row.evaluator.id, row.evaluator.version, metric.metric.id, metric.metric.version, row.dataset.id, row.dataset.version
            by_metric[key].append(metric)
            norm = metric.normalization
            methods[key][(norm.version, norm.whitespace, norm.case_fold)].append(metric)
    return {
        "coverage": _counts(summaries),
        "categories": {key: _counts(rows) for key, rows in sorted(by_category.items())},
        "languages": {key: _counts(rows) for key, rows in sorted(by_language.items())},
        "rubrics": sorted({(row.rubric.id, row.rubric.version) for row in summaries}),
        "references": dict(Counter(row.reference for row in summaries)),
        "metrics": [
            {
                "evaluator": {"id": key[0], "version": key[1]}, "metric": {"id": key[2], "version": key[3]},
                "dataset": {"id": key[4], "version": key[5]},
                "requested": len(rows), "statuses": dict(Counter(row.status for row in rows)),
                "distributions": [
                    {"normalization": {"version": version, "whitespace": space, "case_fold": fold}, **_distribution(group)}
                    for (version, space, fold), group in sorted(methods[key].items())
                ],
            }
            for key, rows in sorted(by_metric.items())
        ],
    }


def classification_report(pairs: Sequence[tuple[str, str | None]], *, labels: Sequence[str] = ()) -> dict[str, Any]:
    """Aggregate explicit known reference labels and bounded predictions for a single closed task."""
    expected_counts = Counter(expected for expected, _ in pairs)
    predicted_counts = Counter(predicted for _, predicted in pairs)
    matches = Counter(expected for expected, predicted in pairs if expected == predicted)
    classes = {}
    f1_values = []
    known_labels = set(labels) | set(expected_counts) | {label for label in predicted_counts if label is not None}
    for label in sorted(known_labels):
        support = expected_counts[label]
        correct = matches[label]
        denominator = support + predicted_counts[label]
        f1 = ratio(2 * correct, denominator)
        if support:
            f1_values.append(Fraction(2 * correct, denominator))
        classes[label] = {
            "support": support, "precision": ratio(correct, predicted_counts[label]),
            "recall": ratio(correct, support), "f1": f1,
        }
    return {
        "evaluated": len(pairs), "accuracy": ratio(sum(matches.values()), len(pairs)),
        "macro_f1": as_decimal(sum(f1_values, Fraction(0)) / len(f1_values)) if f1_values else None,
        "unmapped_predictions": predicted_counts[None], "classes": classes,
    }
