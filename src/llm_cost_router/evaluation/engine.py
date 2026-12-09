"""Run an explicitly selected local evaluator, independent of the provider path."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter_ns
from types import MappingProxyType

from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.evaluation.contracts import (
    MAX_TEXT, EvaluationInput, EvaluationSummary, MetricResult, MetricSpec, Status, Versioned,
)
from llm_cost_router.observability.telemetry import observed


class Unmeasurable(ValueError):
    def __init__(self, status: Status, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class Metric:
    identity: Versioned
    references: frozenset[str] | None
    execute: Callable[[EvaluationInput, MetricSpec, Versioned], MetricResult]
    semantics: str


class LocalEvaluator:
    identity = Versioned(id="local-reference", version="1")

    def __init__(self, metrics: Mapping[str, Metric], *, evaluator: Versioned | None = None):
        self._metrics = MappingProxyType(dict(metrics))
        self._requested = evaluator or self.identity
        if not all(safe_identifier(value) for value in (self._requested.id, self._requested.version)):
            raise ValueError("Unsafe evaluator identity.")

    def _evaluate(self, request: EvaluationInput, spec: MetricSpec) -> MetricResult:
        metric = self._metrics.get(spec.id)
        identity = metric.identity if metric else Versioned(id=spec.id)
        start = perf_counter_ns()
        try:
            if self._requested != self.identity:
                raise Unmeasurable("unsupported", "evaluator_unsupported")
            if metric is None:
                raise Unmeasurable("unsupported", "metric_unsupported")
            if len(request.answer) > MAX_TEXT:
                raise Unmeasurable("limited", "answer_limit")
            if request.outcome == "blocked":
                raise Unmeasurable("not_applicable", "response_blocked")
            if request.outcome in ("non_text", "no_candidates"):
                raise Unmeasurable("not_applicable", "response_without_text")
            if request.outcome in ("incomplete", "unknown") or (request.outcome == "truncated" and spec.id not in ("token_f1", "rouge_l")):
                raise Unmeasurable("incomplete", "incomplete_response")
            reference = request.case.reference
            if metric.references is not None:
                if reference is None:
                    raise Unmeasurable("unavailable", "reference_missing")
                if reference.type not in metric.references:
                    raise Unmeasurable("invalid_reference", "reference_type_incompatible")
            result = metric.execute(request, spec, identity)
        except Unmeasurable as exc:
            result = MetricResult(metric=identity, normalization=spec.normalization, status=exc.status, reason=exc.reason)
        except Exception:
            result = MetricResult(metric=identity, normalization=spec.normalization, status="evaluation_error", reason="metric_failure")
        return result.model_copy(update={"duration_ns": perf_counter_ns() - start})

    @observed("quality.local", lambda value: {"evaluated": "completed", "partial": "partial"}.get(value.status, "unavailable"))
    def evaluate(self, request: EvaluationInput) -> EvaluationSummary:
        case = request.case
        metrics = tuple(self._evaluate(request, spec) for spec in case.rubric.metrics)
        statuses = {item.status for item in metrics}
        evaluated = sum(item.status == "evaluated" for item in metrics)
        limits = tuple(dict.fromkeys((
            *(("partial_response",) if request.outcome in ("truncated", "incomplete") else ()),
            *(item.reason for item in metrics if item.reason),
            *(reason for item in metrics for reason in item.limitations),
        )))
        if evaluated == len(metrics) and request.outcome not in ("truncated", "incomplete"):
            state = "evaluated"
        elif evaluated:
            state = "partial"
        else:
            state = next((value for value in ("evaluation_error", "invalid_reference", "invalid_input") if value in statuses),
                         "unavailable")
        return EvaluationSummary(
            id=request.id, case_id=case.id, category=case.category, category_source=case.category_source, language=case.language,
            evaluator=self._requested, dataset=case.dataset, rubric=Versioned(id=case.rubric.id, version=case.rubric.version),
            status=state, reference="provided" if case.reference is not None else "missing",
            reference_type=case.reference.type if case.reference is not None else None, outcome=request.outcome,
            metrics=metrics, requested=len(metrics), evaluated=evaluated, limitations=limits,
            failed_checks=tuple(
                f"{item.metric.id}.{check.id}" for item in metrics for check in item.checks if not check.passed
            ),
            provenance=request.provenance, population=request.population, mode=request.mode, actual_model=request.actual_model,
            observed_at=request.observed_at, request_id=request.request_id, trace_id=request.trace_id,
            accounting_id=request.accounting_id, attempt_id=request.attempt_id,
        )
