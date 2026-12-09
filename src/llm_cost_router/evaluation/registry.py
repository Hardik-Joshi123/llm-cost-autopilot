"""Fixed deterministic metric registry and production-safe local entry point."""

from types import MappingProxyType

from llm_cost_router.evaluation.contracts import Versioned
from llm_cost_router.evaluation.engine import LocalEvaluator, Metric
from llm_cost_router.evaluation.specifications import RULES
from llm_cost_router.evaluation.structured_metrics import constraints, json_metric, python_static, unsupported
from llm_cost_router.evaluation.text_metrics import exact, extraction, lexical, number

_CALLBACKS = {
    "exact": exact, "classification": exact, "numeric": number, "extraction": extraction,
    "token_f1": lexical, "rouge_l": lexical, "json_syntax": json_metric, "json_structure": json_metric,
    "json_content": json_metric, "constraints": constraints, "python_static": python_static,
    "semantic": unsupported, "functional": unsupported,
}

METRICS = MappingProxyType({
    name: Metric(Versioned(id=name, version="1"), spec.references, _CALLBACKS[name], spec.semantics)
    for name, spec in RULES.items()
})

LOCAL_EVALUATOR = LocalEvaluator(METRICS)
