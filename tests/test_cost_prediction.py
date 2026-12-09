from datetime import timedelta
from decimal import Decimal
from unittest.mock import patch

from llm_cost_router.cost.estimation import EstimateAssumptions, estimate_cost
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.router.cost_prediction import predict_cost
from llm_cost_router.router.prediction_evidence import Cohort, OutputObservation
from llm_cost_router.router.prediction_metrics import prediction_metrics
from test_prediction_evidence import CONTEXT, KEY, NOW, cohort, observation
from test_pricing_registry import record

MODEL = MODEL_REGISTRY["gpt-4o-mini"].model_copy(update={"model_revision": KEY.revision})
PRICE = record(native_model=KEY.native_model, revision=KEY.revision, effective_from=NOW - timedelta(days=7),
               rates={"standard_input": "4.0000000000000000001", "standard_output": "8", "cached_input": "1"})


def run(*rows, input_tokens=1000, max_tokens=None, registry=PricingRegistry(records=(PRICE,)), cache=None, task=None, model=MODEL):
    request = ProviderRequest(model=model.provider_model_name, prompt="A private synthetic prompt", max_tokens=max_tokens)
    with patch("socket.socket", side_effect=AssertionError("network")):
        return predict_cost(model, request, input_tokens, cohort(*rows), registry=registry, context=CONTEXT, at=NOW,
                            task=task, hypothetical_cached_input_tokens=cache)


def test_foreground_and_b05_scenario_exact_parity():
    result = run(max_tokens=200)
    baseline = estimate_cost(MODEL, ProviderRequest(model=KEY.native_model, prompt="unused", max_tokens=200),
                             registry=PricingRegistry(records=(PRICE,)), context=CONTEXT, at=NOW,
                             revision=KEY.revision, assumptions=EstimateAssumptions(estimated_input_tokens=1000))
    assert result.foreground_estimate == baseline.total == Decimal("0.0056000000000000000001")
    assert result.scenario_output_tokens == 200 and result.predicted_output_tokens is None
    assert result.pricing_status == "resolved" and result.price_record_id == PRICE.id
    assert result.scope == "foreground_generation_supported_token_charges" and result.request_total_estimate is None
    assert result.cache_scenario == "no_cache" and "private synthetic" not in result.model_dump_json()


def test_synthetic_median_standard_token_scope_and_censoring():
    learned = [observation(OutputObservation, i, standard_output_tokens=n) for i, n in enumerate((0, 20, 40, 60, 100), start=1)]
    excluded = [
        observation(OutputObservation, 10, standard_output_tokens=900, outcome="truncated"),
        observation(OutputObservation, 11, outcome="timeout"),
        observation(OutputObservation, 12, standard_output_tokens=450, output_control_tokens=450),
        observation(OutputObservation, 13, standard_output_tokens=999, censored=True),
        observation(OutputObservation, 0, standard_output_tokens=600),
    ]
    result = run(*learned, *excluded)
    assert result.status == "synthetic" and result.predicted_output_tokens == 40 and result.scenario_output_tokens is None
    assert result.evidence.origin == "synthetic" and result.evidence.used == 5 and result.evidence.not_yet_observed == 1
    assert result.evidence.filtered == 4 and result.evidence.missing_values == 1
    assert result.foreground_estimate == Decimal("0.0043200000000000000001")
    cap = run(*learned, max_tokens=15)
    assert cap.predicted_output_tokens is None and cap.scenario_output_tokens == 15
    assert "current_cap_below_historical_median" in cap.limitations


def test_unknown_pricing_independent_of_observed_output_and_cache_scenarios():
    samples = [observation(OutputObservation, i, standard_output_tokens=0) for i in range(1, 6)]
    unresolved = run(*samples, registry=PricingRegistry(records=()))
    assert unresolved.predicted_output_tokens == 0 and unresolved.foreground_estimate is None
    assert unresolved.known_subtotal is None and unresolved.pricing_status == "unknown_model_price"
    conditional = run(*samples, cache=100)
    assert conditional.assumed_cached_input_tokens == 100 and conditional.cache_scenario == "hypothetical_read"
    assert conditional.foreground_estimate == Decimal("0.00370000000000000000009")
    late = run(registry=PricingRegistry(records=(PRICE.model_copy(update={"effective_until": NOW}),)))
    assert late.pricing_status == "outside_effective_interval" and late.foreground_estimate is None


def test_exact_segment_fallback_and_unknown_input_or_output():
    data = [observation(OutputObservation, i, standard_output_tokens=i * 10, task="reasoning", input_size="medium")
            for i in range(1, 6)]
    assert run(*data, task="reasoning").predicted_output_tokens == 30
    broader = run(*data, task="translation")
    assert broader.evidence.used == 0 and broader.output_method == "b05_model_cap"
    no_input = run(*data, input_tokens=None, task="reasoning")
    assert no_input.input_tokens is None and no_input.foreground_estimate is None
    assert "input_estimate_unavailable" in no_input.limitations
    no_output = run(model=MODEL.model_copy(update={"max_output_tokens": None}))
    assert no_output.output_method == "unknown" and no_output.foreground_estimate is None and no_output.known_subtotal is not None
    cold = predict_cost(MODEL, ProviderRequest(model=KEY.native_model, prompt="Hi"), 8, Cohort("source_unavailable"),
                        registry=PricingRegistry(records=()), context=CONTEXT, at=NOW)
    assert "source_unavailable" in cold.limitations


def test_exact_decimal_evaluation_metrics_and_coverage():
    outcome = prediction_metrics([(Decimal(4), Decimal(0)), (Decimal(2), Decimal(4)), (None, Decimal(3)), (None, None)])
    assert outcome["coverage"].quantize(Decimal("0.0001")) == Decimal("0.6667")
    assert (outcome["eligible"], outcome["predicted"], outcome["mae"], outcome["signed_bias"]) == (
        3, 2, Decimal(3), Decimal(1),
    )
    assert outcome["median_absolute_error"] == Decimal(3)
    assert outcome["underprediction_rate"] == outcome["overprediction_rate"] == Decimal("0.5")
    unavailable = prediction_metrics([(None, Decimal(0))])
    assert unavailable["coverage"] == 0 and unavailable["mae"] is None
