from decimal import Decimal

from llm_cost_router.benchmarking.verification import _compared, worked_cost_example


def test_financial_example_distinguishes_unknown_amount_and_complete_savings():
    example = worked_cost_example()
    assert (example["full"], example["selective"], example["difference"]) == tuple(
        Decimal(value) for value in ("1.400", "0.500", "0.900")
    )
    assert example["percent_reduction"].quantize(Decimal(".01")) == Decimal("64.29")
    assert example["one_unknown"] == {
        "known_subtotal": Decimal("0.496"), "complete_total": None, "full_population_savings": None,
    }


def test_financial_comparison_omits_an_unpriced_pair_from_full_comparison():
    complete = {"status": "complete", "currency": "USD", "scope": "request_api_token_charges", "total": "0.014"}
    partial = {"status": "partial", "currency": "USD", "scope": "request_api_token_charges", "total": None}
    result = _compared(
        [{"case": "first", "accounting": complete}, {"case": "second", "accounting": complete}],
        [{"case": "first", "accounting": {**complete, "total": "0.005"}}, {"case": "second", "accounting": partial}],
    )
    assert result["matched_complete"] == 1 and result["requested"] == 2
    assert not result["complete_population_available"] and result["difference"] == Decimal("0.009")
