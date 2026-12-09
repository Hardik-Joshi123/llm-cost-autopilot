from decimal import Decimal

from llm_cost_router.benchmarking.recovery import worked_cost


def test_worked_recovery_cost_never_counts_unknown_as_zero():
    comparison = worked_cost()
    assert comparison["conditional"] == Decimal("0.280")
    assert comparison["always"] == Decimal("1.000")
    assert comparison["difference"] == Decimal("0.720")
    assert comparison["known_if_one_judge_missing"] == Decimal("0.278")
    assert comparison["savings_if_one_judge_missing"] is None
