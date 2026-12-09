"""Comparable point-error metrics for chronological prediction checks."""

from decimal import Decimal, localcontext
from statistics import median

from llm_cost_router.cost.money import sum_known_amounts


def prediction_metrics(rows: list[tuple[Decimal | None, Decimal | None]]) -> dict:
    """Measure only pairs with observed ground truth and an available estimate."""
    with localcontext() as arithmetic:
        arithmetic.prec = 40
        errors = [error for p, actual in rows if p is not None and actual is not None
                  if (error := sum_known_amounts((p, actual.copy_negate()))) is not None]
        n = len(errors)
        eligible = sum(actual is not None for _, actual in rows)
        signed = sum_known_amounts(errors)
        absolute = [error.copy_abs() for error in errors]
        magnitudes = sum_known_amounts(absolute)
        return {
            "total": len(rows), "eligible": eligible, "predicted": n, "coverage": Decimal(n) / eligible if eligible else None,
            "mae": magnitudes / n if n and magnitudes is not None else None,
            "median_absolute_error": median(absolute) if n else None,
            "signed_bias": signed / n if n and signed is not None else None,
            "underprediction_rate": Decimal(sum(e < 0 for e in errors)) / n if n else None,
            "overprediction_rate": Decimal(sum(e > 0 for e in errors)) / n if n else None,
        }
