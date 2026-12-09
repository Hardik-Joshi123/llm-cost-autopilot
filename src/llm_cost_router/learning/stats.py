"""Bounded descriptive statistics for observational evidence."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import ceil, sqrt

MINIMUM = 20


@dataclass(frozen=True)
class Proportion:
    successes: int
    samples: int
    observed: float | None
    wilson95: tuple[float, float] | None
    sufficient: bool


def proportion(successes: int, samples: int) -> Proportion:
    if not 0 <= successes <= samples:
        raise ValueError("Invalid observational denominator.")
    if samples == 0:
        return Proportion(0, 0, None, None, False)
    observed = successes / samples
    z = 1.959963984540054
    denominator = 1 + z**2 / samples
    center = (observed + z**2 / (2 * samples)) / denominator
    radius = z * sqrt(observed * (1 - observed) / samples + z**2 / (4 * samples**2)) / denominator
    return Proportion(successes, samples, observed, (max(0, center - radius), min(1, center + radius)), samples >= MINIMUM)


@dataclass(frozen=True)
class Distribution:
    samples: int
    median: float | None
    p95: float | None


def distribution(values: list[float]) -> Distribution:
    rows = sorted(values)
    count = len(rows)
    if count < MINIMUM:
        return Distribution(count, None, None)
    middle = (rows[(count - 1) // 2] + rows[count // 2]) / 2
    return Distribution(count, middle, rows[ceil(.95 * count) - 1])


@dataclass(frozen=True)
class Residuals:
    matched: int
    missing: int
    signed: tuple[Decimal, ...]
    absolute_sum: Decimal
    signed_sum: Decimal
    mae: Decimal | None
    bias: Decimal | None
    rmse: Decimal | None


def residuals(pairs: list[tuple[Decimal | None, Decimal | None]]) -> Residuals:
    with localcontext() as context:
        context.prec = 50
        errors = tuple(actual - predicted for predicted, actual in pairs if predicted is not None and actual is not None)
        absolute = sum(map(abs, errors), Decimal(0))
        signed = sum(errors, Decimal(0))
        n = len(errors)
        return Residuals(n, len(pairs) - n, errors, absolute, signed, absolute / n if n else None,
                         signed / n if n else None, (sum(x*x for x in errors) / Decimal(n)).sqrt() if n else None)
