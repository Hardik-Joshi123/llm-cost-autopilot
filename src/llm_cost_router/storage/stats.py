from datetime import date as dt_date
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_cost_router.models.registry import list_models
from llm_cost_router.storage.db import get_connection


class Stats(BaseModel):
    """Aggregate routing statistics and cost savings summary."""

    model_config = ConfigDict(extra="ignore")

    total_requests: int = Field(default=0, ge=0, description="Total number of logged requests.")
    total_cost_usd: float = Field(default=0.0, ge=0.0, description="Subtotal of recorded cost estimates in USD.")
    unpriced_requests: int = Field(default=0, ge=0, description="Requests omitted from cost and savings estimates.")
    cost_by_tier: dict[str, float] = Field(default_factory=dict, description="Cost breakdown by tier.")
    cost_by_model: dict[str, float] = Field(default_factory=dict, description="Cost breakdown by model ID.")
    baseline_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Baseline cost if all requests used most expensive model."
    )
    savings_usd: float = Field(default=0.0, description="Total savings in USD compared to baseline.")
    savings_pct: float = Field(default=0.0, description="Savings percentage compared to baseline.")


class DailyStat(BaseModel):
    """Daily cost and escalation summary for time series charts."""

    model_config = ConfigDict(extra="ignore")

    date: str = Field(..., description="UTC calendar date string in YYYY-MM-DD format.")
    cost_usd: float = Field(default=0.0, ge=0.0, description="Subtotal of recorded cost estimates for this day.")
    unpriced_requests: int = Field(default=0, ge=0)
    baseline_usd: float = Field(default=0.0, ge=0.0, description="Baseline cost in USD for this day.")
    requests: int = Field(default=0, ge=0, description="Number of requests on this day.")
    escalations: int = Field(default=0, ge=0, description="Number of escalations on this day.")
    escalation_rate: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of requests escalated (0.0 to 1.0)."
    )

    @field_validator("date")
    @classmethod
    def validate_calendar_date(cls, v: str) -> str:
        """Validate that the string represents an actual valid calendar date in YYYY-MM-DD format."""
        if not isinstance(v, str) or len(v) != 10 or v[4] != "-" or v[7] != "-":
            raise ValueError("Date must be in YYYY-MM-DD format.")
        try:
            parsed = dt_date.fromisoformat(v)
        except ValueError:
            raise ValueError(f"Invalid calendar date: '{v}' is not a real date.")
        return parsed.isoformat()


def _priciest_model():
    # "What it would have cost if every request had gone to the priciest
    # registered model instead" - the headline cost-savings comparison.
    return max(list_models(), key=lambda m: m.cost_per_input_token + m.cost_per_output_token)


def compute_stats() -> Stats:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT tier, model_id, cost_usd, input_tokens, output_tokens "
            "FROM request_log WHERE error IS NULL"
        ).fetchall()

    total_requests = len(rows)
    total_cost_usd = 0.0
    cost_by_tier: dict[str, float] = {}
    cost_by_model: dict[str, float] = {}
    total_input_tokens = 0
    total_output_tokens = 0
    unpriced_requests = 0

    for tier, model_id, cost_usd, input_tokens, output_tokens in rows:
        if cost_usd is None:
            unpriced_requests += 1
            continue
        total_cost_usd += cost_usd
        cost_by_tier[str(tier)] = cost_by_tier.get(str(tier), 0.0) + cost_usd
        cost_by_model[model_id] = cost_by_model.get(model_id, 0.0) + cost_usd
        total_input_tokens += input_tokens or 0
        total_output_tokens += output_tokens or 0

    priciest = _priciest_model()
    baseline_cost_usd = (
        total_input_tokens * priciest.cost_per_input_token
        + total_output_tokens * priciest.cost_per_output_token
    )
    savings_usd = baseline_cost_usd - total_cost_usd
    savings_pct = (savings_usd / baseline_cost_usd * 100) if baseline_cost_usd > 0 else 0.0

    return Stats(
        total_requests=total_requests,
        total_cost_usd=total_cost_usd,
        unpriced_requests=unpriced_requests,
        cost_by_tier=cost_by_tier,
        cost_by_model=cost_by_model,
        baseline_cost_usd=baseline_cost_usd,
        savings_usd=savings_usd,
        savings_pct=savings_pct,
    )


def compute_daily_series() -> list[DailyStat]:
    """One row per UTC date (from the ISO timestamp) for the dashboard's
    cost-over-time and escalation-rate-over-time charts."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT timestamp, cost_usd, input_tokens, output_tokens, escalated "
            "FROM request_log WHERE error IS NULL"
        ).fetchall()

    priciest = _priciest_model()
    daily: dict[str, dict] = {}

    for timestamp, cost_usd, input_tokens, output_tokens, escalated in rows:
        date = timestamp[:10]
        bucket = daily.setdefault(
            date, {"cost_usd": 0.0, "baseline_usd": 0.0, "requests": 0, "escalations": 0, "unpriced_requests": 0}
        )
        if cost_usd is None:
            bucket["unpriced_requests"] += 1
        else:
            bucket["cost_usd"] += cost_usd
            bucket["baseline_usd"] += (input_tokens or 0) * priciest.cost_per_input_token + (
                output_tokens or 0
            ) * priciest.cost_per_output_token
        bucket["requests"] += 1
        bucket["escalations"] += escalated or 0

    return [
        DailyStat(
            date=date,
            cost_usd=bucket["cost_usd"],
            unpriced_requests=bucket["unpriced_requests"],
            baseline_usd=bucket["baseline_usd"],
            requests=bucket["requests"],
            escalations=bucket["escalations"],
            escalation_rate=bucket["escalations"] / bucket["requests"] if bucket["requests"] else 0.0,
        )
        for date, bucket in sorted(daily.items())
    ]
