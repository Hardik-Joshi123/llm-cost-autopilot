"""Versioned operator policy for deployment-scoped financial authority."""

from hashlib import sha256
from ipaddress import ip_address
import json
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.ledger_evidence import EvidenceModel

Label = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]
BasisPoints = Annotated[int, Field(strict=True, ge=1, le=10000)]

_PUBLIC = {
    "capacity_unavailable": ("BUDGET_CAPACITY_UNAVAILABLE", 409),
    "budget_unavailable": ("BUDGET_PERIOD_UNAVAILABLE", 503),
    "period_unavailable": ("BUDGET_PERIOD_UNAVAILABLE", 503),
    "price_unavailable": ("BUDGET_PRICE_UNAVAILABLE", 503),
    "estimate_unavailable": ("BUDGET_ESTIMATE_UNAVAILABLE", 503),
    "charge_bound_unavailable": ("BUDGET_CHARGE_BOUND_UNAVAILABLE", 503),
    "unresolved_exposure": ("BUDGET_EXPOSURE_UNRESOLVED", 409),
    "period_reconciliation_required": ("BUDGET_RECONCILIATION_REQUIRED", 503),
}


def public_denial(reason: str) -> BudgetAdmissionError:
    code, status = _PUBLIC.get(reason, ("BUDGET_AUTHORIZATION_UNAVAILABLE", 503))
    return BudgetAdmissionError(reason, error_code=code, http_status=status)


class HardPolicy(EvidenceModel):
    id: Label
    version: Literal["budget-admission-v1"] = "budget-admission-v1"
    guarantee: Literal["reservation", "proven_api_charge_bound"] = "reservation"
    unknown_exposure: Literal["protect_hold", "block_chargeable"] = "protect_hold"
    attest_local_no_cloud: bool = Field(default=False, strict=True)

    @property
    def fingerprint(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()

    def known_local_zero(self, quote: ReservationProposal, loopback: bool) -> bool:
        return self.attest_local_no_cloud and loopback and quote.method == "local_api_zero"

    def validate_quote(self, quote: ReservationProposal, loopback: bool) -> None:
        if (self.guarantee == "proven_api_charge_bound" or quote.method == "local_api_zero") and not self.known_local_zero(quote, loopback):
            raise public_denial("charge_bound_unavailable")


class WarningPolicy(EvidenceModel):
    id: Label
    version: Literal["budget-warnings-v1"] = "budget-warnings-v1"
    spent_bps: tuple[BasisPoints, ...] = Field(default=(), max_length=12)
    commitment_bps: tuple[BasisPoints, ...] = Field(default=(), max_length=12)
    severity: Literal["notice", "warning"] = "warning"

    @model_validator(mode="after")
    def ordered_thresholds(self) -> Self:
        for thresholds in (self.spent_bps, self.commitment_bps):
            if thresholds != tuple(sorted(set(thresholds))):
                raise ValueError("Warning thresholds must be strictly increasing.")
        return self

    @property
    def fingerprint(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()


class BudgetPolicy(EvidenceModel):
    version: Literal["budget-policy-v1"] = "budget-policy-v1"
    scope: Label
    hard: HardPolicy
    warnings: WarningPolicy | None = None
    financial_routing: bool = Field(default=False, strict=True)

    @property
    def fingerprint(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()


def load_policy(path: Path) -> BudgetPolicy:
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate budget policy field.")
        return fields

    with path.open("rb") as handle:
        data = handle.read(32769)
    if len(data) > 32768:
        raise ValueError("Budget policy exceeds the configuration limit.")
    return BudgetPolicy.model_validate(json.loads(data, object_pairs_hook=unique))


def loopback_ollama(origin: str) -> bool:
    try:
        url = urlsplit(origin)
        return url.scheme in ("http", "https") and ip_address(url.hostname or "").is_loopback
    except ValueError:
        return False
