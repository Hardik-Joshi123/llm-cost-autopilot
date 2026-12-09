"""Reproducible evaluation of explicit frozen inputs through the production B11 ranker."""

from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from itertools import combinations
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from llm_cost_router.cost.money import sum_known_amounts
from llm_cost_router.learning.stats import distribution, proportion, residuals
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import Frozen, Identifier, Mode
from llm_cost_router.router.profiles import CandidateProfiles
from llm_cost_router.router.ranking import MAX_CANDIDATES, RankedCandidate, Selection, rank_candidates

Kind = Literal["observed_selected_action", "fully_labeled_fixture", "logged_off_policy"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Cost = Annotated[Decimal, Field(ge=0, le=1_000_000_000, allow_inf_nan=False, max_digits=38, decimal_places=24)]


class Outcome(Frozen):
    identity: ModelIdentity
    available_at: AwareDatetime
    status: Literal["delivered", "withheld", "unavailable"]
    correct: bool | None = None
    operational_success: bool | None = None
    known_usd: Cost | None = None
    complete_usd: Cost | None = None
    adapter_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    provenance: Literal["synthetic", "authorized"]
    quality_method: Identifier | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.complete_usd is not None and self.known_usd != self.complete_usd:
            raise ValueError("Known and complete costs disagree.")
        if self.correct is not None and (self.status != "delivered" or self.quality_method is None):
            raise ValueError("Correctness requires delivered and comparable labels.")
        return self


class ReplayCase(Frozen):
    id: Identifier
    family: Identifier
    task: Identifier
    mode: Mode
    decision_at: AwareDatetime
    features_at: AwareDatetime
    profiles: CandidateProfiles
    legacy: Selection
    observed: ModelIdentity | None = None
    labels: Annotated[tuple[Outcome, ...], Field(max_length=MAX_CANDIDATES)] = ()
    finance_required: bool = False
    finance_at: AwareDatetime | None = None
    allowed_financial: Annotated[tuple[ModelIdentity, ...], Field(max_length=MAX_CANDIDATES)] | None = None

    @model_validator(mode="after")
    def timeline(self) -> Self:
        if self.features_at > self.decision_at:
            raise ValueError("Decision inputs include future features.")
        if self.allowed_financial is not None and (
            not self.finance_required or self.finance_at is None or self.finance_at > self.decision_at
        ):
            raise ValueError("Invalid timing or activation of financial decision inputs.")
        if len(self.profiles.candidates) > MAX_CANDIDATES:
            raise ValueError("Decision inputs exceed the candidate bound.")
        candidates = {item.eligibility.identity for item in self.profiles.candidates}
        if self.allowed_financial is not None and (
            not set(self.allowed_financial) <= candidates or len(set(self.allowed_financial)) != len(self.allowed_financial)
        ):
            raise ValueError("Invalid frozen financial population.")
        if any(label.available_at <= self.decision_at for label in self.labels):
            raise ValueError("Outcome labels must follow the decision.")
        if len({label.identity for label in self.labels}) != len(self.labels) or not {label.identity for label in self.labels} <= candidates:
            raise ValueError("Outcome labels require distinct frozen candidates.")
        for item in self.profiles.candidates:
            predictors = tuple(value for value in (item.cost, *item.latency, item.quality) if value is not None)
            for value in predictors:
                newest = value.evidence.newest_used
                if (value.identity != item.eligibility.identity or (value.evidence.used and newest is None)
                        or (newest is not None and (newest.utcoffset() is None or newest > self.decision_at))):
                    raise ValueError("Prediction evidence is unbound or includes future observations.")
            if any(value.mode != self.mode for value in (*item.latency, item.quality) if value is not None):
                raise ValueError("Prediction evidence has an incompatible execution mode.")
        return self


class Manifest(Frozen):
    version: Literal["offline-policy-v1"] = "offline-policy-v1"
    name: Identifier
    source: Identifier
    provenance: Literal["synthetic", "authorized"]
    mode: Kind
    feature_start: AwareDatetime
    feature_end: AwareDatetime
    outcome_cutoff: AwareDatetime
    baseline: Digest
    cases_sha256: Digest
    pipeline: Literal["candidate-profiles-v1+B11"] = "candidate-profiles-v1+B11"
    label_rule: Identifier
    financial_rule: Literal["static_compatibility_only"] = "static_compatibility_only"

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.feature_start < self.feature_end <= self.outcome_cutoff:
            raise ValueError("Invalid evaluation windows.")
        if self.mode == "fully_labeled_fixture" and self.provenance != "synthetic":
            raise ValueError("Only independently labeled fixtures support complete replay.")
        return self


def fixture_digest(cases: tuple[ReplayCase, ...]) -> str:
    payload = [case.model_dump(mode="json", exclude={"profiles": {"timing"}}) for case in cases]
    return sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


class CaseResult(Frozen):
    id: Identifier
    selection: ModelIdentity | None
    rank_status: str
    support: Literal["supported", "unobserved_action", "missing_label", "no_selection", "financial_unknown"]
    outcome: Outcome | None = None
    financial: Literal["not_required", "fits_static_snapshot", "infeasible", "unknown"]
    failed_checks: tuple[str, ...] = ()


def replay_case(case: ReplayCase, policy: RoutingPolicy, manifest: Manifest) -> CaseResult:
    allowed = case.allowed_financial
    if case.finance_required and allowed is None:
        return CaseResult(id=case.id, selection=None, rank_status="unknown", support="financial_unknown", financial="unknown")

    def permitted(row: RankedCandidate) -> bool:
        return allowed is not None and row.eligibility.identity in allowed

    result = rank_candidates(case.profiles, policy, mode=case.mode, legacy=case.legacy,
                             experimental_synthetic=manifest.provenance == "synthetic",
                             financial_filter=permitted if allowed is not None else None)
    chosen = result.selected.identity if result.selected else None
    financial: Literal["not_required", "fits_static_snapshot", "infeasible", "unknown"] = "not_required"
    if allowed is not None:
        financial = "fits_static_snapshot" if chosen in allowed else "infeasible" if not allowed else "unknown"
    failed = tuple(check.objective for row in result.candidates if row.eligibility.identity == chosen
                   for check in row.constraints if check.state == "failed")
    if chosen is None:
        return CaseResult(id=case.id, selection=None, rank_status=result.status, support="no_selection", financial=financial)
    if manifest.mode == "observed_selected_action" and chosen != case.observed:
        return CaseResult(id=case.id, selection=chosen, rank_status=result.status, support="unobserved_action",
                          financial=financial, failed_checks=failed)
    label = next((label for label in case.labels if label.identity == chosen and label.available_at <= manifest.outcome_cutoff), None)
    return CaseResult(id=case.id, selection=chosen, rank_status=result.status, support="supported" if label else "missing_label",
                      outcome=label, financial=financial, failed_checks=failed)


def _metrics(rows: tuple[CaseResult, ...]) -> dict[str, object]:
    labels = [row.outcome for row in rows if row.outcome is not None]
    delivered = [label for label in labels if label.status == "delivered"]
    correct = sum(label.correct is True for label in delivered)
    incorrect = sum(label.correct is False for label in delivered)
    complete = [label.complete_usd for label in labels if label.complete_usd is not None]
    operational = [label.operational_success for label in labels if label.operational_success is not None]
    return {
        "workload": len(rows), "supported": len(labels), "unsupported": len(rows) - len(labels),
        "support_by_reason": dict(Counter(row.support for row in rows)),
        "selections": dict(Counter(f"{r.selection.provider}:{r.selection.native_model}" for r in rows if r.selection)),
        "delivered": len(delivered), "correct": correct, "incorrect": incorrect,
        "unknown_correctness": len(delivered)-correct-incorrect,
        "withheld": sum(label.status == "withheld" for label in labels),
        "unavailable": sum(label.status == "unavailable" for label in labels),
        "no_selection": sum(row.support == "no_selection" for row in rows),
        "correctness_by_method": {method: proportion(sum(label.correct is True for label in delivered if label.quality_method == method),
                                                   sum(label.correct is not None for label in delivered if label.quality_method == method))
                                  for method in sorted({label.quality_method for label in delivered if label.quality_method})},
        "correct_delivery_coverage": proportion(correct, len(rows)),
        "known_cost_count": sum(label.known_usd is not None for label in labels),
        "complete_cost_count": len(complete), "known_cost_subtotal_usd": sum_known_amounts(label.known_usd for label in labels),
        "complete_subset_usd": sum_known_amounts(complete),
        "financial": dict(Counter(row.financial for row in rows)),
        "latency": distribution([label.adapter_ms for label in labels if label.adapter_ms is not None]),
        "reliability": proportion(sum(outcome is True for outcome in operational), len(operational)),
        "mandatory_constraint_violations": sum(bool(row.failed_checks) for row in rows),
    }


def _paired(before: tuple[CaseResult, ...], after: tuple[CaseResult, ...]) -> dict[str, object]:
    shared = [(a.outcome, b.outcome) for a, b in zip(before, after, strict=True) if a.outcome is not None and b.outcome is not None]
    quality = [(a.correct, b.correct) for a, b in shared if a.correct is not None and b.correct is not None
               and a.quality_method == b.quality_method]
    return {
        "supported": len(shared), "cost_delta_usd": residuals([(a.complete_usd, b.complete_usd) for a, b in shared]),
        "latency_delta_ms": residuals([(Decimal(str(a.adapter_ms)) if a.adapter_ms is not None else None,
                                        Decimal(str(b.adapter_ms)) if b.adapter_ms is not None else None) for a, b in shared]),
        "compatible_quality_pairs": len(quality),
        "improved": sum(a is False and b is True for a, b in quality),
        "worsened": sum(a is True and b is False for a, b in quality),
    }


def evaluate(manifest: Manifest, cases: tuple[ReplayCase, ...], baseline: RoutingPolicy,
             candidates: tuple[RoutingPolicy, ...]) -> dict[str, object]:
    if not 1 <= len(cases) <= 500 or len(candidates) > 5:
        raise ValueError("Offline evaluation exceeds the workload bound.")
    if len({case.id for case in cases}) != len(cases) or len({case.family for case in cases}) != len(cases):
        raise ValueError("Duplicate logical cases would inflate evaluation coverage.")
    if manifest.cases_sha256 != fixture_digest(cases) or manifest.baseline != baseline.fingerprint:
        raise ValueError("Frozen manifest checksum does not match its inputs.")
    if any(not manifest.feature_start <= case.decision_at < manifest.feature_end or
           any(label.provenance != manifest.provenance for label in case.labels) for case in cases):
        raise ValueError("Cases fall outside the frozen manifest population.")
    immutable = baseline.model_dump(exclude={"weights", "id"})
    if any(policy.model_dump(exclude={"weights", "id"}) != immutable for policy in candidates):
        raise ValueError("Candidate policies must preserve the baseline mandatory constraints and units.")
    policies = (baseline, *candidates)
    if len({policy.id for policy in policies}) != len(policies):
        raise ValueError("Offline policies require distinct identities.")
    if manifest.mode == "logged_off_policy":
        return {"manifest": manifest, "status": "unsupported", "reason": "behavior_probabilities_and_overlap_unverified",
                "workload": len(cases), "policy_count": len(policies)}
    results = {policy.id: tuple(replay_case(case, policy, manifest) for case in cases) for policy in policies}
    return {
        "manifest": manifest, "status": "evaluated", "policy_count": len(policies),
        "fingerprints": {policy.id: policy.fingerprint for policy in policies}, "cases": results,
        "metrics": {name: _metrics(rows) for name, rows in results.items()},
        "paired": {f"{a}->{b}": _paired(results[a], results[b]) for a, b in combinations(results, 2)},
    }
