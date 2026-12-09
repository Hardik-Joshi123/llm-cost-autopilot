"""Request-local explanation of the policy that authorized foreground execution."""

from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, model_validator

from llm_cost_router.core.request_context import RequestContext
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.router.prediction_evidence import Frozen
from llm_cost_router.router.ranking import MAX_CANDIDATES, Ranking, Selection

DecisionMode = Literal["shadow", "intelligent"]
Method = Literal["shadow_legacy", "ranking", "legacy_cold_start", "blocked", "unavailable"]
Unavailable = Literal["policy_unavailable", "ranking_unavailable", "explanation_unavailable"]


class RoutingDecision(Frozen):
    version: Literal["routing-decision-v1"] = "routing-decision-v1"
    id: UUID
    request_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    trace_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    at: AwareDatetime
    mode: DecisionMode
    method: Method
    feature_schema: Literal["request-features-v1"] | None
    profile_version: Literal["candidate-profiles-v1"] | None
    legacy: Selection
    hypothetical: Selection | None
    execution_target: Selection | None
    ranking: Ranking | None
    unavailable: Unavailable | None = None
    accounting_id: UUID | None = None
    attempt_id: UUID | None = None
    persistence: Literal["in_process", "durable"] = "in_process"

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        if self.mode == "shadow":
            if self.method != "shadow_legacy" or self.execution_target != self.legacy:
                raise ValueError("Shadow decisions must retain the legacy execution target.")
        elif self.hypothetical is not None or self.execution_target != (self.ranking.selected if self.ranking else None):
            raise ValueError("Intelligent decisions require the actual ranking selection.")
        if self.persistence == "durable":
            if self.accounting_id is None or self.attempt_id is None or self.execution_target is None:
                raise ValueError("Durable decisions require the original accounting attempt.")
        elif self.accounting_id is not None or self.attempt_id is not None:
            raise ValueError("Only durable decisions may carry attempt linkage.")
        labels = [self.request_id, self.trace_id]
        for choice in (self.legacy, self.hypothetical, self.execution_target):
            if choice is not None:
                labels.extend((choice.alias, choice.identity.provider, choice.identity.native_model, choice.identity.revision))
        if self.ranking is not None:
            policy = self.ranking.policy
            if len(self.ranking.candidates) > MAX_CANDIDATES or self.ranking.fingerprint != policy.fingerprint:
                raise ValueError("Invalid persisted ranking evidence.")
            labels.extend((policy.id, *policy.allow, *policy.deny))
            if choice := self.ranking.selected:
                labels.extend((choice.alias, choice.identity.provider, choice.identity.native_model, choice.identity.revision))
            if policy.quality_method is not None:
                method = policy.quality_method
                labels.extend((method.method, method.evaluator, method.reference))
            for row in self.ranking.candidates:
                identity = row.eligibility.identity
                labels.extend((row.eligibility.alias, *row.eligibility.aliases,
                               identity.provider, identity.native_model, identity.revision))
                for value in row.objectives:
                    labels.extend((value.method, value.price_id, value.output_basis, value.evidence_status))
                    if value.price_conditions:
                        labels.extend(value.price_conditions.dimensions)
                    if value.quality_method:
                        labels.extend((value.quality_method.method, value.quality_method.evaluator, value.quality_method.reference))
        if any(value is not None and safe_identifier(value) is None for value in labels):
            raise ValueError("Unsafe identifier in routing decision.")
        return self

    def bind(self, accounting_id: UUID, attempt_id: UUID) -> Self:
        if self.persistence != "in_process":
            raise ValueError("Routing decision is already bound.")
        return type(self).model_validate({
            **self.model_dump(), "accounting_id": accounting_id, "attempt_id": attempt_id, "persistence": "durable",
        })

    def diagnostics(self) -> dict[str, object]:
        rank = self.ranking
        return {
            "decision_id": str(self.id),
            "mode": self.mode,
            "method": self.method,
            "persistence": self.persistence,
            "policy_id": rank.policy.id if rank else None,
            "policy_version": rank.policy.version if rank else None,
            "policy_fingerprint": rank.fingerprint if rank else None,
            "execution_target": self.execution_target.alias if self.execution_target else None,
            "hypothetical": self.hypothetical.alias if self.hypothetical else None,
            "agrees": self.hypothetical.identity == self.execution_target.identity
            if self.hypothetical and self.execution_target else None,
            "rank_status": rank.status if rank else "unavailable",
            "reasons": rank.reason_codes if rank else (self.unavailable or "ranking_unavailable",),
            "candidate_count": len(rank.candidates) if rank else 0,
        }


def make_decision(
    mode: DecisionMode, context: RequestContext, legacy: Selection, ranking: Ranking | None, *,
    feature_schema: Literal["request-features-v1"] | None,
    profile_version: Literal["candidate-profiles-v1"] | None,
    unavailable: Unavailable | None = None,
    identity: UUID | None = None,
) -> RoutingDecision:
    chosen = ranking.selected if ranking else None
    method: Method
    if mode == "shadow":
        method, actual = "shadow_legacy", legacy
    elif ranking is None or ranking.status == "unavailable":
        method, actual = "unavailable", None
    elif ranking.status == "blocked":
        method, actual = "blocked", None
    else:
        method, actual = ("ranking" if ranking.status == "ranked" else "legacy_cold_start"), chosen
    return RoutingDecision(
        id=identity or uuid4(), request_id=context.request_id, trace_id=context.trace_id, at=datetime.now(UTC),
        mode=mode, method=method, legacy=legacy, hypothetical=chosen if mode == "shadow" else None,
        execution_target=actual, ranking=ranking, feature_schema=feature_schema, profile_version=profile_version,
        unavailable=unavailable,
    )
