"""Explicit optional dependency behavior and mandatory failure classifications."""

from pathlib import Path
from typing import Literal

from llm_cost_router.evaluation.contracts import Frozen, Versioned
from llm_cost_router.evaluation.parsing import MAX_JSON_CHARS, structured
from llm_cost_router.evaluation.thresholds import fingerprint

Dependency = Literal["classifier", "prediction", "quality", "ledger", "idempotency", "encryption", "circuit", "publication", "job"]


class Decision(Frozen):
    dependency: Dependency
    action: Literal["heuristic", "use_routing_policy", "keep_pending", "reject", "reconcile"]
    reason: str


class DegradationPolicy(Versioned):
    schema_version: Literal["dependency-degradation-v1"] = "dependency-degradation-v1"
    classifier: Literal["heuristic", "reject"] = "heuristic"
    prediction: Literal["use_routing_policy", "reject"] = "use_routing_policy"

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)

    def resolve(self, dependency: Dependency) -> Decision:
        if dependency == "classifier":
            return Decision(dependency=dependency, action=self.classifier, reason="classifier_unavailable")
        if dependency == "prediction":
            return Decision(dependency=dependency, action=self.prediction, reason="prediction_evidence_unavailable")
        if dependency == "publication":
            return Decision(dependency=dependency, action="keep_pending", reason="publication_unconfirmed")
        if dependency == "job":
            return Decision(dependency=dependency, action="reconcile", reason="provider_exposure_unresolved")
        return Decision(dependency=dependency, action="reject", reason=f"{dependency}_protection_required")


def load_policy(path: Path) -> DegradationPolicy:
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_CHARS + 1)
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError("Degradation policy exceeds its file limit.")
    structured(raw.decode("utf-8"))
    return DegradationPolicy.model_validate_json(raw)
