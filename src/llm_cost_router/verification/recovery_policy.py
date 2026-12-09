"""Bounded, operator-controlled quality recovery for completion responses."""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.evaluation.contracts import Identifier, Versioned
from llm_cost_router.evaluation.parsing import MAX_JSON_CHARS, structured
from llm_cost_router.evaluation.thresholds import Exact, fingerprint
from llm_cost_router.models.types import ModelConfig


class RecoveryPolicy(Versioned):
    schema_version: Literal["quality-recovery-v1"] = "quality-recovery-v1"
    candidates: Annotated[tuple[Identifier, ...], Field(max_length=8)] = ()
    scopes: Annotated[tuple[Category, ...], Field(max_length=14)] = ()
    allow_cross_provider: StrictBool = False
    allow_context_unknown: StrictBool = True
    allow_indeterminate: StrictBool = False
    required: StrictBool = False
    replacement: StrictBool = True
    failure: Literal["retain", "withhold"] = "retain"
    stream: Literal["post_delivery", "reject"] = "post_delivery"
    alternative_evaluation: Literal["local_only", "local_or_direct"] = "local_only"
    max_operations: Annotated[int, Field(strict=True, ge=0, le=4)] = 2
    ceiling_usd: Annotated[Exact, Field(ge=0)] | None = None
    unknown_cost: Literal["allow", "deny"] = "deny"

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if len(set(self.candidates)) != len(self.candidates) or len(set(self.scopes)) != len(self.scopes):
            raise ValueError("Recovery candidates and task scope must be unique.")
        if self.required and self.failure != "withhold":
            raise ValueError("Required quality uses fail-closed delivery.")
        if self.required and self.stream != "reject":
            raise ValueError("Required pre-delivery quality cannot use ordinary streaming.")
        if not all(safe_identifier(value) for value in (self.id, self.version, *self.candidates)):
            raise ValueError("Unsafe recovery policy identity.")
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)


def load_recovery_policy(path: Path | None, models: Mapping[str, ModelConfig]) -> RecoveryPolicy:
    if path is None:
        raise ValueError("Recovery policy file is required.")
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_CHARS + 1)
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError("Recovery policy exceeds its file limit.")
    structured(raw.decode("utf-8"))
    policy = RecoveryPolicy.model_validate_json(raw)
    if set(policy.candidates).difference(models):
        raise ValueError("Recovery policy references an unknown deployment.")
    return policy
