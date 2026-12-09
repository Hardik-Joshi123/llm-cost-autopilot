"""Operator-only configuration for the selective verification workflow."""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.complexity import Level
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.evaluation.contracts import EvaluationCase, Frozen, Identifier, TextReference, Versioned
from llm_cost_router.evaluation.dataset import validate_case
from llm_cost_router.evaluation.judge import JUDGE_METHOD, JudgeSettings
from llm_cost_router.evaluation.parsing import MAX_JSON_CHARS, structured
from llm_cost_router.evaluation.thresholds import Exact, ThresholdPolicy, fingerprint
from llm_cost_router.models.types import ModelConfig

VerificationMode = Literal["legacy", "off", "shadow", "selective"]


def request_digest(body: CompletionRequest) -> str:
    """Match only the exact normalized request explicitly registered by the operator."""
    return sha256(body.model_dump_json().encode()).hexdigest()


class LocalBinding(Frozen):
    case: EvaluationCase
    threshold: ThresholdPolicy
    send_reference: StrictBool = False

    @model_validator(mode="after")
    def valid_binding(self) -> Self:
        validate_case(self.case)
        if self.send_reference and not isinstance(self.case.reference, TextReference):
            raise ValueError("Sending a bound answer requires trusted accepted text.")
        for item in self.threshold.requirements:
            if item.method != JUDGE_METHOD and (
                item.rubric != Versioned(id=self.case.rubric.id, version=self.case.rubric.version)
                or not any(metric.id == item.metric.id and metric.normalization == item.normalization
                           for metric in self.case.rubric.metrics)
            ):
                raise ValueError("A local threshold must match a configured case metric.")
        return self


class VerificationPolicy(Versioned):
    schema_version: Literal["selective-verification-v1"] = "selective-verification-v1"
    timing: Literal["post_delivery"] = "post_delivery"
    default_scope: Literal["required", "optional", "skip"] = "skip"
    required_categories: Annotated[tuple[Category, ...], Field(max_length=14)] = ()
    optional_categories: Annotated[tuple[Category, ...], Field(max_length=14)] = ()
    optional_complexity: Annotated[tuple[Level, ...], Field(max_length=4)] = ("medium", "high")
    reference_categories: Annotated[tuple[Category, ...], Field(max_length=14)] = ()
    allow_stream: StrictBool = False
    max_operations: Annotated[int, Field(strict=True, ge=0, le=2)] = 1
    estimated_ceiling_usd: Annotated[Exact, Field(ge=0)] | None = None
    unknown_cost: Literal["allow", "required_only", "deny"] = "required_only"
    population: Identifier
    judge: JudgeSettings | None = None
    threshold: ThresholdPolicy | None = None
    local_cases: Annotated[tuple[LocalBinding, ...], Field(max_length=12)] = ()

    @model_validator(mode="after")
    def policy_coherent(self) -> Self:
        if any(len(set(values)) != len(values) for values in (
            self.required_categories, self.optional_categories, self.optional_complexity, self.reference_categories,
        )) or set(self.required_categories) & set(self.optional_categories):
            raise ValueError("Verification scopes must be distinct.")
        if self.reference_categories and (self.judge is None or self.judge.reference_model is None or self.max_operations != 2):
            raise ValueError("Reference plans require a reference deployment and two operations.")
        if self.judge is not None and self.max_operations == 0:
            raise ValueError("A judge deployment requires at least one allowed operation.")
        if len({request_digest(row.case.request) for row in self.local_cases}) != len(self.local_cases):
            raise ValueError("Duplicate trusted task binding.")
        if not all(safe_identifier(value) for value in (self.id, self.version, self.population)):
            raise ValueError("Unsafe policy identity.")
        for threshold in (self.threshold, *(row.threshold for row in self.local_cases)):
            if threshold is None:
                continue
            for item in threshold.requirements:
                if item.method != JUDGE_METHOD:
                    if threshold is self.threshold:
                        raise ValueError("Default local requirements need an explicit trusted case binding.")
                    continue
                if self.judge is None or item.rubric != Versioned(id=self.judge.rubric.id, version=self.judge.rubric.version) or not any(
                    dimension.id == item.metric.id for dimension in self.judge.rubric.dimensions
                ):
                    raise ValueError("The configured judge must support every required judge dimension.")
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint(self)

    @property
    def has_mandatory_scope(self) -> bool:
        return bool(self.required_categories or self.default_scope == "required")


def load_policy(path: Path | None, models: Mapping[str, ModelConfig]) -> VerificationPolicy:
    if path is None:
        raise ValueError("Verification policy file required.")
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON_CHARS + 1)
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError("Verification policy exceeds the file size limit.")
    structured(raw.decode("utf-8"))
    policy = VerificationPolicy.model_validate_json(raw)
    if any(binding.case.provenance != "operator-reference-v1" for binding in policy.local_cases):
        raise ValueError("The runtime policy accepts only explicitly operator-attested case references.")
    for name in (policy.judge.model, policy.judge.reference_model) if policy.judge else ():
        if name is not None and (name not in models or not models[name].enabled):
            raise ValueError("Verification policy references an unavailable model.")
    return policy
