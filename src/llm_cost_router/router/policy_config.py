"""Load a bounded, data-only routing policy document at startup."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from llm_cost_router.models.types import ModelConfig
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import Frozen, Identifier

MAX_POLICY_BYTES = 65_536


class PolicyDocument(Frozen):
    version: Literal["routing-policy-document-v1"]
    active_policy: Identifier
    policies: Annotated[tuple[RoutingPolicy, ...], Field(min_length=1, max_length=8)]

    @model_validator(mode="after")
    def valid_selection(self) -> Self:
        ids = {item.id for item in self.policies}
        if len(ids) != len(self.policies) or self.active_policy not in ids:
            raise ValueError("Policy IDs must be unique and the active policy must exist.")
        return self


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate policy field.")
        result[key] = value
    return result


def load_operator_policy(path: Path | None, models: Mapping[str, ModelConfig]) -> RoutingPolicy:
    if path is None:
        raise ValueError("Operator routing policy file is required.")
    with path.open("rb") as source:
        data = source.read(MAX_POLICY_BYTES + 1)
    if len(data) > MAX_POLICY_BYTES:
        raise ValueError("Routing policy file exceeds its size limit.")
    document = PolicyDocument.model_validate(json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields))
    for policy in document.policies:
        if set(policy.allow + policy.deny).difference(models):
            raise ValueError("Routing policy refers to an unknown model alias.")
        allowed = {(models[key].provider, models[key].provider_model_name, models[key].model_revision)
                   for key in policy.allow}
        denied = {(models[key].provider, models[key].provider_model_name, models[key].model_revision)
                  for key in policy.deny}
        if allowed & denied:
            raise ValueError("Routing policy allows and denies the same deployment.")
    return next(policy for policy in document.policies if policy.id == document.active_policy)
