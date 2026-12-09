"""Narrow authenticated financial inspection and selected-answer feedback."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict

from llm_cost_router.auth.administration import TenantAdmin, TenantAllocation
from llm_cost_router.auth.identity import RequestPrincipal
from llm_cost_router.auth.permissions import OwnedResourceUnavailable
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.learning.feedback import Feedback, Metric, Observation, Reason

tenant_router = APIRouter()


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: UUID
    metric: Metric
    value: Literal["positive", "negative"]
    reason: Reason = "other"
    supersedes: UUID | None = None


def _admin(request: Request) -> TenantAdmin:
    runtime: TenantRuntime | None = getattr(request.app.state, "tenant_runtime", None)
    actor: RequestPrincipal | None = getattr(request.state, "principal", None)
    if runtime is None or actor is None:
        raise OwnedResourceUnavailable()
    return TenantAdmin(runtime, actor)


@tenant_router.get("/v1/usage", response_model=TenantAllocation)
def usage(request: Request, limit: Annotated[int, Query(ge=1, le=1000)] = 500,
          start: datetime | None = None, end: datetime | None = None) -> TenantAllocation:
    return _admin(request).usage(limit=limit, start=start, end=end)


@tenant_router.get("/v1/requests/{identity}")
def accounting(identity: UUID, request: Request) -> dict[str, object]:
    return _admin(request).request(identity)


@tenant_router.post("/v1/requests/{identity}/feedback", response_model=Observation)
def feedback(identity: UUID, body: FeedbackInput, request: Request) -> Observation:
    return _admin(request).feedback(Feedback(request=identity, **body.model_dump()))
