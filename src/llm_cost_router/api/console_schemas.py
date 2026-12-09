"""OpenAPI contracts for bounded console read projections."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from llm_cost_router.budget.allocation import Attribution
from llm_cost_router.cost.aggregation import RequestCostSummary
from llm_cost_router.cost.ledger_evidence import NativeUsage
from llm_cost_router.router.decision import RoutingDecision


class FinanceView(BaseModel):
    currency: str
    known_usd: str | None
    complete_usd: str | None
    protected_usd: str | None
    known_cost_attempts: int
    incomplete_attempts: int
    unattributed_attempts: int
    corrected_attempts: int
    by_provider: dict[str, str]
    by_reported_model: dict[str, str]
    by_purpose: dict[str, str]


class CostBucket(FinanceView):
    at: datetime


class ModelCost(FinanceView):
    provider: str
    requested: str
    reported: str | None
    attempts: int


class PurposeCost(FinanceView):
    purpose: str
    attempts: int


class CostView(FinanceView):
    start: datetime
    end: datetime
    requests: int
    attempts: int
    series: list[CostBucket]
    models: list[ModelCost]
    purposes: list[PurposeCost]


class RequestRow(BaseModel):
    id: UUID
    created_at: datetime
    attempts: int
    closed: bool
    verification: str
    task: str | None
    delivery: str | None
    financial_denial: str | None


class RequestList(BaseModel):
    items: list[RequestRow]
    more: bool


class AttemptSignals(BaseModel):
    native_usage: NativeUsage | None
    outcome: str | None
    error_code: str | None
    latency_ms: float | None


class AttemptRow(BaseModel):
    id: UUID
    sequence: int
    predecessor: UUID | None
    purpose: str
    provider: str
    requested_model: str
    status: str
    created_at: datetime
    dispatched_at: datetime | None
    finalized_at: datetime | None
    evidence: AttemptSignals | None
    attribution: Attribution | None
    reservation: str | None


class RequestDetail(BaseModel):
    id: UUID
    request_id: str
    trace_id: str
    decision_id: UUID | None
    settlement: RequestCostSummary
    created_at: datetime
    closed: bool
    verification: str
    answer: UUID | None
    delivery: str | None
    financial_denial: str | None
    financial: FinanceView
    attempts: list[AttemptRow]


class Adaptation(BaseModel):
    version: UUID
    experiment: UUID | None
    source: str
    origin: str
    fingerprint: str
    revision: int
    cutoff: datetime
    task: str
    complexity: str
    static: str | None
    selected: str | None
    adjustments: list[dict[str, object]]


class RoutingRow(BaseModel):
    decision: RoutingDecision
    dispatched_at: datetime | None
    status: str
    adaptive: Adaptation | None


class RoutingView(BaseModel):
    items: list[RoutingRow]
    more: bool


class DiagnosticRow(BaseModel):
    objective: str
    matched: int
    missing: int
    mae: str | None
    bias: str | None


class DiagnosticView(BaseModel):
    origin: str
    requests: int
    decisions: int
    items: list[DiagnosticRow]


class QualityGroup(BaseModel):
    method: str
    metric: str
    evaluator: str
    rubric: str
    reference: str | None
    population: str
    provenance: str
    scale: tuple[int, int]
    evaluated: int
    correct: int
    incorrect: int
    scores: list[str] | None = None


class FeedbackSummary(BaseModel):
    source: str
    metric: str
    value: str
    count: int


class QualityView(BaseModel):
    origin: str
    requested: int
    delivered: int
    replacements: int
    groups: list[QualityGroup]
    feedback_permitted: bool
    feedback: list[FeedbackSummary]


class WarningRow(BaseModel):
    id: UUID
    metric: str
    threshold_bps: int
    severity: str
    at: datetime


class AdmissionRow(BaseModel):
    id: UUID
    request: UUID | None
    result: str
    reason: str | None
    at: datetime


class BudgetRow(BaseModel):
    id: UUID
    start: datetime
    end: datetime
    capacity: str
    settled: str
    reserved: str
    exposed: str
    available: str
    blocked: bool
    pending_warnings: int
    warnings: list[WarningRow]
    decisions: list[AdmissionRow]
    more_decisions: bool


class BudgetView(BaseModel):
    items: list[BudgetRow]
    more: bool


class ProviderEvidence(BaseModel):
    provider: str
    status: str
    count: int
    latest_dispatch: datetime | None


class LatencyView(BaseModel):
    samples: int
    median: float | None
    p95: float | None


class RegistryView(BaseModel):
    native: str
    revision: str | None
    context_tokens: int | None
    output_tokens: int | None


class ProviderView(BaseModel):
    configured: list[str]
    evidence: list[ProviderEvidence]
    evidence_permitted: bool
    latency: dict[str, LatencyView]
    latency_bounded: bool
    registry: dict[str, RegistryView]


class PolicyRow(BaseModel):
    revision: int
    version_id: UUID
    previous_id: UUID | None
    action: str
    at: datetime


class PolicyView(BaseModel):
    available: bool
    items: list[PolicyRow]


class ExperimentRow(BaseModel):
    id: UUID
    request: UUID
    mode: str
    dispatch: str
    delivery: str | None
    financial_denial: str | None
    control_version: UUID
    candidate_version: UUID | None
    original: UUID | None
    delivered: UUID | None
    known_request_usd: str | None
    complete_request_usd: str | None


class ExperimentView(BaseModel):
    items: list[ExperimentRow]


class AuditRow(BaseModel):
    id: UUID
    at: datetime
    event: str
    result: str


class AuditView(BaseModel):
    available: bool
    items: list[AuditRow]
