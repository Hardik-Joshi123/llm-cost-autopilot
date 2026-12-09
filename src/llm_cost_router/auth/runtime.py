"""Construct scoped repositories from verified request or durable worker identity."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.auth.identity import IdentityStore, RequestPrincipal, project_scope
from llm_cost_router.auth.audit import SecurityAudit
from llm_cost_router.auth.ownership import LedgerAuthority
from llm_cost_router.auth.permissions import AccessDenied
from llm_cost_router.auth.secrets import EncryptionSettings
from llm_cost_router.budget.policy import load_policy, loopback_ollama
from llm_cost_router.cost.budget import Budgets, check_schema as check_budget_schema
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord, ExperimentRecord, PolicyPointer
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.identity_models import ApiCredential, Membership, Organization, Principal, Project, ProjectRole, RequestOwner
from llm_cost_router.database.session import get_db_session
from llm_cost_router.learning.feedback import LearningStore, Scope, check_schema as check_learning_schema
from llm_cost_router.learning.registry import PolicyRegistry
from llm_cost_router.learning.runtime import AdaptiveRuntime
from llm_cost_router.models.registry import MODEL_REGISTRY

if TYPE_CHECKING:
    from llm_cost_router.settings import Settings
    from llm_cost_router.router.policy import RoutingPolicy


@dataclass(frozen=True)
class ProjectServices:
    ledger: ProviderCallLedger
    learning: LearningStore
    registry: PolicyRegistry | None


class TenantRuntime:
    def __init__(self, sessions: sessionmaker[Session], cfg: "Settings", baseline: "RoutingPolicy | None") -> None:
        if (not cfg.provider_ledger_enabled or cfg.budget_mode != "guarded" or cfg.budget_scope is not None
                or cfg.learning_scope is not None or cfg.routing_experiment_id is not None
                or cfg.request_idempotency_mode == "isolated" or cfg.candidate_evidence_file is not None
                or cfg.background_job_mode == "durable" and cfg.job_idempotency_mode != "guarded"
                or cfg.versioned_routing_enabled and (cfg.routing_mode != "intelligent" or baseline is None)):
            raise ValueError("Tenant mode requires scoped financial, learning and replay authority.")
        audited = cfg.security_audit_enabled or cfg.is_production
        self.identity, self.cfg, self.baseline = IdentityStore(sessions, audit_enabled=audited), cfg, baseline
        self.audit = SecurityAudit(sessions) if audited else None
        self.encryption = EncryptionSettings.load(cfg)
        self.template = load_policy(cfg.budget_policy_file) if cfg.budget_policy_file else None
        if self.template and self.template.financial_routing and cfg.routing_mode != "intelligent":
            raise ValueError("Financial routing requires intelligent routing.")

    def check_schema(self) -> None:
        sessions = self.identity.sessions
        with get_db_session(sessions) as session:
            for model in (Organization, Project, Principal, Membership, ProjectRole, ApiCredential, RequestOwner,
                          AdaptiveDecisionRecord, ExperimentRecord, PolicyPointer):
                session.execute(select(model).limit(0))
        check_budget_schema(sessions)
        check_learning_schema(sessions)
        if self.audit is not None:
            self.audit.check_schema()

    def budgets(self, scope: str) -> Budgets:
        return Budgets(self.identity.sessions, scope,
                       policy=self.template.model_copy(update={"scope": scope}) if self.template else None,
                       local_loopback=loopback_ollama(self.cfg.ollama_base_url))

    def services(self, actor: RequestPrincipal) -> ProjectServices:
        scope = Scope(deployment=actor.scope)
        repo = self.budgets(scope.deployment)
        learning = LearningStore(self.identity.sessions, scope, origin=self.cfg.learning_provenance)
        registry = PolicyRegistry(self.identity.sessions, scope, self.baseline, MODEL_REGISTRY,
                                  finance=repo.policy.fingerprint if repo.policy else None) if self.baseline is not None else None
        ledger = ProviderCallLedger(self.identity.sessions, budgets=repo, tenant=LedgerAuthority(self.identity, actor=actor))
        return ProjectServices(ledger, learning, registry)

    def adaptive(self, services: ProjectServices) -> AdaptiveRuntime | None:
        if not self.cfg.versioned_routing_enabled:
            return None
        if services.registry is None:
            raise AccessDenied()
        registry = services.registry
        with get_db_session(self.identity.sessions) as session:
            # Only a single started, un-stopped experiment can be selected
            # automatically. B21 then fences it by control version and expiry.
            ids = tuple(session.scalars(select(ExperimentRecord.id).where(
                ExperimentRecord.scope == registry.scope.deployment,
                ExperimentRecord.started_at.is_not(None), ExperimentRecord.stopped_at.is_(None),
            ).limit(2)))
        experiment = ids[0] if len(ids) == 1 else None
        def authorize(session: Session, request_id: UUID) -> None:
            services.ledger.require_owner(session, request_id, execution=True)
        return AdaptiveRuntime(registry, services.learning, experiment_id=experiment, authorize=authorize)

    def worker_ledger(self, identity: UUID) -> ProviderCallLedger | None:
        with get_db_session(self.identity.sessions) as session:
            owner = session.scalar(select(RequestOwner).join(BackgroundJob, BackgroundJob.request_id == RequestOwner.request_id)
                                   .where(BackgroundJob.id == identity))
            if owner is None:
                return None
            authority = LedgerAuthority(self.identity, worker_job=identity, worker_request=owner.request_id, worker_org=owner.organization_id,
                                        worker_project=owner.project_id)
            return ProviderCallLedger(self.identity.sessions, budgets=self.budgets(project_scope(owner.project_id)), tenant=authority)
