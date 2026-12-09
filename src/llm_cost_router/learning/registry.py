"""Trusted in-process policy administration and uncached request snapshots."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
from typing import Annotated, Literal, Self, get_args
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, model_validator
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.database.adaptive_models import PolicyActivation, PolicyApproval, PolicyPointer, PolicyVersion
from llm_cost_router.database.session import get_db_session
from llm_cost_router.auth.audit import MutationAudit
from llm_cost_router.learning.adaptation import AdaptivePolicy, fingerprint
from llm_cost_router.learning.feedback import Label, Scope, db_utc
from llm_cost_router.models.types import ModelConfig
from llm_cost_router.router.eligibility import ModelIdentity
from llm_cost_router.router.policy import RoutingPolicy
from llm_cost_router.router.prediction_evidence import Frozen
from llm_cost_router.observability.telemetry import observed

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Reason = Literal["baseline", "review", "experiment_review", "incident", "quality_regression", "financial_regression"]


class RegistryConflict(ValueError):
    """Unavailable, unapproved or stale scoped policy operation."""


class Operator(Frozen):
    scope: Scope
    identity: Label


class Deployment(Frozen):
    alias: Label
    identity: ModelIdentity


class Bundle(Frozen):
    version: Literal["routing-bundle-v1"] = "routing-bundle-v1"
    scope: Scope
    routing: RoutingPolicy
    deployments: Annotated[tuple[Deployment, ...], Field(min_length=1, max_length=32)]
    finance: Digest | None = None
    adaptive: AdaptivePolicy | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if len({item.alias for item in self.deployments}) != len(self.deployments):
            raise ValueError("A policy bundle requires unique deployment aliases.")
        if self.adaptive is not None and self.adaptive.scope != self.scope.deployment:
            raise ValueError("Adaptive scope must match the bundle.")
        return self

    @property
    def fingerprint(self) -> str:
        return fingerprint({"version": self.version, "scope": self.scope.deployment, "routing": self.routing.fingerprint,
                            "deployments": sorted((item.model_dump() for item in self.deployments), key=lambda item: item["alias"]),
                            "finance": self.finance, "adaptive": self.adaptive.fingerprint if self.adaptive else None})


class EvaluationEvidence(Frozen):
    policy: Digest
    baseline: Digest
    dataset: Label
    dataset_sha256: Digest
    artifact_sha256: Digest
    method: Literal["held_out_fixture", "observed_selected_action", "configuration_fixture"]
    origin: Literal["synthetic", "authorized"]
    workload: Annotated[int, Field(ge=1, le=10000)]
    supported: Annotated[int, Field(ge=1)]
    complete_cost: Annotated[int, Field(ge=0)]
    evaluated_quality: Annotated[int, Field(ge=0)]
    constraint_violations: Annotated[int, Field(ge=0)]
    evaluated_at: AwareDatetime

    @model_validator(mode="after")
    def population(self) -> Self:
        if not 0 <= self.complete_cost <= self.supported <= self.workload or self.evaluated_quality > self.supported:
            raise ValueError("Invalid evaluation evidence population.")
        if self.method in ("held_out_fixture", "configuration_fixture") and self.origin != "synthetic":
            raise ValueError("Fixture evaluation requires synthetic provenance.")
        return self


@dataclass(frozen=True)
class Snapshot:
    id: UUID
    revision: int
    bundle: Bundle


def deployments(policy: RoutingPolicy, models: Mapping[str, ModelConfig]) -> tuple[Deployment, ...]:
    if set(policy.allow + policy.deny) - models.keys():
        raise RegistryConflict("Policy references unknown deployments.")
    allowed = set(policy.allow) if policy.allow else {key for key, model in models.items() if model.enabled}
    identities = {ModelIdentity.from_model(models[key]) for key in policy.deny}
    return tuple(Deployment(alias=key, identity=ModelIdentity.from_model(models[key])) for key in sorted(allowed)
                 if models[key].enabled and ModelIdentity.from_model(models[key]) not in identities)


class PolicyRegistry:
    def __init__(self, sessions: sessionmaker[Session], scope: Scope, baseline: RoutingPolicy,
                 models: Mapping[str, ModelConfig], *, finance: str | None = None, synthetic_only: bool = False) -> None:
        self.sessions, self.scope, self.baseline, self.models, self.finance = sessions, scope, baseline, models, finance
        self.synthetic_only = synthetic_only

    def authorize(self, operator: Operator) -> None:
        if operator.scope != self.scope or safe_identifier(operator.identity) is None:
            raise RegistryConflict("Operator is outside the trusted routing scope.")

    def validate(self, bundle: Bundle) -> Bundle:
        bundle = Bundle.model_validate_json(bundle.model_dump_json())
        if bundle.scope != self.scope or bundle.finance != self.finance:
            raise RegistryConflict("Bundle is outside the configured scope or financial policy.")
        def guardrails(policy: RoutingPolicy) -> dict:
            raw = policy.model_dump(exclude={"id", "weights"})
            raw["allow"], raw["deny"] = sorted(policy.allow), sorted(policy.deny)
            return raw
        if guardrails(bundle.routing) != guardrails(self.baseline):
            raise RegistryConflict("Policy changes mandatory baseline constraints or scoring units.")
        if bundle.adaptive and bundle.adaptive.enabled and (
            not bundle.routing.weights.quality or bundle.routing.quality_method != bundle.adaptive.metric.prediction_method
        ):
            raise RegistryConflict("Adaptive evidence must match the weighted B11 quality method.")
        expected = deployments(bundle.routing, self.models)
        if set(bundle.deployments) != set(expected) or not expected:
            raise RegistryConflict("Bundle deployments are no longer compatible.")
        if any(safe_identifier(value) is None for value in (
            bundle.scope.deployment, bundle.routing.id, *(value for item in expected for value in
                (item.alias, item.identity.provider, item.identity.native_model, item.identity.revision) if value is not None),
            *((bundle.adaptive.id, bundle.adaptive.metric.metric, bundle.adaptive.metric.evaluator,
               bundle.adaptive.metric.rubric, bundle.adaptive.metric.reference) if bundle.adaptive else ()),
        )):
            raise RegistryConflict("Policy contains an unsafe identifier.")
        return bundle

    def _pointer(self, session: Session) -> None:
        insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
        session.execute(insert(PolicyPointer).values(scope=self.scope.deployment, revision=0).on_conflict_do_nothing())

    def version(self, session: Session, identity: UUID) -> PolicyVersion:
        row = session.get(PolicyVersion, identity)
        if row is None or row.scope != self.scope.deployment:
            raise RegistryConflict("Policy version is unavailable in this scope.")
        return row

    @staticmethod
    def _decode(row: PolicyVersion) -> Bundle:
        bundle = Bundle.model_validate(row.payload)
        if bundle.fingerprint != row.fingerprint:
            raise RegistryConflict("Policy contents do not match their registered fingerprint.")
        return bundle

    def bundle(self, row: PolicyVersion) -> Bundle:
        return self.validate(self._decode(row))

    def _evidence(self, bundle: Bundle, evidence: EvaluationEvidence, now: datetime) -> None:
        if (evidence.policy != bundle.fingerprint or evidence.baseline != self.baseline.fingerprint
                or evidence.constraint_violations or evidence.evaluated_at > now):
            raise RegistryConflict("Evaluation evidence is incompatible with this version.")
        changed = bundle.routing.weights != self.baseline.weights or (bundle.adaptive is not None and bundle.adaptive.enabled)
        if not self.synthetic_only and changed and evidence.method == "configuration_fixture":
            raise RegistryConflict("A ranking change needs evaluated outcomes, beyond configuration evidence.")

    def approved(self, session: Session, row: PolicyVersion) -> Bundle:
        bundle = self.bundle(row)
        approval = session.get(PolicyApproval, row.id)
        if approval is None:
            raise RegistryConflict("Policy requires explicit approval.")
        self._evidence(bundle, EvaluationEvidence.model_validate(approval.evidence), datetime.now(UTC))
        return bundle

    def register(self, operator: Operator, bundle: Bundle, *, parent: UUID | None = None,
                 audit: MutationAudit | None = None) -> UUID:
        self.authorize(operator)
        bundle = self.validate(bundle)
        with get_db_session(self.sessions) as session:
            self._pointer(session)
            session.execute(update(PolicyPointer).where(PolicyPointer.scope == self.scope.deployment)
                            .values(revision=PolicyPointer.revision))
            previous = session.scalar(select(PolicyVersion).where(
                PolicyVersion.scope == self.scope.deployment, PolicyVersion.fingerprint == bundle.fingerprint,
            ))
            if previous:
                if previous.parent != parent:
                    raise RegistryConflict("The existing version has a different parent.")
                return previous.id
            if parent is not None:
                self.version(session, parent)
            identity = uuid4()
            session.add(PolicyVersion(id=identity, scope=self.scope.deployment, parent=parent, created_at=datetime.now(UTC),
                                      creator=operator.identity, fingerprint=bundle.fingerprint, payload=bundle.model_dump(mode="json")))
            if audit is not None:
                audit(session, identity)
            return identity

    def approve(self, operator: Operator, identity: UUID, evidence: EvaluationEvidence, artifact: bytes, *, reason: Reason,
                audit: MutationAudit | None = None) -> None:
        self.authorize(operator)
        now = datetime.now(UTC)
        evidence = EvaluationEvidence.model_validate_json(evidence.model_dump_json())
        if safe_identifier(evidence.dataset) is None:
            raise RegistryConflict("Evaluation evidence contains an unsafe identifier.")
        if reason not in get_args(Reason):
            raise RegistryConflict("Unsupported approval reason.")
        if not 0 < len(artifact) <= 2_000_000 or sha256(artifact).hexdigest() != evidence.artifact_sha256:
            raise RegistryConflict("Offline artifact checksum does not match the evidence.")
        try:
            manifest = json.loads(artifact)
        except (UnicodeError, ValueError, RecursionError):
            raise RegistryConflict("Offline artifact manifest is unavailable.") from None
        expected = evidence.model_dump(mode="json", exclude={"artifact_sha256"})
        if not isinstance(manifest, dict) or manifest.get("approval_evidence") != expected:
            raise RegistryConflict("Offline artifact contents do not match the approval evidence.")
        with get_db_session(self.sessions) as session:
            row = self.version(session, identity)
            bundle = self.bundle(row)
            self._evidence(bundle, evidence, now)
            insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
            result = session.execute(insert(PolicyApproval).values(
                version_id=identity, created_at=now, operator=operator.identity, reason=reason,
                evidence=evidence.model_dump(mode="json"),
            ).on_conflict_do_nothing().returning(PolicyApproval.version_id)).scalar_one_or_none()
            if result is None:
                saved = session.get(PolicyApproval, identity)
                if saved is None or saved.evidence != evidence.model_dump(mode="json"):
                    raise RegistryConflict("The immutable approval has different evidence.")
            elif audit is not None:
                audit(session, identity)

    def transition(self, operator: Operator, target: UUID, *, expected_revision: int, reason: Reason,
                   action: Literal["activate", "rollback"] = "activate", audit: MutationAudit | None = None) -> Snapshot:
        self.authorize(operator)
        if reason not in get_args(Reason) or action not in ("activate", "rollback"):
            raise RegistryConflict("Unsupported policy transition.")
        with get_db_session(self.sessions) as session:
            row = self.version(session, target)
            bundle = self.approved(session, row)
            current = session.get(PolicyPointer, self.scope.deployment)
            if current is None or current.revision != expected_revision or current.version_id == target:
                raise RegistryConflict("Active policy revision changed or target is already active.")
            if action == "rollback" and not session.scalar(select(PolicyActivation.id).where(
                PolicyActivation.scope == self.scope.deployment, PolicyActivation.version_id == target,
            ).limit(1)):
                raise RegistryConflict("Rollback requires a previously active compatible version.")
            previous_id = current.version_id
            revision = session.scalar(update(PolicyPointer).where(PolicyPointer.scope == self.scope.deployment,
                PolicyPointer.revision == expected_revision).values(version_id=target, revision=expected_revision + 1)
                .returning(PolicyPointer.revision))
            if revision is None:
                raise RegistryConflict("A concurrent activation won the policy revision.")
            session.add(PolicyActivation(id=uuid4(), scope=self.scope.deployment, previous_id=previous_id, version_id=target,
                                         revision=revision, action=action, created_at=datetime.now(UTC),
                                         operator=operator.identity, reason=reason))
            if audit is not None:
                audit(session, target)
            return Snapshot(target, revision, bundle)

    @observed("routing.policy")
    def resolve(self) -> Snapshot:
        with get_db_session(self.sessions) as session:
            selected = session.execute(select(PolicyPointer.revision, PolicyVersion, PolicyApproval).join(
                PolicyVersion, (PolicyVersion.id == PolicyPointer.version_id) & (PolicyVersion.scope == PolicyPointer.scope),
            ).join(PolicyApproval, PolicyApproval.version_id == PolicyVersion.id)
                .where(PolicyPointer.scope == self.scope.deployment)).one_or_none()
            if selected is None:
                raise RegistryConflict("No approved policy version is active.")
            revision, row, approval = selected
            bundle = self.bundle(row)
            self._evidence(bundle, EvaluationEvidence.model_validate(approval.evidence), datetime.now(UTC))
            return Snapshot(row.id, revision, bundle)

    def inspect(self, identity: UUID) -> Bundle:
        with get_db_session(self.sessions) as session:
            return self._decode(self.version(session, identity))

    def compare(self, first: UUID, second: UUID) -> tuple[str, ...]:
        with get_db_session(self.sessions) as session:
            a, b = (self._decode(self.version(session, key)).model_dump() for key in (first, second))
            return tuple(key for key in a if a[key] != b[key])

    def history(self, limit: int = 100) -> tuple[dict[str, object], ...]:
        if not 1 <= limit <= 500:
            raise ValueError("Activation history requires a bounded limit.")
        with get_db_session(self.sessions) as session:
            rows = session.scalars(select(PolicyActivation).where(PolicyActivation.scope == self.scope.deployment)
                                   .order_by(PolicyActivation.revision.desc()).limit(limit))
            return tuple({"revision": row.revision, "version_id": row.version_id, "previous_id": row.previous_id,
                          "action": row.action, "at": db_utc(row.created_at), "operator": row.operator,
                          "reason": row.reason} for row in rows)
