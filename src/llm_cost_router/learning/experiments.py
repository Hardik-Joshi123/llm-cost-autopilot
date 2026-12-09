"""Prospective selection and bounded assignment authority for fixed policy versions."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from secrets import randbelow
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, model_validator
from sqlalchemy import update
from sqlalchemy.orm import Session

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.cost.ledger_evidence import safe_identifier
from llm_cost_router.database.adaptive_models import ExperimentRecord, PolicyApproval, PolicyPointer
from llm_cost_router.database.session import get_db_session
from llm_cost_router.auth.audit import MutationAudit
from llm_cost_router.learning.adaptation import fingerprint
from llm_cost_router.learning.feedback import Label, Scope, db_utc
from llm_cost_router.learning.registry import Bundle, Operator, PolicyRegistry, RegistryConflict, Snapshot
from llm_cost_router.router.policy import PositiveOrZero
from llm_cost_router.router.prediction_evidence import Frozen
from llm_cost_router.router.ranking import Selection
from llm_cost_router.observability.telemetry import observed


class Experiment(Frozen):
    version: Literal["contextual-experiment-v1"] = "contextual-experiment-v1"
    id: UUID
    name: Label
    scope: Scope
    control: UUID
    candidate: UUID
    mode: Literal["disabled", "offline", "shadow", "controlled"]
    tasks: Annotated[tuple[Category, ...], Field(max_length=15)] = ()
    aliases: Annotated[tuple[Label, ...], Field(max_length=32)] = ()
    epsilon_bps: Annotated[int, Field(strict=True, ge=0, le=2000)] = 0
    maximum_assignments: Annotated[int, Field(strict=True, ge=1, le=500)] = 100
    duration_seconds: Annotated[int, Field(strict=True, ge=1, le=86400)] = 600
    maximum_hold_usd: PositiveOrZero | None = None
    require_adaptive_support: bool = False

    @model_validator(mode="after")
    def safe(self) -> Self:
        if self.control == self.candidate or len(set(self.aliases)) != len(self.aliases) or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Experiment versions and restrictions must be distinct.")
        if self.mode == "controlled":
            if (not self.tasks or "unknown" in self.tasks or not self.aliases or self.maximum_hold_usd is None
                    or self.maximum_hold_usd > 1):
                raise ValueError("Controlled execution requires an explicit context, actions and bounded exposure.")
        elif self.epsilon_bps or self.maximum_hold_usd is not None:
            raise ValueError("Only controlled experiments may configure randomization or execution exposure.")
        return self

    @property
    def fingerprint(self) -> str:
        raw = self.model_dump()
        raw["id"], raw["control"], raw["candidate"] = str(self.id), str(self.control), str(self.candidate)
        raw["aliases"], raw["tasks"] = sorted(self.aliases), sorted(self.tasks)
        return fingerprint(raw)


class Probability(Frozen):
    numerator: Annotated[int, Field(ge=0)]
    denominator: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def bounded(self) -> Self:
        if self.numerator > self.denominator:
            raise ValueError("A probability must be at most one.")
        return self

    @classmethod
    def fraction(cls, value: Fraction) -> Self:
        return cls(numerator=value.numerator, denominator=value.denominator)


class Choice(Frozen):
    preferred: Selection
    selected: Selection
    eligible: tuple[Selection, ...]
    probabilities: tuple[Probability, ...]
    explored: bool
    scheme: Literal["epsilon-uniform-inclusive-bps-v1"] = "epsilon-uniform-inclusive-bps-v1"

    @property
    def propensity(self) -> Probability:
        return self.probabilities[self.eligible.index(self.selected)]


@observed("routing.assignment", lambda value: "selected" if value else "skipped")
def choose(preferred: Selection, eligible: tuple[Selection, ...], epsilon_bps: int, *,
           draw: Callable[[int], int] = randbelow) -> Choice | None:
    """One exact uniform draw from 10,000*K equally likely bins."""
    if type(epsilon_bps) is not int or not 0 <= epsilon_bps <= 2000:
        raise ValueError("Exploration rate is outside the supported range.")
    if not eligible:
        return None
    if preferred not in eligible or len(set(eligible)) != len(eligible) or len(eligible) > 32:
        raise ValueError("Invalid exploitation action or eligible action set.")
    size = len(eligible)
    denominator = 10000 * size
    exploit = (10000 - epsilon_bps) * size
    ordinal = draw(denominator) if size > 1 and epsilon_bps else 0
    if not 0 <= ordinal < denominator:
        raise ValueError("Invalid random draw.")
    explored = ordinal >= exploit
    selected = eligible[(ordinal - exploit) % size] if explored else preferred
    probabilities = tuple(Probability.fraction(Fraction(epsilon_bps + (exploit if action == preferred else 0), denominator))
                          for action in eligible)
    return Choice(preferred=preferred, selected=selected, eligible=eligible, probabilities=probabilities, explored=explored)


@dataclass(frozen=True)
class ExperimentSnapshot:
    definition: Experiment
    candidate: Bundle
    deadline: datetime
    revision: int


class ExperimentStore:
    def __init__(self, registry: PolicyRegistry, *, synthetic_execution: bool = False) -> None:
        self.registry = registry
        self.synthetic_execution = synthetic_execution

    def _owned(self, session: Session, identity: UUID) -> ExperimentRecord:
        row = session.get(ExperimentRecord, identity)
        if row is None or row.scope != self.registry.scope.deployment:
            raise RegistryConflict("Experiment is unavailable in this scope.")
        return row

    def _definition(self, row: ExperimentRecord) -> Experiment:
        result = Experiment.model_validate(row.payload)
        if result.fingerprint != row.fingerprint:
            raise RegistryConflict("Experiment fingerprint changed.")
        return result

    def register(self, operator: Operator, definition: Experiment, *, audit: MutationAudit | None = None) -> None:
        self.registry.authorize(operator)
        definition = Experiment.model_validate_json(definition.model_dump_json())
        if definition.scope != self.registry.scope or safe_identifier(definition.name) is None:
            raise RegistryConflict("Experiment is outside the configured scope.")
        with get_db_session(self.registry.sessions) as session:
            control = self.registry.bundle(self.registry.version(session, definition.control))
            candidate = self.registry.bundle(self.registry.version(session, definition.candidate))
            if set(definition.aliases) - {d.alias for d in candidate.deployments} or control.finance != candidate.finance:
                raise RegistryConflict("Experiment candidate actions or financial policy are incompatible.")
            row = session.get(ExperimentRecord, definition.id)
            if row:
                if row.scope != self.registry.scope.deployment or row.fingerprint != definition.fingerprint:
                    raise RegistryConflict("Experiment identity is already used.")
                return
            session.add(ExperimentRecord(id=definition.id, scope=definition.scope.deployment, control=definition.control,
                                         candidate=definition.candidate, payload=definition.model_dump(mode="json"),
                                         fingerprint=definition.fingerprint, created_at=datetime.now(UTC), assigned=0))
            if audit is not None:
                audit(session, definition.id)

    def start(self, operator: Operator, identity: UUID, *, audit: MutationAudit | None = None) -> None:
        self.registry.authorize(operator)
        with get_db_session(self.registry.sessions) as session:
            row = self._owned(session, identity)
            config = self._definition(row)
            if config.mode in ("disabled", "offline") or config.mode == "controlled" and not self.synthetic_execution:
                raise RegistryConflict("Live randomized execution is disabled.")
            pointer = session.get(PolicyPointer, row.scope)
            if (pointer is None or pointer.version_id != config.control or row.started_at is not None
                    or row.stopped_at is not None or session.get(PolicyApproval, config.candidate) is None):
                raise RegistryConflict("Experiment requires its approved immutable versions and active control policy.")
            self.registry.approved(session, self.registry.version(session, config.candidate))
            result = session.scalar(update(ExperimentRecord).where(ExperimentRecord.id == identity,
                ExperimentRecord.started_at.is_(None), ExperimentRecord.stopped_at.is_(None))
                .values(started_at=datetime.now(UTC), pointer_revision=pointer.revision).returning(ExperimentRecord.id))
            if result is None:
                raise RegistryConflict("Experiment start conflicted.")
            if audit is not None:
                audit(session, identity)

    def stop(self, operator: Operator, identity: UUID, *, audit: MutationAudit | None = None) -> None:
        self.registry.authorize(operator)
        with get_db_session(self.registry.sessions) as session:
            self._owned(session, identity)
            stopped = session.scalar(update(ExperimentRecord).where(ExperimentRecord.id == identity,
                ExperimentRecord.stopped_at.is_(None)).values(stopped_at=datetime.now(UTC)).returning(ExperimentRecord.id))
            if stopped is not None and audit is not None:
                audit(session, identity)

    def resolve(self, identity: UUID, active: Snapshot, at: datetime) -> ExperimentSnapshot | None:
        with get_db_session(self.registry.sessions) as session:
            row = self._owned(session, identity)
            definition = self._definition(row)
            if (row.started_at is None or row.stopped_at is not None or active.id != row.control
                    or active.revision != row.pointer_revision or row.assigned >= definition.maximum_assignments
                    or db_utc(row.started_at) > at):
                return None
            deadline = db_utc(row.started_at) + timedelta(seconds=definition.duration_seconds)
            if at >= deadline or definition.mode == "controlled" and not self.synthetic_execution:
                return None
            return ExperimentSnapshot(definition, self.registry.approved(session, self.registry.version(session, row.candidate)),
                                      deadline, active.revision)

    def inspect(self, identity: UUID) -> dict[str, object]:
        with get_db_session(self.registry.sessions) as session:
            row = self._owned(session, identity)
            return {"definition": self._definition(row), "assigned": row.assigned, "started_at": row.started_at,
                    "stopped_at": row.stopped_at, "pointer_revision": row.pointer_revision}

    @staticmethod
    def reserve(session: Session, snapshot: ExperimentSnapshot, now: AwareDatetime) -> bool:
        definition = snapshot.definition
        if now >= snapshot.deadline:
            return False
        # Fence assignment against version changes. The experiment row CAS and
        # the decision insert run in this same transaction.
        scope = definition.scope.deployment
        held = session.scalar(update(PolicyPointer).where(PolicyPointer.scope == scope,
            PolicyPointer.revision == snapshot.revision, PolicyPointer.version_id == definition.control)
            .values(revision=PolicyPointer.revision).returning(PolicyPointer.revision))
        if held is None or datetime.now(UTC) >= snapshot.deadline:
            return False
        return session.scalar(update(ExperimentRecord).where(
            ExperimentRecord.id == definition.id, ExperimentRecord.scope == scope,
            ExperimentRecord.pointer_revision == snapshot.revision, ExperimentRecord.stopped_at.is_(None),
            ExperimentRecord.started_at.is_not(None), ExperimentRecord.assigned < definition.maximum_assignments,
        ).values(assigned=ExperimentRecord.assigned + 1).returning(ExperimentRecord.id)) is not None
