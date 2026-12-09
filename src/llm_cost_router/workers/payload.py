"""Bounded, explicitly enabled Fernet envelope for restart-safe verification."""

from uuid import UUID

from cryptography.fernet import Fernet, InvalidToken
from pydantic import Field, SecretStr

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.auth.secrets import KeyVersionUnavailable, PayloadEncryption
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.complexity import Level
from llm_cost_router.evaluation.contracts import Frozen, ObservedModel
from llm_cost_router.evaluation.judge import Candidate, JudgeStop, _check_payload, deployment
from llm_cost_router.verification.selective import Origin, Work

MAX_BODY_BYTES = 65536


def authorized_targets(work: Work) -> tuple[ObservedModel, ...]:
    job = work.job
    if job is None:
        return ()
    return ((deployment(job.reference.model),) if job.reference else ()) + (deployment(job.judge.model),)


class Envelope(Frozen):
    job_id: UUID
    request_id: UUID
    answer_id: UUID
    policy_fingerprint: str
    body: CompletionRequest = Field(repr=False)
    answer: str = Field(repr=False)
    requested: ObservedModel
    observed: ObservedModel | None
    correlation: str
    trace: str
    complexity: Level
    task: Category
    analysis_version: str | None
    origin: Origin
    strategy: str
    targets: tuple[ObservedModel, ...]
    budget_scope: str | None = None
    budget_hard_fingerprint: str | None = None
    tenant_scope: str | None = None

    def candidate(self) -> Candidate:
        return Candidate(self.body, self.answer, self.task, "completed", self.requested, self.observed, self.correlation, self.trace)


class PayloadUnavailable(ValueError):
    pass


class PayloadCipher:
    def __init__(self, key: SecretStr | None, *, encryption: PayloadEncryption | None = None):
        try:
            if encryption is not None:
                self._cipher = encryption
            elif key is None:
                raise ValueError
            else:
                self._cipher = Fernet(key.get_secret_value().encode("ascii"))
        except (ValueError, UnicodeError):
            raise PayloadUnavailable("Durable verification requires a valid Fernet key.") from None

    def seal(self, data: Envelope) -> bytes:
        absent = {name for name in ("budget_scope", "budget_hard_fingerprint", "tenant_scope") if getattr(data, name) is None}
        raw = data.model_dump_json(exclude=absent)
        encoded = raw.encode("utf-8")
        if len(encoded) > MAX_BODY_BYTES:
            raise PayloadUnavailable("The authorized verification payload is oversized.")
        try:
            _check_payload(raw)
        except JudgeStop:
            raise PayloadUnavailable("Unsafe verification payload.") from None
        return self._cipher.encrypt(encoded)

    def open(self, sealed: bytes | None) -> Envelope:
        if sealed is None or len(sealed) > 90112:
            raise PayloadUnavailable("Durable verification payload is unavailable.")
        try:
            raw = self._cipher.decrypt(sealed)
            if len(raw) > MAX_BODY_BYTES:
                raise ValueError
            return Envelope.model_validate_json(raw)
        except KeyVersionUnavailable:
            raise
        except InvalidToken:
            if sealed.startswith(b"b23:"):
                raise KeyVersionUnavailable from None
            raise PayloadUnavailable("Durable verification payload is unavailable.") from None
        except ValueError:
            raise PayloadUnavailable("Durable verification payload is unavailable.") from None
