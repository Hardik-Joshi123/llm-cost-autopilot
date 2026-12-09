"""Opt-in gateway schedule boundary around the durable repository."""

from uuid import UUID, uuid4

from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.evaluation.judge import Candidate
from llm_cost_router.verification.selective import Work
from llm_cost_router.workers.payload import Envelope, PayloadCipher, authorized_targets
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs


class Scheduling:
    def __init__(self, publisher: Publisher, cipher: PayloadCipher, queue_seconds: int, execution_seconds: float):
        self.publisher, self.cipher = publisher, cipher
        self.queue_seconds, self.execution_seconds = queue_seconds, execution_seconds

    def for_ledger(self, ledger: ProviderCallLedger) -> "Scheduling":
        current = self.publisher.jobs
        worker = Jobs(ledger, guarded=current.guarded, clock=current.clock)
        return Scheduling(Publisher(worker, self.publisher.send), self.cipher, self.queue_seconds, self.execution_seconds)

    def schedule(self, work: Work, candidate: Candidate, row: int | None) -> UUID:
        decision = work.decision
        if (work.job is None or decision.policy is None or decision.fingerprint is None
                or decision.accounting_id is None or decision.foreground_attempt is None or candidate.outcome != "completed"):
            raise ValueError("Verification has no completed answer and durable authorization.")
        identity = uuid4()
        budgets = self.publisher.jobs.ledger.budgets
        authority = self.publisher.jobs.ledger.tenant
        payload = self.cipher.seal(Envelope(
            job_id=identity, request_id=decision.accounting_id, answer_id=decision.foreground_attempt,
            policy_fingerprint=decision.fingerprint, body=candidate.body, answer=candidate.answer, requested=candidate.requested,
            observed=candidate.observed, correlation=candidate.request_id, trace=candidate.trace_id,
            complexity=decision.complexity, task=decision.task, analysis_version=decision.analysis_version,
            origin=decision.origin, strategy=decision.strategy, targets=authorized_targets(work),
            budget_scope=budgets.scope if budgets is not None else None,
            budget_hard_fingerprint=budgets.hard_fingerprint if budgets is not None else None,
            tenant_scope=authority.scope if authority is not None else None,
        ))
        self.publisher.jobs.schedule(
            identity, decision.accounting_id, decision.foreground_attempt, row, policy_id=decision.policy.id,
            fingerprint=decision.fingerprint, payload=payload, queue_seconds=self.queue_seconds,
            execution_seconds=self.execution_seconds,
        )
        return identity
