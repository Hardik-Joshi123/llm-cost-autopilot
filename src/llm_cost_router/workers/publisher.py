"""Post-commit publication. The broker only receives the durable UUID."""

from collections.abc import Callable
from uuid import UUID

from kombu.exceptions import KombuError
from sqlalchemy.exc import SQLAlchemyError

from llm_cost_router.observability import get_logger
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.observability.telemetry import observed

logger = get_logger("workers.publisher")


class Publisher:
    def __init__(self, jobs: Jobs, send: Callable[[str], None]):
        self.jobs, self.send = jobs, send

    @observed("worker.publish", lambda value: "published" if value else "unavailable")
    def publish(self, identity: UUID) -> bool:
        try:
            if not self.jobs.publishing(identity):
                return False
            try:
                self.send(str(identity))
            except (KombuError, OSError, TimeoutError):
                self.jobs.publication_failed(identity)
                logger.warning("Verification job publication unconfirmed", extra={"job_id": str(identity)})
                return False
            self.jobs.published(identity)
            return True
        except SQLAlchemyError:
            logger.warning("Verification job publication bookkeeping unavailable", extra={"job_id": str(identity)})
            return False
