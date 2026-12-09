"""JSON-only Celery entry point for a single verification queue."""

import ssl
from time import perf_counter
from uuid import UUID

from celery import Celery
from kombu import Queue

from llm_cost_router import settings
from llm_cost_router.observability import get_logger
from llm_cost_router.observability.telemetry import binding, correlate, propagate, terminal
from llm_cost_router.observability.worker import process_telemetry
from llm_cost_router.workers.runtime import run_job

QUEUE = "llm-cost-verification"
TASK = "llm_cost_router.verify_durable"
logger = get_logger("workers.celery")


def make_app(cfg: settings.Settings, *, broker: str | None = None) -> Celery:
    worker = Celery("llm-cost-autopilot", broker=broker or cfg.get_redis_url(mask_password=False), set_as_current=False)
    worker.conf.update(
        task_serializer="json", accept_content=["json"], result_serializer="json",
        task_ignore_result=True, result_backend=None, worker_prefetch_multiplier=1, worker_concurrency=1,
        task_default_queue=QUEUE, task_queues=(Queue(QUEUE),), task_routes={TASK: {"queue": QUEUE}},
        task_create_missing_queues=False, task_acks_late=False, task_reject_on_worker_lost=False,
        task_publish_retry=False, broker_connection_retry_on_startup=False,
        broker_connection_timeout=cfg.redis_connect_timeout,
        broker_use_ssl={"ssl_cert_reqs": ssl.CERT_REQUIRED} if cfg.redis_ssl else None,
        broker_transport_options={"socket_connect_timeout": cfg.redis_connect_timeout, "socket_timeout": cfg.redis_socket_timeout,
                                  "retry_on_timeout": False, "max_retries": 0},
        worker_enable_remote_control=False,
    )

    @worker.task(name=TASK, bind=True, ignore_result=True, max_retries=0, shared=False)
    def verify_job(task, value: str) -> None:
        try:
            identity = UUID(value) if isinstance(value, str) and len(value) == 36 else None
        except ValueError:
            identity = None
        if identity is None:
            logger.warning("Rejected invalid durable job identity")
            return
        runtime = process_telemetry()
        headers = task.request.headers
        parent = headers.get("traceparent") if isinstance(headers, dict) else None
        span = runtime.start("worker.delivery", root=True, parent=parent) if runtime is not None else None
        started = perf_counter()
        result = "error"
        try:
            with binding(runtime, span):
                correlate(job=identity)
                outcome = run_job(identity, cfg)
                result = "suppressed" if outcome == "not_claimed" else "ok"
                logger.info("Durable verification delivery handled", extra={"job_id": str(identity), "job_outcome": outcome})
        except Exception:
            logger.error("Verification job execution remains unresolved", extra={"job_id": str(identity)})
        finally:
            terminal(span, result, perf_counter() - started)

    return worker


app = make_app(settings.get_settings())


def sender(worker: Celery):
    def send(identity: str) -> None:
        headers = propagate()
        worker.tasks[TASK].apply_async(args=(identity,), queue=QUEUE, retry=False,
                                      **({"headers": headers} if headers else {}))
    return send
