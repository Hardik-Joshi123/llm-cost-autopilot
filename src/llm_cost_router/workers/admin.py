"""Trusted status, bounded rediscovery and irreversible lease expiration."""

import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from uuid import UUID

from sqlalchemy import select

from llm_cost_router import settings

from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.session import get_db_session, get_session_factory
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.router.policy_config import load_operator_policy
from llm_cost_router.workers.celery_app import app, sender
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import MAX_PUBLICATION_ATTEMPTS, QUEUE_STATES, Jobs


def owned_jobs(tenant: TenantRuntime, action: str, limit: int) -> tuple[UUID, ...]:
    now = datetime.now(UTC)
    query = select(BackgroundJob.id).join(RequestOwner, RequestOwner.request_id == BackgroundJob.request_id)
    if action == "expire":
        query = query.where(
            (BackgroundJob.state.in_(QUEUE_STATES) & (BackgroundJob.expires_at <= now))
            | ((BackgroundJob.state == "running") & (BackgroundJob.lease_until <= now))
        )
    else:
        query = query.where(BackgroundJob.state == "pending", BackgroundJob.expires_at > now,
                            BackgroundJob.publication_attempts < MAX_PUBLICATION_ATTEMPTS)
    with get_db_session(tenant.identity.sessions) as session:
        return tuple(session.scalars(query.order_by(BackgroundJob.created_at).limit(min(max(limit, 1), 100))))


def maintain_owned(tenant: TenantRuntime, command: str, *, identity: UUID | None = None, limit: int = 20):
    if identity is not None:
        ledger = tenant.worker_ledger(identity)
        if ledger is None:
            return None if command == "status" else {"requeued": False}
        jobs = Jobs(ledger, guarded=True)
        return jobs.status(identity) if command == "status" else {"requeued": jobs.recover_unstarted(identity)}
    ids = owned_jobs(tenant, command, limit)
    counts: Counter = Counter()
    send = sender(app) if command == "republish" else None
    for job in ids:
        ledger = tenant.worker_ledger(job)
        if ledger is None:
            continue
        jobs = Jobs(ledger, guarded=True)
        if send is None:
            counts.update(jobs.reap(1))
        else:
            counts["published"] += Publisher(jobs, send).publish(job)
    return dict(counts) if send is None else {"discovered":len(ids),"published":counts["published"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    status = cmds.add_parser("status")
    status.add_argument("id", type=UUID)
    recover = cmds.add_parser("recover-unstarted")
    recover.add_argument("id", type=UUID)
    for name in ("republish", "expire"):
        action = cmds.add_parser(name)
        action.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    cfg = settings.get_settings()
    sessions = get_session_factory()
    jobs = Jobs(ProviderCallLedger(sessions), guarded=cfg.job_idempotency_mode == "guarded")
    if cfg.tenant_mode == "authenticated":
        baseline = load_operator_policy(cfg.routing_policy_file, MODEL_REGISTRY) if cfg.routing_mode != "legacy" else None
        tenant = TenantRuntime(sessions, cfg, baseline)
        result = maintain_owned(tenant, args.command, identity=getattr(args,"id",None),limit=getattr(args,"limit",20))
    elif args.command == "status":
        result = jobs.status(args.id)
    elif args.command == "recover-unstarted":
        result = {"requeued": jobs.recover_unstarted(args.id)}
    elif args.command == "expire":
        result = jobs.reap(args.limit)
    else:
        publisher = Publisher(jobs, sender(app))
        ids = jobs.pending(args.limit)
        result = {"discovered": len(ids), "published": sum(publisher.publish(identity) for identity in ids)}
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
