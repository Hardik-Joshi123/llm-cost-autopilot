"""Disposable container fixture for the production launcher and real OpenAI adapter."""

import asyncio
from decimal import Decimal
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
from uuid import UUID, uuid4

import httpx
from openai import AsyncOpenAI
from sqlalchemy import select, text

from llm_cost_router import deployment
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.benchmarking.security_isolation import provision
from llm_cost_router.cache.redis import get_redis_client
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.budget_models import Reservation
from llm_cost_router.database.idempotency_models import RequestReplay
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.session import get_db_session, get_session_factory
from llm_cost_router.providers.openai_adapter import OpenAIAdapter
from llm_cost_router.settings import get_settings

COUNTS = "b27-ci:provider-invocations"
ANSWER = "B27 controlled answer."
JUDGMENT = {"schema": "judge-output-v1", "rubric_id": "example-relevance", "rubric_version": "1",
            "state": "assessed", "scores": {"relevance": 5}}


def require_fixture() -> None:
    cfg = get_settings()
    key = cfg.get_secret_value("openai_api_key") or ""
    if (os.environ.get("B27_DISPOSABLE_FIXTURE") != "1" or cfg.postgres_host not in {"postgres", "postgres-restore"}
            or cfg.redis_host != "redis" or cfg.secret_mount != Path("/run/secrets") or not key.startswith("b27-ci-")
            or cfg.anthropic_api_key or cfg.gemini_api_key or cfg.ollama_base_url != "http://127.0.0.1:11434"):
        raise SystemExit("The fixture requires the disposable operator overlay.")


class Stream(httpx.AsyncByteStream):
    def __init__(self, common: dict) -> None:
        self.common = common
        self.chunks = self._events()

    def __aiter__(self):
        return self.chunks

    async def _events(self):
        for content, finish in (("B27 ", None), ("controlled answer.", "stop")):
            event = {**self.common, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]}
            yield b"data: " + json.dumps(event).encode() + b"\n\n"
            await asyncio.sleep(0.15)
        event = {**self.common, "object": "chat.completion.chunk", "choices": [], "usage": usage()}
        yield b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"

    async def aclose(self) -> None:
        await self.chunks.aclose()


def usage() -> dict:
    return {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
            "prompt_tokens_details": {"cached_tokens": 0}}


async def transport(request: httpx.Request) -> httpx.Response:
    if request.url.host != "provider.b27.invalid" or request.url.path != "/v1/chat/completions":
        raise RuntimeError("Unexpected fixture provider destination.")
    payload = json.loads(await request.aread())
    model = payload["model"]
    messages = " ".join(str(message["content"]) for message in payload["messages"])
    kind = "judge" if "judge-output-v1" in messages else "reference" if model == "gpt-4o" else "original"
    await asyncio.to_thread(get_redis_client().hincrby, COUNTS, kind, 1)
    if "B27 controlled failure" in messages:
        return httpx.Response(503, json={"error": {"message": "Controlled fixture unavailable."}})
    common = {"id": f"b27-ci-{uuid4().hex}", "created": 1, "model": model, "service_tier": "default"}
    if payload.get("stream"):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream(common))
    content = json.dumps(JUDGMENT) if kind == "judge" else ANSWER
    return httpx.Response(200, json={**common, "object": "chat.completion", "usage": usage(),
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                                 "finish_reason": "stop"}]})


class FixtureOpenAI(OpenAIAdapter):
    def __init__(self, *, default_timeout: float = 10.0) -> None:
        self.mock_sdk = AsyncOpenAI(api_key="b27-ci-fixture", base_url="https://provider.b27.invalid/v1",
                                    max_retries=0, http_client=httpx.AsyncClient(
                                        transport=httpx.MockTransport(transport), trust_env=False))
        super().__init__(default_timeout=default_timeout, client=self.mock_sdk)

    async def aclose(self) -> None:
        await self.mock_sdk.close()
        await super().aclose()


def tenant() -> TenantRuntime:
    return TenantRuntime(get_session_factory(), get_settings(), None)


def seed() -> dict:
    runtime = tenant()
    values = {}
    for name, parent, cap in (("alpha", None, "10"), ("sibling", "alpha", "10"),
                              ("foreign", None, "10"), ("empty", None, "0")):
        item = provision(runtime, name, capacity=cap, parent=values.get(parent))
        values[name] = item
    return {name: {"organization": str(item.organization), "project": str(item.project),
                   "key": item.key.token.get_secret_value()} for name, item in values.items()}


def invocations() -> dict:
    return {name.decode(): int(count) for name, count in get_redis_client().hgetall(COUNTS).items()}


def snapshot(identity: UUID) -> dict:
    cfg = get_settings()
    deployment._check_schema(cfg)
    with get_db_session(get_session_factory()) as session:
        grants = session.execute(text("SELECT current_user, has_schema_privilege(current_user, 'public', 'CREATE'), "
                                      "has_table_privilege(current_user, 'alembic_version', 'UPDATE'), "
                                      "has_table_privilege(current_user, 'provider_calls', 'INSERT')")).one()
        assert tuple(grants) == ("autopilot_app", False, False, True)
        assert session.execute(text("SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname=current_database()")).scalar_one() == "autopilot_migrate"
        owner = session.get(RequestOwner, identity)
        assert owner is not None
        attempts = session.scalars(select(ProviderCall).where(ProviderCall.request_id == identity)
                                   .order_by(ProviderCall.sequence)).all()
        reserved = session.scalars(select(Reservation).where(Reservation.request_id == identity)).all()
        job = session.scalar(select(BackgroundJob).where(BackgroundJob.request_id == identity))
        replay = session.scalar(select(RequestReplay).where(RequestReplay.request_id == identity))
        replay_valid = False
        if replay is not None and replay.ciphertext is not None:
            cipher = tenant().encryption.replay
            assert cipher is not None
            replay_valid = str(identity).encode() in cipher.decrypt(replay.ciphertext)
        cost = aggregate_request(ProviderCallLedger(get_session_factory()), identity)
        return {"organization": str(owner.organization_id), "project": str(owner.project_id),
                "attempts": [[str(item.id), item.purpose, item.status] for item in attempts],
                "reserved_states": sorted(item.state for item in reserved),
                "settled_usd": str(sum((item.known for item in reserved), Decimal(0))),
                "job": {"id": str(job.id), "state": job.state, "claimed": job.claimed_at is not None} if job else None,
                "replay": replay_valid, "aggregate": cost.model_dump(mode="json")}


def coordination(seed_data: dict) -> dict:
    from llm_cost_router.auth.rate_limit import Quota, RatePolicy, RedisQuota, TooManyRequests
    from llm_cost_router.core.exceptions import CircuitOpenError
    from llm_cost_router.reliability.policy import CircuitPolicy
    from llm_cost_router.reliability.redis_circuit import RedisCircuit

    client = get_redis_client()
    assert client.ping()
    runtime = tenant()
    alpha, foreign = (runtime.identity.authenticate(seed_data[name]["key"], UUID(seed_data[name]["project"]))
                      for name in ("alpha", "foreign"))
    quotas = (Quota(dimension="ingress", per_minute=60, burst=10),
              Quota(dimension="organization", per_minute=60, burst=1),
              Quota(dimension="project", per_minute=60, burst=1))
    authority = RedisQuota(RatePolicy(namespace="b27-probe", revision=1, quotas=quotas), client)
    authority.authenticated(alpha, "inference")
    try:
        authority.authenticated(alpha, "inference")
    except TooManyRequests:
        pass
    else:
        raise AssertionError("A second use bypassed a shared quota.")
    authority.authenticated(foreign, "inference")
    end = monotonic() + 4
    while True:
        try:
            authority.authenticated(alpha, "inference")
            break
        except TooManyRequests:
            if monotonic() >= end:
                raise
            sleep(0.15)

    circuit = RedisCircuit(CircuitPolicy(enabled=True, backend="redis", namespace="b27-probe",
                                       failure_threshold=1, cooldown_seconds=0.5), client)
    target = ("openai", "b27-fixture")
    circuit.record(circuit.acquire(target), "failure")
    assert circuit.state(target) == "open"
    try:
        circuit.acquire(target)
    except CircuitOpenError:
        pass
    else:
        raise AssertionError("Open circuit admitted a request.")
    end = monotonic() + 4
    while True:
        try:
            trial = circuit.acquire(target)
            break
        except CircuitOpenError:
            if monotonic() >= end:
                raise
            sleep(0.10)
    assert trial is not None and trial.trial
    circuit.record(trial, "success")
    assert circuit.state(target) == "closed"
    return {"redis": "redis-lua", "rules": ["atomic tenant quotas", "tenant separation", "refill", "half-open trial"]}


def ingress_buckets() -> int:
    return sum(1 for _ in get_redis_client().scan_iter("llm-cost:quota:v1:b27-ci:ingress:peer-*"))


def census() -> dict:
    with get_db_session(get_session_factory()) as session:
        tables = ("requests", "provider_calls", "request_tenant_ownership", "budget_reservations",
                  "request_idempotency_records", "background_jobs")
        return {table: session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() for table in tables}


def redeliver(identity: UUID) -> None:
    from llm_cost_router.workers.celery_app import QUEUE, app, sender

    sender(app)(str(identity))
    client = get_redis_client()
    end = monotonic() + 12
    while client.llen(QUEUE):
        if monotonic() >= end:
            raise RuntimeError("The independent worker did not consume the duplicate delivery.")
        sleep(0.1)


def main() -> None:
    require_fixture()
    role = sys.argv[1]
    if role in {"api", "worker"}:
        module = "llm_cost_router.api.app" if role == "api" else "llm_cost_router.workers.runtime"
        import_module(module).OpenAIAdapter = FixtureOpenAI
        deployment.main()
        return
    if role == "seed":
        result = seed()
    elif role == "snapshot":
        result = snapshot(UUID(sys.argv[2]))
    elif role == "invocations":
        result = invocations()
    elif role == "ingress":
        result = ingress_buckets()
    elif role == "coordination":
        result = coordination(json.load(sys.stdin))
    elif role == "census":
        result = census()
    elif role == "redeliver":
        redeliver(UUID(sys.argv[2]))
        result = {"duplicate_published": True}
    else:
        raise SystemExit("Unknown disposable fixture operation.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
