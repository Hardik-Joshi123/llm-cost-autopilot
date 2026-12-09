"""Disposable B23 workloads against the active gateway and worker boundaries."""

import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken
import httpx
from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.auth.audit import Event, RetentionPolicy, append, retain
from llm_cost_router.auth.permissions import AccessDenied, Permission
from llm_cost_router.auth.rate_limit import SCRIPT, ProjectBurst, Quota, RatePolicy, RedisQuota, TooManyRequests
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.auth.secrets import KeyVersionUnavailable, check_retained, mounted_secret
from llm_cost_router.benchmarking import security_isolation as fixture, verification
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.idempotency_models import RequestReplay
from llm_cost_router.database.identity_models import RequestOwner
from llm_cost_router.database.security_models import SecurityEvent
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.learning.experiments import Experiment
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.reliability.policy import ReliabilityPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling

MODES = ("rate-limit", "concurrency", "secrets", "credentials", "audit", "retention")


@dataclass(frozen=True)
class Bucket:
    signature: str
    balance: int
    recorded: int
    expires: int


class Protocol:
    """Offline command model. Only this model, not Lua, runs in these fixtures."""

    def __init__(self):
        self.now = 0
        self.available = True
        self.state: dict[str, Bucket] = {}
        self.lock = Lock()
        self.latencies: dict[str, list[float]] = defaultdict(list)

    def eval(self, script, count, *args):
        assert script == SCRIPT
        start = perf_counter()
        names = args[:count]
        signature, ttl, *parameters = args[count:]
        with self.lock:
            if not self.available:
                raise RedisConnectionError("controlled store outage")
            staged = {}
            retry = 0
            for i, name in enumerate(names):
                units, refill, cost = parameters[i*3:i*3+3]
                capacity = units * 60000
                current = self.state.get(name)
                if current is not None and current.expires <= self.now:
                    current = None
                if current is not None and current.signature != signature:
                    return [-1]
                at = max(self.now, current.recorded) if current else self.now
                tokens = min(capacity, current.balance + (at - current.recorded)*refill) if current else capacity
                if tokens < cost*60000:
                    deficit_ms = (cost*60000 - tokens + refill - 1) // refill
                    retry = max(retry, (deficit_ms + at - self.now + 999)//1000)
                else:
                    staged[name] = Bucket(signature, tokens-cost*60000, at, self.now+ttl*1000)
            self.latencies["ingress" if ":ingress:" in names[0] else "authenticated"].append((perf_counter()-start)*1000)
            if retry:
                return [0, retry]
            self.state.update(staged)
            return [1]

    def balance(self, fragment: str) -> float:
        matches = [bucket.balance/60000 for name,bucket in self.state.items() if name.endswith(fragment)]
        assert len(matches) == 1
        return matches[0]


def policy(*, org=20, project=10, credential=20, overrides=()) -> RatePolicy:
    return RatePolicy(namespace="disposable", revision=1, quotas=(
        Quota(dimension="ingress", per_minute=600, burst=100),
        Quota(dimension="organization", per_minute=120, burst=org),
        Quota(dimension="project", per_minute=120, burst=project),
        Quota(dimension="credential", per_minute=120, burst=credential),
    ), project_bursts=overrides)


@asynccontextmanager
async def environment(root, *, versioned=False):
    async with fixture.environment(root, versioned=versioned) as (app, ledger, prior):
        cfg = prior.cfg.model_copy(update={"security_audit_enabled": True})
        tenant = TenantRuntime(ledger.sessions, cfg, prior.baseline)
        tenant.check_schema()
        app.state.tenant_runtime = tenant
        yield app, ledger, tenant


def quota_state(app, limits):
    backend = Protocol()
    app.state.request_quota = RedisQuota(limits, backend)
    return backend


def statuses(rows):
    return dict(Counter(row["status"] for row in rows))


def privacy_metrics(tenant, *projects):
    secrets = [key.token.get_secret_value().encode() for project in projects for key in (project.key, project.root)]
    with tenant.identity.sessions() as session:
        events = session.scalars(select(SecurityEvent)).all()
        evidence = str([x.__dict__ for x in events]).encode()
        assert not any(value in evidence for value in secrets)
        return dict(Counter(x.event for x in events))


async def rate_limit(root):
    async with environment(root) as (app, _, tenant):
        actor = fixture.provision(tenant, "Quota")
        limits = policy()
        backend = Protocol()
        limiter = RedisQuota(limits, backend)
        ready = Barrier(11)

        def compete(_):
            ready.wait(timeout=8)
            try:
                limiter.authenticated(actor.actor(tenant), "inference")
                return 200, None
            except TooManyRequests as error:
                return 429, error.retry_after

        with ThreadPoolExecutor(max_workers=11) as threads:
            outcomes = list(threads.map(compete, range(11)))
        suffix = f":project:{actor.organization.hex}:{actor.project.hex}"
        assert Counter(outcomes) == {(200,None):10,(429,1):1}
        assert backend.balance(suffix) == 0
        backend.now = -300
        try:
            limiter.authenticated(actor.actor(tenant),"inference")
        except TooManyRequests as error:
            assert error.retry_after == 1
        else:
            raise AssertionError("A regressed clock refilled quota.")
        backend.now = 3000
        limiter.authenticated(actor.actor(tenant),"inference")
        assert backend.balance(suffix) == 5
        revised = RedisQuota(limits.model_copy(update={"revision":2}),backend)
        from llm_cost_router.auth.rate_limit import RateLimitUnavailable
        try:
            revised.authenticated(actor.actor(tenant),"inference")
        except RateLimitUnavailable:
            pass
        else:
            raise AssertionError("A live incompatible revision recreated quota.")
        backend.now += 3_600_000
        revised.authenticated(actor.actor(tenant),"inference")
        assert backend.balance(suffix) == 9

        overridden = quota_state(app, policy(project=2))
        first, _ = await fixture.exchange(app,actor.key,tag="original",idempotency="stable")
        replay, _ = await fixture.exchange(app,actor.key,tag="replay",idempotency="stable")
        denied, _ = await fixture.exchange(app,actor.key,tag="sse-denied",body={"prompt":"stream","stream":True,"max_tokens":12})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://offline") as client:
            retry = await client.post("/v1/completions",headers={"authorization":"Bearer "+actor.key.token.get_secret_value()},
                                      json={"prompt":"stream","stream":True,"max_tokens":12})
        assert retry.status_code == 429 and retry.headers["retry-after"] == "1"
        assert retry.headers["content-type"].startswith("application/problem+json")
        overridden.available = False
        unavailable_response, _ = await fixture.exchange(app,actor.key,tag="unavailable")
        overridden.available = True
        invalid, _ = await fixture.exchange(app,None,tag="invalid",headers=[("x-forwarded-for","203.0.113.9")])
        overridden.now = 1000
        stream, _ = await fixture.exchange(app,actor.key,tag="sse-accepted",body={"prompt":"stream","stream":True,"max_tokens":12})
        rows = (first,replay,denied,unavailable_response,invalid,stream)
        assert [r["status"] for r in rows] == [200,200,429,503,401,200]
        assert replay["replay"] and replay["request"] == first["request"]
        assert [r["calls"] for r in rows] == [1,0,0,0,0,1]
        counts = fixture.counts(tenant)
        assert counts["reservations"] == 2
        return {"policy":limits.fingerprint,"tenant":actor.organization,"project":actor.project,"cases":rows,
                "metrics":{"simultaneous":11,"accepted":10,"retry_after":1,"remaining_at_zero":0,"refill_3s":6,
                           "statuses":statuses(rows),"retry_header_extra_check":retry.status_code,
                           "calls":2,"durable":counts,"audit":privacy_metrics(tenant,actor),
                           "local_ms":{k:_latencies(v) for k,v in overridden.latencies.items()},
                           "gateway_ms":_latencies([r["ms"] for r in rows])}}


async def concurrency(root):
    async with environment(root) as (app, _, tenant):
        left, right = fixture.provision(tenant,"A"), fixture.provision(tenant,"B")
        limits = policy(overrides=(ProjectBurst(project=left.project,burst=5),ProjectBurst(project=right.project,burst=8)))
        backend = quota_state(app, limits)
        workload = [left]*6 + [right]*3
        results = await asyncio.gather(*(fixture.exchange(app,p.key,tag=f"competing-{n}") for n,p in enumerate(workload)))
        rows = [row for row,_ in results]
        assert statuses(rows[:6]) == {200:5,429:1}
        assert statuses(rows[6:]) == {200:3}
        assert backend.balance(f":project:{right.organization.hex}:{right.project.hex}") == 5
        assert backend.balance(f":organization:{left.organization.hex}") == 15
        rejected = next(r for r in rows if r["status"]==429)
        assert not rejected["calls"] and rejected["request"] is None
        assert fixture.counts(tenant)["reservations"] == 8
        with tenant.identity.sessions() as session:
            for row,project in zip(rows,workload,strict=True):
                if row["request"] is not None:
                    assert session.get(RequestOwner,row["request"]).organization_id == project.organization
        return {"policy":limits.fingerprint,"tenants":[left.organization,right.organization],"projects":[left.project,right.project],
                "metrics":{"a":statuses(rows[:6]),"b":statuses(rows[6:]),"b_remaining":5,"sdk_calls":sum(r["calls"] for r in rows),
                           "durable":fixture.counts(tenant),"audit":privacy_metrics(tenant,left,right)}}


async def credentials(root):
    async with environment(root) as (app, _, tenant):
        project = fixture.provision(tenant,"Replace")
        backend = quota_state(app, policy(project=2, credential=1))
        owner = tenant.identity.authenticate(project.root.token.get_secret_value())
        first,_ = await fixture.exchange(app,project.key,tag="original",idempotency="rotation")
        replacement = tenant.identity.issue(owner,project.principal,project=project.project,name="replacement",
                                            permissions=frozenset({Permission.INFERENCE}))
        tenant.identity.credential_status(owner,project.key.id)
        replay,_ = await fixture.exchange(app,replacement,tag="replacement",idempotency="rotation")
        denied,_ = await fixture.exchange(app,project.key,tag="revoked",idempotency="rotation")
        exhausted,_ = await fixture.exchange(app,replacement,tag="project-exhausted")
        try:
            tenant.identity.issue(tenant.identity.authenticate(replacement.token.get_secret_value()),project.principal,
                                  project=project.project,name="expansion",permissions=frozenset({Permission.AUDIT_READ}))
        except AccessDenied:
            pass
        else:
            raise AssertionError("A replacement key gained administrative privileges.")
        assert [r["status"] for r in (first,replay,denied,exhausted)] == [200,200,401,429]
        assert replay["replay"] and replay["request"] == first["request"] and replay["calls"] == 0
        assert backend.balance(f":project:{project.organization.hex}:{project.project.hex}") == 0
        with tenant.identity.sessions() as session:
            assert session.get(RequestOwner,first["request"]).credential_id == project.key.id
        return {"tenant":project.organization,"project":project.project,"original_credential":project.key.id,
                "replacement_credential":replacement.id,"metrics":{"sdk_calls":1,"replays":1,
                "durable":fixture.counts(tenant),"audit":privacy_metrics(tenant,project)}}



@asynccontextmanager
async def pending_worker(app, ledger, tenant, tag):
    body = CompletionRequest(prompt="What is the capital of France?",max_tokens=12)
    samples = (verification.Fixture(Case(id=tag,task="fixture",request=body,answer=f"Mock answer {tag}."),True,4),)
    config = verification._policies(samples)["all-applicable"]
    reliability = Reliability(ReliabilityPolicy(id="b23-fixture"),origin="synthetic_fixture")
    app.state.verification_mode, app.state.verification_policy = "selective", config
    app.state.reliability = reliability
    published: list[str] = []
    app.state.durable_verification = Scheduling(
        Publisher(Jobs(ledger,guarded=True),published.append),PayloadCipher(tenant.cfg.background_payload_key),90,8,
    )
    judge = JudgeEnvironment(MODEL_REGISTRY,app.state.providers,app.state.candidate_credentials,
                             app.state.pricing_config,app.state.pricing_registry)

    @asynccontextmanager
    async def runtime(cfg):
        yield SelectiveVerification("selective",config,judge,origin="synthetic_fixture"), reliability

    sdk = app.state.providers["openai"]._client.chat.completions
    with patch.object(sdk,"create",verification._sdk_for(samples)):
        yield body, samples[0].wire, published, runtime


def write_ring(path, purpose, secret, *, accept_legacy=True):
    path.write_text(json.dumps({
        "purpose":purpose,"active":"next","keys":{"next":secret.get_secret_value()},"accept_legacy":accept_legacy,
    }),encoding="utf8")
    return path


async def secrets(root):
    async with environment(root) as (app, ledger, tenant):
        project = fixture.provision(tenant,"Rotation")
        with TemporaryDirectory(prefix="b23-secret-fixture-") as directory:
            local = Path(directory)
            replay_key = SecretStr(Fernet.generate_key().decode())
            worker_key = SecretStr(Fernet.generate_key().decode())
            replay_path = write_ring(local/"replay.json","replay",replay_key)
            worker_path = write_ring(local/"worker.json","worker",worker_key)
            rejected = write_ring(local/"reject.json","worker",worker_key,accept_legacy=False)
            mount = local/"postgres_password"
            mount.write_bytes(b"  disposable fixture password  \r\n")
            t = perf_counter()
            assert mounted_secret(local,"postgres_password") == SecretStr("  disposable fixture password  ")
            resolution_ms = (perf_counter()-t)*1000

            async with pending_worker(app,ledger,tenant,"old-job") as (wire, case, published, runtime):
                first,_ = await fixture.exchange(app,project.key,tag=case.id,idempotency="legacy-replay",
                                                body=wire.model_dump(mode="json"))
                assert first["calls"] == 1 and len(published) == 1
                from uuid import UUID
                job_id = UUID(published[0])
                cfg = tenant.cfg.model_copy(update={"replay_keyring_file":replay_path,"background_keyring_file":worker_path})
                service = TenantRuntime(ledger.sessions,cfg,tenant.baseline)
                app.state.tenant_runtime = service
                from llm_cost_router.auth.maintenance import review_keyring
                assert service.audit is not None
                try:
                    review_keyring(service.audit,cfg,"worker",rejected)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Retirement accepted a pending job dependency.")
                assert review_keyring(service.audit,cfg,"worker",worker_path)["retained"] == 1
                replay,_ = await fixture.exchange(app,project.key,tag="rotation-replay",idempotency="legacy-replay",
                                                 body=wire.model_dump(mode="json"))
                assert replay["replay"] and replay["request"]==first["request"] and not replay["calls"]
                assert service.encryption.replay is not None and service.encryption.worker is not None
                with ledger.sessions() as session:
                    assert check_retained(session,"replay",service.encryption.replay) == 1
                scoped = service.worker_ledger(job_id)
                assert scoped is not None
                jobs = Jobs(scoped,guarded=True)
                probe = Probe(case)
                binding = invocation.set(probe)
                try:
                    result = await execute(job_id,jobs,cfg,runtime=runtime)
                    duplicate = await execute(job_id,jobs,cfg,runtime=runtime)
                finally:
                    invocation.reset(binding)
                assert result == "judge_assessed" and duplicate == "not_claimed" and probe.calls == 2
                invalid,_ = await fixture.exchange(app,project.key,tag=case.id,body=wire.model_dump(mode="json"))
                invalid_job = UUID(published[-1])
                with ledger.sessions.begin() as session:
                    session.execute(update(BackgroundJob).where(BackgroundJob.id==invalid_job).values(payload=b"invalid ciphertext"))
                invalid_ledger = service.worker_ledger(invalid_job)
                assert invalid_ledger is not None and invalid["calls"] == 1
                assert await execute(invalid_job,Jobs(invalid_ledger,guarded=True),cfg,runtime=runtime) == "payload_unavailable"
                assert review_keyring(service.audit,cfg,"worker",rejected)["retained"] == 0

            app.state.durable_verification = None
            app.state.verification_mode = "off"
            fresh,_ = await fixture.exchange(app,project.key,tag="new-replay",idempotency="versioned-replay")
            assert fresh["calls"] == 1
            with ledger.sessions() as sql:
                sealed = sql.scalar(select(RequestReplay.ciphertext).where(RequestReplay.request_id==fresh["request"]))
                assert sealed and sealed.startswith(b"b23:replay:next:")
            crypt_times: dict[str,list[float]] = defaultdict(list)
            for _ in range(24):
                t = perf_counter()
                ciphertext = service.encryption.worker.encrypt(b"synthetic payload")
                crypt_times["encryption"].append((perf_counter()-t)*1000)
                t = perf_counter()
                assert service.encryption.worker.decrypt(ciphertext) == b"synthetic payload"
                crypt_times["decrypt_and_version_lookup"].append((perf_counter()-t)*1000)
            try:
                service.encryption.replay.decrypt(ciphertext)
            except InvalidToken:
                pass
            else:
                raise AssertionError("Wrong-purpose ciphertext decrypted.")
            try:
                service.encryption.worker.decrypt(ciphertext.replace(b":next:",b":obsolete:",1))
            except KeyVersionUnavailable:
                pass
            else:
                raise AssertionError("Unknown key identity decrypted.")
            return {"tenant":project.organization,"project":project.project,
                    "replay_key_ids":service.encryption.replay.key_ids,"worker_key_ids":service.encryption.worker.key_ids,
                    "metrics":{"original_calls":3,"worker_calls":probe.calls,"rotation_replays":1,
                               "invalid_worker_payload_denied":1,
                               "unsafe_retirement_denied":1,"retirement_ready":1,"unknown_key_denied":1,
                               "wrong_purpose_denied":1,"legacy_replay":True,"new_replay_version":"next",
                               "durable":fixture.counts(tenant),"audit":privacy_metrics(tenant,project),
                               "local_ms":{"mounted_resolution":{"count":1,"p50":resolution_ms},
                                           **{k:_latencies(v) for k,v in crypt_times.items()}}}}


async def audit(root):
    async with environment(root,versioned=True) as (app, ledger, tenant):
        first, foreign = fixture.provision(tenant,"Audit"), fixture.provision(tenant,"Foreign")
        auditor = fixture.operator(tenant,first)
        owner = tenant.identity.authenticate(first.root.token.get_secret_value())
        older = tenant.identity.issue(owner,first.principal,project=None,name="legacy-owner",
                                     permissions=frozenset({Permission.KEY_CREATE}))
        legacy_owner = tenant.identity.authenticate(older.token.get_secret_value())
        audit_read_key = tenant.identity.provision_audit_reader(legacy_owner,project=first.project)
        read_actor = tenant.identity.authenticate(audit_read_key.token.get_secret_value())
        assert read_actor.permissions == {Permission.AUDIT_READ} and read_actor.project == first.project
        limited = fixture.role_key(tenant,first,"developer",frozenset({Permission.INFERENCE}))
        restricted = tenant.identity.authenticate(limited.token.get_secret_value())
        try:
            tenant.identity.membership(restricted,restricted.principal,role="owner",active=True)
        except AccessDenied:
            pass
        else:
            raise AssertionError("Unauthorized role change succeeded.")
        scratch = tenant.identity.issue(owner,first.principal,project=first.project,name="rotate",
                                        permissions=frozenset({Permission.INFERENCE}))
        tenant.identity.credential_status(owner,scratch.id)
        tenant.identity.credential_status(owner,scratch.id)
        auditor.revise_budget(first.period,Decimal(11),1)
        baseline = fixture.approve(tenant,first,"baseline")
        candidate = fixture.approve(tenant,first,"candidate")
        auditor.activate_policy(baseline,0,reason="baseline")
        auditor.activate_policy(candidate,1,reason="review")
        auditor.rollback_policy(baseline,2,reason="incident")
        scope = tenant.services(first.actor(tenant)).learning.scope
        experiment = Experiment(id=uuid4(),name="controlled",scope=scope,control=baseline,candidate=candidate,mode="shadow")
        auditor.register_experiment(experiment)
        auditor.start_experiment(experiment.id)
        auditor.stop_experiment(experiment.id)
        quota_state(app,policy(project=1))
        valid,_ = await fixture.exchange(app,first.key,tag="billed")
        denied,_ = await fixture.exchange(app,first.key,tag="quota-denied")
        invalid,_ = await fixture.exchange(app,None,tag="invalid")
        cross,_ = await fixture.exchange(app,foreign.key,tag="foreign",path=f"/v1/requests/{valid['request']}",method="GET")
        assert [r["status"] for r in (valid,denied,invalid,cross)] == [200,429,401,404]
        with patch("llm_cost_router.auth.administration.append",side_effect=OperationalError(None,None,RuntimeError("offline"))):
            try:
                auditor.revise_budget(first.period,Decimal(99),2)
            except OperationalError:
                pass
            else:
                raise AssertionError("The budget mutation committed without the mandatory event.")
        assert auditor.budget(first.period)[0].capacity == Decimal(11)
        assert auditor.usage().known_usd > 0
        before = fixture.counts(tenant)
        with patch("llm_cost_router.auth.audit.append",side_effect=OperationalError(None,None,RuntimeError("offline"))):
            denied_again,_ = await fixture.exchange(app,first.key,tag="audit-outage")
        assert denied_again["status"] == 429 and fixture.counts(tenant) == before
        assert tenant.audit is not None
        timings = []
        for _ in range(12):
            start = perf_counter()
            owned = auditor.audit_events(limit=200)
            timings.append((perf_counter()-start)*1000)
            assert all(row.organization_id==first.organization and row.project_id==first.project for row in owned)
        assert not {row.id for row in owned} & {row.id for row in fixture.operator(tenant,foreign).audit_events(limit=200)}
        page = auditor.audit_events(limit=2)
        at = page[-1].at
        rest = auditor.audit_events(limit=2,cursor=(at.replace(tzinfo=UTC) if at.tzinfo is None else at,page[-1].id))
        assert not {row.id for row in page} & {row.id for row in rest}
        observed = privacy_metrics(tenant,first,foreign)
        assert observed[Event.KEY_REVOKED] == observed[Event.BUDGET_REVISED] == 1
        assert observed[Event.POLICY_ACTIVATED] == 2 and observed[Event.POLICY_ROLLED_BACK] == 1
        assert observed[Event.OBJECT_DENIED] == 1
        return {"tenant":first.organization,"project":first.project,"metrics":{"statuses":statuses((valid,denied,invalid,cross)),
                "events":observed,"mandatory_failure_rolled_back":1,"denial_projection_failure":1,
                "known_usd":auditor.usage().known_usd,"sdk_calls":1,"durable":before,
                "local_ms":{"scoped_query":_latencies(timings)}}}


async def retention(root):
    async with environment(root) as (app, ledger, tenant):
        project = fixture.provision(tenant,"Retention")
        assert tenant.audit is not None
        now = datetime.now(UTC)
        boundary = now - timedelta(days=31)
        async with pending_worker(app,ledger,tenant,"retained-job") as (wire,case,_,_):
            first,_ = await fixture.exchange(app,project.key,tag=case.id,idempotency="retained",
                                            body=wire.model_dump(mode="json"))
            second,_ = await fixture.exchange(app,project.key,tag=case.id,body=wire.model_dump(mode="json"))
        assert first["calls"] == second["calls"] == 1
        before = fixture.counts(tenant)
        auditor = fixture.operator(tenant,project)
        known = auditor.usage().known_usd
        with ledger.sessions.begin() as session:
            session.execute(update(BackgroundJob).where(BackgroundJob.request_id==second["request"])
                            .values(state="reconciliation_required",reason="synthetic_uncertain_dispatch"))
            expired = [append(session,Event.AUTH_DENIED,"denied") for _ in range(3)]
            exact = append(session,Event.AUTH_DENIED,"denied")
            session.flush()
            session.execute(update(SecurityEvent).where(SecurityEvent.id.in_(expired)).values(at=boundary-timedelta(seconds=1)))
            session.execute(update(SecurityEvent).where(SecurityEvent.id==exact).values(at=boundary))
        rule = RetentionPolicy(name="fixture",days=30,batch=2,events=(Event.AUTH_DENIED,))
        start = perf_counter()
        dry = retain(tenant.audit,rule,boundary,clock=lambda:now)
        dry_ms = (perf_counter()-start)*1000
        start = perf_counter()
        executed = retain(tenant.audit,rule,boundary,execute=True,clock=lambda:now)
        execute_ms = (perf_counter()-start)*1000
        assert dry.candidates==2 and dry.removed==0 and dry.more
        assert executed.candidates==executed.removed==2 and executed.more
        with ledger.sessions() as session:
            assert session.get(SecurityEvent,exact) is not None
            assert session.scalar(select(RequestReplay.ciphertext)) is not None
            assert session.scalar(select(BackgroundJob.payload)) is not None
            assert session.scalar(select(BackgroundJob.payload).where(BackgroundJob.state=="reconciliation_required")) is not None
            assert len(list(session.scalars(select(SecurityEvent).where(SecurityEvent.id.in_(expired))))) == 1
            evidence = session.scalar(select(SecurityEvent).where(SecurityEvent.event==Event.RETENTION))
            assert evidence and evidence.removed_count == 2
        replay,_ = await fixture.exchange(app,project.key,tag="retained-replay",idempotency="retained",
                                         body=wire.model_dump(mode="json"))
        assert replay["replay"] and not replay["calls"] and auditor.usage().known_usd == known
        assert fixture.counts(tenant) == before
        return {"tenant":project.organization,"project":project.project,"metrics":{
            "population":3,"candidates_in_first_batch":dry.candidates,"removed":executed.removed,"boundary_retained":1,
            "further_eligible":1,"replays":1,"sdk_calls":2,"preserved":before,"audit":privacy_metrics(tenant,project),
            "local_ms":{"dry_run":{"count":1,"p50":dry_ms},"execute":{"count":1,"p50":execute_ms}},
        }}

