"""ASGI and durable-worker security experiments using disposable accounting and mocked SDKs."""

import asyncio
import json
from collections import Counter, defaultdict
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select, update
from sqlalchemy.exc import OperationalError

from llm_cost_router import settings
from llm_cost_router.api.authentication import _credential
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.auth.administration import TenantAdmin
from llm_cost_router.auth.identity import IssuedCredential, RequestPrincipal, _digest, project_scope
from llm_cost_router.auth.permissions import AccessDenied, OwnedResourceUnavailable, Permission as P
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.benchmarking import adaptive_optimization as b21, budgets, verification
from llm_cost_router.benchmarking.adaptive_foundation import window
from llm_cost_router.benchmarking.fixtures import Probe, invocation
from llm_cost_router.benchmarking.intelligent import FIXTURE, synthetic_history
from llm_cost_router.benchmarking.metrics import Case, _latencies
from llm_cost_router.benchmarking.runner import _fixtures_for, _scope, isolated_gateway
from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy
from llm_cost_router.cost.budget_proposal import BudgetAdmissionError, ReservationProposal
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.database.adaptive_models import AdaptiveDecisionRecord
from llm_cost_router.database.background_models import BackgroundJob
from llm_cost_router.database.budget_models import Reservation
from llm_cost_router.database.identity_models import ApiCredential, Principal, RequestOwner
from llm_cost_router.database.job_guard import active_claim
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.evaluation.judge import JudgeEnvironment
from llm_cost_router.learning.adaptation import AdaptivePolicy, Context, Evidence, rerank, retrieve
from llm_cost_router.learning.experiments import Experiment
from llm_cost_router.learning.history import read_history
from llm_cost_router.learning.feedback import LearningStore
from llm_cost_router.learning.registry import Bundle, RegistryConflict, deployments
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.reliability.policy import ReliabilityPolicy
from llm_cost_router.reliability.runtime import Reliability
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.prediction_evidence import EvidenceBook, QualityObservation
from llm_cost_router.router.ranking import rank_candidates
from llm_cost_router.router.router import Router
from llm_cost_router.verification.selective import SelectiveVerification
from llm_cost_router.workers.payload import PayloadCipher
from llm_cost_router.workers.publisher import Publisher
from llm_cost_router.workers.repository import Jobs
from llm_cost_router.workers.runtime import execute
from llm_cost_router.workers.scheduling import Scheduling

MODES = ("authentication", "rbac", "isolation", "concurrency", "idempotency", "policy-ownership", "worker-isolation")
FIXTURE_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class ProjectFixture:
    organization: UUID
    principal: UUID
    project: UUID
    period: UUID
    key: IssuedCredential = field(repr=False)
    root: IssuedCredential = field(repr=False)

    def actor(self, state: TenantRuntime) -> RequestPrincipal:
        return state.identity.authenticate(self.key.token.get_secret_value(), self.project)


def provision(state: TenantRuntime, name: str, *, capacity: str = "10", parent: ProjectFixture | None = None) -> ProjectFixture:
    authority = state.identity
    if parent is None:
        org, principal, root = authority.bootstrap(f"Organization {name}", f"Owner {name}")
    else:
        org, principal, root = parent.organization, parent.principal, parent.root
    owner = authority.authenticate(root.token.get_secret_value())
    project = authority.add_project(owner, f"Project {name}")
    key = authority.issue(owner, principal, project=project, name="project authority",
                          permissions=frozenset(P) - {P.MEMBER_MANAGE, P.MEMBER_READ, P.PROJECT_MANAGE, P.ORGANIZATION})
    actor = authority.authenticate(key.token.get_secret_value())
    admin = TenantAdmin(state, actor)
    admin.create_budget(label="fixture-usd")
    now = datetime.now(UTC)
    period = admin.add_budget_period(now - timedelta(days=1), now + timedelta(days=1), Decimal(capacity))
    return ProjectFixture(org, principal, project, period, key, root)


def role_key(state: TenantRuntime, project: ProjectFixture, role, permissions: frozenset[P]) -> IssuedCredential:
    authority = state.identity
    owner = authority.authenticate(project.root.token.get_secret_value())
    principal = authority.add_principal(owner, f"Fixture {role}", kind="service" if role == "service" else "human", role=role)
    authority.assign_project(owner, principal, project.project, role=role)
    return authority.issue(owner, principal, project=project.project, name=f"{role} project key", permissions=permissions)


def pricing(exact=False):
    config = _fixtures_for(set(FIXTURE))
    if not exact:
        return config
    return config.model_copy(update={"records": tuple(row.model_copy(update={
        "rates": row.rates.model_copy(update={"standard_input": Decimal(0), "standard_output": Decimal(500000),
                                             "cached_input": Decimal(0), "cache_write_5m": Decimal(0), "cache_write_1h": Decimal(0)}),
    }) for row in config.records)})


@asynccontextmanager
async def environment(root: Path, *, exact=False, versioned=False):
    async with isolated_gateway(pricing(exact), 2, root) as (app, ledger):
        cfg = settings.get_settings().model_copy(update={
            "tenant_mode": "authenticated", "provider_ledger_enabled": True, "budget_mode": "guarded",
            "budget_scope": None, "budget_policy_file": None, "learning_scope": None, "learning_provenance": "unverified",
            "routing_mode": "intelligent" if versioned else "legacy", "routing_experiment_id": None,
            "candidate_evidence_file": None, "versioned_routing_enabled": versioned, "verification_mode": "off",
            "request_idempotency_mode": "trusted_scope", "request_idempotency_key": SecretStr(Fernet.generate_key().decode()),
            "background_payload_key": SecretStr(Fernet.generate_key().decode()), "job_idempotency_mode": "guarded",
            "background_job_mode": "off",
        })
        tenant = TenantRuntime(ledger.sessions, cfg, b21.baseline_policy())
        if exact:
            tenant.template = BudgetPolicy(scope="fixture-template", hard=HardPolicy(id="fixture-reservation"))
        tenant.check_schema()
        app.state.tenant_runtime, app.state.tenant_required = tenant, True
        app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), FIXTURE_MODEL)))
        app.state.routing_mode = cfg.routing_mode
        app.state.verification_mode = "off"
        app.state.candidate_credentials = dict.fromkeys(app.state.providers, True)
        if versioned:
            physical = synthetic_history(app.state.pricing_config, datetime.now(UTC))
            app.state.candidate_history = EvidenceBook(physical.model_copy(update={"records": tuple(
                row.model_copy(update={"method": b21.METRIC.prediction_method}) if isinstance(row, QualityObservation) else row
                for row in physical.records
            )}))
            app.state.experimental_routing_evidence = True
        yield app, ledger, tenant


async def exchange(app, key: IssuedCredential | None, *, tag: str, project: UUID | None = None,
                   path="/v1/completions", method="POST", headers=None, body=None, idempotency: str | None = None):
    wire = (CompletionRequest.model_validate(body or {"prompt": "Identify the controlled fixture.", "max_tokens": 12})
            if path == "/v1/completions" else CompletionRequest(prompt="Internal fixture.", max_tokens=12))
    probe = Probe(Case(id=tag, task="fixture", request=wire, answer=f"Mock answer {tag}."))
    binding = invocation.set(probe)
    requested = list(headers or ())
    if key is not None:
        requested.append(("authorization", "Bearer " + key.token.get_secret_value()))
    if project is not None:
        requested.append(("x-project-id", str(project)))
    if idempotency:
        requested.append(("idempotency-key", idempotency))
    start = perf_counter()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            result = await client.request(method, path, headers=requested, json=wire.model_dump(mode="json") if path == "/v1/completions" else body)
    finally:
        invocation.reset(binding)
    packet: dict[str, Any]
    if result.headers.get("content-type", "").startswith("text/event-stream"):
        events = [(item.split("\n", 1)[0], json.loads(item.split("\ndata: ", 1)[1]))
                  for item in result.text.split("\n\n") if item.startswith("event: ")]
        packet = next((payload for event, payload in events if event == "event: final"), {})
        packet["output"] = "".join(payload["delta"] for event, payload in events if event == "event: delta")
    else:
        packet = result.json()
    owned = ((packet.get("financial") or {}).get("request_accounting") or {}).get("accounting_id")
    return {"case": tag, "status": result.status_code, "code": packet.get("error_code"), "calls": probe.calls,
            "request": UUID(owned) if owned else None, "model": packet.get("model"), "output": packet.get("output"),
            "replay": result.headers.get("idempotency-replayed") == "true", "challenge": result.headers.get("www-authenticate"),
            "ms": (perf_counter() - start) * 1000}, packet


def counts(tenant: TenantRuntime) -> dict[str, int]:
    with tenant.identity.sessions() as sql:
        return {k: sql.scalar(select(func.count()).select_from(model)) or 0 for k, model in (
            ("requests", RequestOwner), ("reservations", Reservation), ("attempts", ProviderCall), ("jobs", BackgroundJob),
        )}


async def authentication(root: Path) -> dict:
    timing: dict[str, list[float | None]] = defaultdict(list)
    cases = []
    async with environment(root) as (app, _, tenant):
        project = provision(tenant, "A")
        saved = project.key.token.get_secret_value()
        from starlette.datastructures import Headers
        from hmac import compare_digest
        digest = _digest(saved)
        actor = project.actor(tenant)
        api = tenant.identity
        for _ in range(25):
            budgets.timed(timing["credential_extraction"], _credential, Headers({"authorization": "Bearer " + saved}), b"")
            assert budgets.timed(timing["verifier_digest_and_compare"],lambda: compare_digest(_digest(saved),digest))
            with api.sessions() as session:
                budgets.timed(timing["principal_and_membership"],api._rights,session,actor.organization,actor.principal,actor.project)
            budgets.timed(timing["permission_lookup"],actor.require,P.INFERENCE,project=True)
            budgets.timed(timing["project_and_replay_scope"],lambda: (actor.scope,actor.replay_scope))
            budgets.timed(timing["credential_and_context"],api.authenticate,saved)
        owner = api.authenticate(project.root.token.get_secret_value())
        expired = api.issue(owner, project.principal, project=project.project, name="expires", permissions=frozenset({P.INFERENCE}))
        revoked = api.issue(owner, project.principal, project=project.project, name="revoked", permissions=frozenset({P.INFERENCE}))
        disabled = api.issue(owner, project.principal, project=project.project, name="disabled", permissions=frozenset({P.INFERENCE}))
        inactive = role_key(tenant, project, "developer", frozenset({P.INFERENCE}))
        suspended = role_key(tenant, project, "developer", frozenset({P.INFERENCE}))
        inactive_actor = api.authenticate(inactive.token.get_secret_value())
        suspended_actor = api.authenticate(suspended.token.get_secret_value())
        with api.sessions.begin() as sql:
            sql.execute(update(ApiCredential).where(ApiCredential.id == expired.id)
                        .values(expires_at=datetime.now(UTC)-timedelta(seconds=1)))
            sql.execute(update(Principal).where(Principal.id == inactive_actor.principal).values(active=False))
        api.membership(owner, suspended_actor.principal, role="developer", active=False)
        api.credential_status(owner, revoked.id)
        api.credential_status(owner, disabled.id, revoke=False)
        read_only = role_key(tenant, project, "viewer", frozenset({P.MODELS, P.USAGE}))
        for name, key, expect, headers in (
            ("valid", project.key, 200, ()), ("missing", None, 401, ()),
            ("wrong_secret", None, 401, (("authorization", "Bearer " + saved[:-1] + ("a" if saved[-1] != "a" else "b")),)),
            ("malformed", None, 401, (("authorization", "Basic invalid"),)),
            ("duplicate", project.key, 401, (("authorization", "Bearer fake"),)),
            ("alternate_header", project.key, 401, (("x-api-key", "invalid"),)),
            ("empty_token", None, 401, (("authorization", "Bearer "),)),
            ("unknown_id", None, 401, (("authorization","Bearer llm22_" + uuid4().hex + "_" + "a"*43),)),
            ("expired", expired, 401, ()), ("revoked", revoked, 401, ()), ("disabled_key", disabled, 401, ()),
            ("disabled_principal", inactive, 401, ()), ("disabled_membership", suspended, 401, ()),
            ("restricted", read_only, 403, ()),
        ):
            before = counts(tenant)
            row, _ = await exchange(app, key, tag=name, headers=headers)
            assert row["status"] == expect
            after = counts(tenant)
            if expect != 200:
                assert not row["calls"] and before == after and not row["replay"]
            if expect == 401:
                assert row["challenge"] == "Bearer"
            cases.append({**row, "expected": expect, "persistent_delta": {k: after[k]-before[k] for k in after}})
        api.project_status(owner, project.project, active=False)
        row, _ = await exchange(app, project.key, tag="project_disabled")
        assert row["status"] == 403 and not row["calls"]
        cases.append(row)
        api.project_status(owner, project.project, active=True)
        with patch.object(api, "sessions", side_effect=OperationalError(None, None, RuntimeError("fixture storage failure"))):
            row, _ = await exchange(app, project.key, tag="identity_store_unavailable")
        assert row["status"] == 503 and not row["calls"]
        cases.append(row)
        api.suspend_organization(owner)
        row, _ = await exchange(app, project.key, tag="organization_disabled")
        assert row["status"] == 401 and not row["calls"]
        cases.append(row)
        totals = counts(tenant)
        with api.sessions() as sql:
            credentials = list(sql.scalars(select(ApiCredential)))
            assert all(saved not in repr(row.__dict__) for row in credentials)
        timing["gateway"] = [r["ms"] for r in cases]
        timing["authorized_gateway"] = [r["ms"] for r in cases if r["status"] == 200]
    return {"cases": cases, "metrics": {"requests": len(cases), "status": dict(Counter(r["status"] for r in cases)),
        "sdk_calls": sum(r["calls"] for r in cases), "unauthorized_calls": sum(r["calls"] for r in cases if r["status"] != 200),
        "durable_counts": totals, "plaintext_rows": 0, "local_ms": {k: _latencies(v) for k,v in timing.items()}}}


def operator(tenant: TenantRuntime, project: ProjectFixture) -> TenantAdmin:
    return TenantAdmin(tenant, project.actor(tenant))


def versioned_bundle(tenant: TenantRuntime, project: ProjectFixture, alias: str):
    services = tenant.services(project.actor(tenant))
    assert services.registry is not None
    registry = services.registry
    config = registry.baseline.model_copy(update={"id": alias})
    return registry, Bundle(scope=registry.scope, routing=config, deployments=deployments(config, MODEL_REGISTRY), finance=registry.finance)


def approve(tenant: TenantRuntime, project: ProjectFixture, alias: str):
    registry, bundle = versioned_bundle(tenant, project, alias)
    admin = operator(tenant, project)
    identifier = admin.register_policy(bundle)
    admin.approve_policy(identifier, *b21.approval(registry, bundle), reason="review")
    return identifier


def checked(action, allowed: bool) -> bool:
    try:
        action()
    except (AccessDenied, OwnedResourceUnavailable, BudgetAdmissionError, RegistryConflict):
        assert not allowed
        return False
    assert allowed
    return True


async def rbac(root: Path) -> dict:
    rows = []
    async with environment(root, versioned=True) as (app, _, tenant):
        project = provision(tenant, "RBAC")
        owner = operator(tenant, project)
        first = approve(tenant, project, "rbac-baseline")
        owner.activate_policy(first, 0, reason="baseline")
        second = approve(tenant, project, "rbac-candidate")
        permissions = {
            "administrator": {P.INFERENCE,P.USAGE,P.BUDGET_READ,P.BUDGET_MANAGE,P.POLICY_REGISTER,P.EXPERIMENT_MANAGE,
                              P.KEY_CREATE,P.KEY_REVOKE,P.POLICY_READ},
            "developer": {P.INFERENCE,P.FEEDBACK,P.OWN_REQUEST},
            "viewer": {P.USAGE,P.BUDGET_READ,P.POLICY_READ},
            "service": {P.INFERENCE,P.MODELS},
        }
        keys = {role: role_key(tenant, project, role, frozenset(values)) for role,values in permissions.items()}
        keys["owner"] = project.key
        for role, key in keys.items():
            actor = tenant.identity.authenticate(key.token.get_secret_value())
            admin = TenantAdmin(tenant, actor)
            inference, _ = await exchange(app, key, tag=f"{role}-inference")
            usage_result, _ = await exchange(app, key, tag=f"{role}-usage", path="/v1/usage", method="GET")
            assert inference["status"] == (403 if role == "viewer" else 200)
            assert usage_result["status"] == (200 if role in ("owner","administrator","viewer") else 403)
            assert not usage_result["calls"] and inference["calls"] == int(inference["status"] == 200)
            registry, trial = versioned_bundle(tenant, project, f"rbac-{role}")
            registered = None
            if role in ("owner","administrator"):
                registered = admin.register_policy(trial)
            else:
                assert not checked(lambda: admin.register_policy(trial), False)
            matrix = {
                "budget_read": checked(lambda: admin.budget(project.period), role in ("owner","administrator","viewer")),
                "policy_register": registered is not None,
                "policy_approve": checked(lambda: admin.approve_policy(registered or first, *b21.approval(registry, trial),
                                                                       reason="review"), role == "owner"),
                "policy_activate": checked(lambda: admin.activate_policy(second, 1, reason="review"), role == "owner"),
                "budget_mutate": checked(lambda: admin.revise_budget(project.period, Decimal(10), 2 if role=="owner" else 1),
                                         role in ("owner","administrator")),
            }
            if role == "owner":
                assert owner.rollback_policy(first, 2, reason="incident").id == first
            else:
                assert not checked(lambda: admin.rollback_policy(first, 3, reason="incident"), False)
            if role in ("owner", "administrator"):
                created = tenant.identity.issue(actor, actor.principal, project=project.project, name="attenuated",
                                                permissions=frozenset({P.INFERENCE}))
                tenant.identity.credential_status(actor, created.id)
                experiment = Experiment(id=uuid4(), name=f"rbac-{role}", scope=registry.scope, control=first,
                                        candidate=second, mode="shadow")
                admin.register_experiment(experiment)
                admin.start_experiment(experiment.id)
                admin.stop_experiment(experiment.id)
            else:
                assert not checked(lambda: tenant.identity.issue(actor, actor.principal, project=project.project, name="denied",
                                                                 permissions=frozenset({P.INFERENCE})), False)
            if role != "owner":
                assert not checked(lambda: tenant.identity.membership(actor, actor.principal, role="owner", active=True), False)
            rows.append({"role": role, "principal": actor.principal, "credential": actor.credential,
                         "http": [inference,usage_result], "matrix": matrix})
        root_actor = tenant.identity.authenticate(project.root.token.get_secret_value())
        tenant.identity.add_principal(root_actor, "Authorized member", kind="human", role="viewer")
    return {"cases": rows, "metrics": {"roles": len(rows), "http_requests": len(rows)*2,
        "sdk_calls": sum(r["http"][0]["calls"] for r in rows), "unauthorized_mutations": 0}}


async def isolation(root: Path) -> dict:
    async with environment(root, exact=True) as (app, ledger, tenant):
        a, b = provision(tenant, "A"), provision(tenant, "B", capacity="20")
        a2 = provision(tenant, "A2", parent=a)
        b2 = provision(tenant, "B2", parent=b)
        from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
        sdk = app.state.providers["openai"]._client.chat.completions
        generate = sdk.create
        async def charges(**kwargs):
            result = await generate(**kwargs)
            amount = {"a": 6, "b": 14}.get(invocation.get().case.id, 2)
            usage = CompletionUsage(prompt_tokens=2, completion_tokens=amount, total_tokens=2+amount,
                                    prompt_tokens_details=PromptTokensDetails(cached_tokens=0))
            return result.model_copy(update={"usage": usage})
        sdk.create = charges
        first, _ = await exchange(app, a.key, tag="a", body={"prompt":"A private fixture", "max_tokens":6})
        second, _ = await exchange(app, b.key, tag="b", body={"prompt":"B private fixture", "max_tokens":14})
        assert first["status"] == second["status"] == 200
        usd_a, usd_b = operator(tenant,a).budget(a.period)[0], operator(tenant,b).budget(b.period)[0]
        assert (usd_a.spent, usd_a.available, usd_b.spent, usd_b.available) == (Decimal(3),Decimal(7),Decimal(7),Decimal(13))
        before = counts(tenant)
        denial, _ = await exchange(app, a.key, tag="insufficient-a", body={"prompt":"A denied fixture", "max_tokens":8})
        assert denial["status"] == 409 and not denial["calls"]
        assert counts(tenant)["reservations"] == before["reservations"]
        assert operator(tenant,b).budget(b.period)[0] == usd_b
        lookup, _ = await exchange(app, a.key, tag="foreign-request", path=f"/v1/requests/{second['request']}", method="GET")
        other_project, _ = await exchange(app, a.key, tag="foreign-project", project=a2.project)
        assert lookup["status"] == 404 and other_project["status"] == 403 and not other_project["calls"]
        with ledger.sessions() as sql:
            good_attempt = sql.scalar(select(ProviderCall.id).where(ProviderCall.request_id == first["request"]))
            foreign_attempt = sql.scalar(select(ProviderCall.id).where(ProviderCall.request_id == second["request"]))
        feedback, _ = await exchange(app, a.key, tag="own-feedback", path=f"/v1/requests/{first['request']}/feedback",
                                    body={"answer":str(good_attempt), "metric":"satisfaction","value":"positive"})
        denied_feedback, _ = await exchange(app, a.key, tag="foreign-feedback", path=f"/v1/requests/{second['request']}/feedback",
                                            body={"answer":str(foreign_attempt), "metric":"satisfaction","value":"positive"})
        assert feedback["status"] == 200 and denied_feedback["status"] == 404
        a_admin = operator(tenant,a)
        assert not checked(lambda: a_admin.budget(b.period), False)
        assert not checked(lambda: a_admin.revise_budget(b.period, Decimal(90), 1), False)
        assert not checked(lambda: a_admin.feedback_history(second["request"]), False)
        a_usage, usage = await exchange(app, a.key, tag="usage-a", path="/v1/usage", method="GET")
        org_usage, org = await exchange(app, a.root, tag="usage-a-org", path="/v1/usage", method="GET")
        assert a_usage["status"] == org_usage["status"] == 200
        assert usage == org and a_admin.usage().known_usd == Decimal(3) and operator(tenant,b).usage().known_usd == Decimal(7)
        assert usage["by_credential"] == {str(a.key.id):"3.000000"} and usage["by_period"] == {str(a.period):"3.000000"}
        a_records = read_history(tenant.services(a.actor(tenant)).learning, window(), origin="unverified")
        assert {row.features.request for row in a_records} >= {first["request"]}
        assert second["request"] not in {row.features.request for row in a_records}
        assert a_admin.history(window())["requests"] == 0
        query_timings: dict[str,list[float | None]] = defaultdict(list)
        for _ in range(12):
            budgets.timed(query_timings["authorized_lookup"],a_admin.request,first["request"])
            budgets.timed(query_timings["denied_lookup"],checked,lambda: a_admin.request(second["request"]),False)
            budgets.timed(query_timings["scoped_history"],read_history,tenant.services(a.actor(tenant)).learning,
                          window(),origin="unverified")
        result = [first,second,denial,lookup,other_project,feedback,denied_feedback,a_usage,org_usage]
    return {"cases": result, "scope_ids": [x.project for x in (a,a2,b,b2)],
            "metrics": {"sdk_calls":sum(r["calls"] for r in result), "foreign_disclosures":0, "foreign_mutations":0,
                        "settled_a_usd":usd_a.spent, "available_a_usd":usd_a.available,
                        "settled_b_usd":usd_b.spent, "available_b_usd":usd_b.available, "denial_hold_usd":"8",
                        "local_ms":{name:_latencies(values) for name,values in query_timings.items()}}}


async def idempotency(root: Path) -> dict:
    async with environment(root) as (app, _, tenant):
        a,b = provision(tenant,"A"),provision(tenant,"B")
        a2=provision(tenant,"sibling",parent=a)
        key = "shared-fixture-key"
        a_first, _ = await exchange(app,a.key,tag="A-original",idempotency=key)
        b_first, _ = await exchange(app,b.key,tag="B-original",idempotency=key)
        fork, _ = await exchange(app,a2.key,tag="same-key-sibling",idempotency=key)
        dev = role_key(tenant,a,"developer",frozenset({P.INFERENCE}))
        different, _ = await exchange(app,dev,tag="same-key-different-principal",idempotency=key)
        replays = [(await exchange(app,x.key,tag=f"replay-{n}",idempotency=key))[0] for n,x in enumerate((a,b))]
        assert [x["request"] for x in replays] == [a_first["request"], b_first["request"]]
        assert [x["output"] for x in replays] == [a_first["output"], b_first["output"]]
        assert all(x["replay"] and x["calls"] == 0 for x in replays)
        owner = tenant.identity.authenticate(a.root.token.get_secret_value())
        tenant.identity.credential_status(owner,a.key.id)
        revoked, _ = await exchange(app,a.key,tag="revoked-replay",idempotency=key)
        replacement = tenant.identity.issue(owner,a.principal,project=a.project,name="replacement",permissions=frozenset({P.INFERENCE}))
        restored, _ = await exchange(app,replacement,tag="replacement-replay",idempotency=key)
        conflict, _ = await exchange(app,replacement,tag="changed-body",idempotency=key,body={"prompt":"Different request","max_tokens":12})
        cross, _ = await exchange(app,replacement,tag="cross-tenant-selector",idempotency=key,project=b.project)
        assert revoked["status"] == 401 and restored["output"] == a_first["output"] and restored["replay"]
        assert conflict["status"] == 409 and cross["status"] == 403 and not cross["calls"]
        remaining_a = tenant.identity.issue(owner,a.principal,project=a.project,name="budget-admin",
                                           permissions=frozenset({P.BUDGET_MANAGE}))
        TenantAdmin(tenant,tenant.identity.authenticate(remaining_a.token.get_secret_value())).revise_budget(a.period,Decimal(0),1)
        exhausted, _ = await exchange(app,replacement,tag="exhausted-replay",idempotency=key)
        assert exhausted["replay"] and exhausted["status"] == 200 and not exhausted["calls"]
        member = tenant.identity.authenticate(dev.token.get_secret_value())
        tenant.identity.assign_project(owner,member.principal,a.project,role="viewer")
        removed, _ = await exchange(app,dev,tag="permission-removed-replay",idempotency=key)
        tenant.identity.project_status(owner,a.project,active=False)
        disabled, _ = await exchange(app,replacement,tag="project-disabled-replay",idempotency=key)
        tenant.identity.project_status(owner,a.project,active=True)
        tenant.identity.suspend_organization(owner)
        suspended, _ = await exchange(app,replacement,tag="suspended-replay",idempotency=key)
        assert (removed["status"],disabled["status"],suspended["status"]) == (403,403,401)
        assert not any(row["output"] or row["replay"] or row["calls"] for row in (removed,disabled,suspended))
        rows = [a_first,b_first,fork,different,*replays,revoked,restored,conflict,cross,exhausted,removed,disabled,suspended]
        assert len({r["request"] for r in (a_first,b_first,fork,different)}) == 4
        observed = counts(tenant)
    return {"cases":rows,"metrics":{"requests":len(rows),"sdk_calls":sum(r["calls"] for r in rows), "actual_replays":4,
                                   "cross_disclosures":0,"durable_counts":observed,
                                   "local_ms":{"authorized_replay":_latencies([r["ms"] for r in [*replays,restored,exhausted]])}}}


async def concurrency(root: Path) -> dict:
    async with environment(root) as (app, ledger, tenant):
        a, b = provision(tenant, "A"), provision(tenant, "B")
        projects = (a, b, provision(tenant, "A2", parent=a), provision(tenant, "B2", parent=b))
        sdk = app.state.providers["openai"]._client.chat.completions
        original = sdk.create
        seen = set()
        ready = asyncio.Event()

        async def simultaneous(**kwargs):
            seen.add(invocation.get().case.id)
            if len(seen) == len(projects):
                ready.set()
            async with asyncio.timeout(8):
                await ready.wait()
            return await original(**kwargs)

        with patch.object(sdk, "create", simultaneous):
            pairs = await asyncio.gather(*(exchange(app, fixture.key, tag=f"concurrent-{n}",
                                                    body={"prompt":"Concurrent fixture","max_tokens":12,"stream":n == 3})
                                           for n, fixture in enumerate(projects)))
        rows = [row for row, _ in pairs]
        assert all(row["status"] == 200 and row["request"] and row["calls"] == 1 for row in rows)
        assert [row["output"] for row in rows] == [f"Mock answer concurrent-{n}." for n in range(len(projects))]
        with ledger.sessions() as sql:
            for row, fixture in zip(rows, projects, strict=True):
                owner = sql.get(RequestOwner, row["request"])
                assert (owner.organization_id, owner.project_id, owner.principal_id, owner.credential_id) == (
                    fixture.organization, fixture.project, fixture.principal, fixture.key.id)
                reservation = sql.scalar(select(Reservation).where(Reservation.request_id == row["request"]))
                assert reservation and reservation.period_id == fixture.period
        unauthenticated, _ = await exchange(app, None, tag="anonymous-sse",
                                            body={"prompt":"Concurrent fixture","max_tokens":12,"stream":True})
        assert unauthenticated["status"] == 401 and not unauthenticated["calls"]
        cancelled = await disconnected(app,projects[0])
        with ledger.sessions() as sql:
            row = sql.scalar(select(ProviderCall).where(ProviderCall.status=="cancelled"))
            assert row is not None and sql.get(RequestOwner,row.request_id).project_id == projects[0].project
            hold = sql.scalar(select(Reservation).where(Reservation.attempt_id==row.id))
            assert hold is not None and hold.period_id == projects[0].period and hold.state == "unresolved"
        observed = counts(tenant)
    return {"cases":[*rows,unauthenticated,cancelled],"scope_ids":[p.project for p in projects],
            "metrics":{"simultaneously_dispatched":len(seen),"sdk_calls":sum(r["calls"] for r in rows)+cancelled["calls"],
                       "cross_debits":0,"cross_disclosures":0,"durable_counts":observed}}


async def disconnected(app, project: ProjectFixture) -> dict:
    wire = CompletionRequest(prompt="Disconnect after one fixture delta.",max_tokens=12,stream=True)
    probe = Probe(Case(id="disconnected-sse",task="fixture",request=wire,answer="One synthetic delta."))
    scope = _scope()
    scope["headers"].append((b"authorization",b"Bearer " + project.key.token.get_secret_value().encode()))
    delta = asyncio.Event()
    sent = False
    status = 0
    terminal = False
    adapter = app.state.providers["openai"]
    source = adapter.stream

    async def interrupted(request):
        async with aclosing(source(request)) as stream:
            async for chunk in stream:
                yield chunk
                if chunk.delta:
                    await asyncio.sleep(30)

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type":"http.request","body":wire.model_dump_json().encode(),"more_body":False}
        await delta.wait()
        return {"type":"http.disconnect"}

    async def send(message):
        nonlocal status, terminal
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            packet = message.get("body",b"")
            if b"event: delta" in packet:
                delta.set()
            terminal |= b"event: final" in packet

    binding = invocation.set(probe)
    try:
        with patch.object(adapter,"stream",interrupted):
            async with asyncio.timeout(8):
                await app(scope,receive,send)
    finally:
        invocation.reset(binding)
    assert status == 200 and probe.calls == 1 and delta.is_set() and not terminal
    return {"case":"disconnected-sse","status":status,"calls":probe.calls,"disconnected_after_delta":True,"terminal":terminal}


async def policy_ownership(root: Path) -> dict:
    async with environment(root, versioned=True) as (app, ledger, tenant):
        a,b = provision(tenant,"A"),provision(tenant,"B")
        first, second, foreign = approve(tenant,a,"a-initial"),approve(tenant,a,"a-new"),approve(tenant,b,"b-initial")
        aa,bb = operator(tenant,a),operator(tenant,b)
        aa.activate_policy(first,0,reason="baseline")
        bb.activate_policy(foreign,0,reason="baseline")
        assert not checked(lambda: aa.activate_policy(foreign,1,reason="review"),False)
        assert not checked(lambda: bb.rollback_policy(first,1,reason="incident"),False)
        dev = TenantAdmin(tenant,tenant.identity.authenticate(role_key(
            tenant,a,"developer",frozenset({P.INFERENCE})).token.get_secret_value()))
        assert not checked(lambda: dev.activate_policy(second,1,reason="review"),False)
        evidence = controlled_history(app,tenant,a,b)
        entered, release = asyncio.Event(), asyncio.Event()
        sdk = app.state.providers["openai"]._client.chat.completions
        original = sdk.create

        async def hold(**kwargs):
            entered.set()
            await release.wait()
            return await original(**kwargs)

        with patch.object(sdk,"create",hold):
            task = asyncio.create_task(exchange(app,b.key,tag="b-in-flight"))
            try:
                async with asyncio.timeout(8):
                    await entered.wait()
                aa.activate_policy(second,1,reason="review")
                aa.rollback_policy(first,2,reason="incident")
            finally:
                release.set()
                running,_ = await task
        owned,_ = await exchange(app,a.key,tag="a-after-rollback")
        assert running["status"] == owned["status"] == 200
        assert running["calls"] == owned["calls"] == 1
        with ledger.sessions() as sql:
            for item, project, expected in ((running,b,foreign),(owned,a,first)):
                row = sql.scalar(select(AdaptiveDecisionRecord).where(AdaptiveDecisionRecord.request_id == item["request"]))
                assert row and (row.scope,row.version_id) == (project_scope(project.project),expected)
        registry_a = tenant.services(a.actor(tenant)).registry
        registry_b = tenant.services(b.actor(tenant)).registry
        assert registry_a is not None and registry_b is not None
        history_a,history_b = registry_a.history(),registry_b.history()
        assert (len(history_a),len(history_b)) == (3,1)
        foreign_candidate = approve(tenant,b,"b-candidate")
        experiment = Experiment(id=uuid4(),name="b-owned-experiment",scope=registry_b.scope,
                                control=foreign,candidate=foreign_candidate,mode="shadow")
        bb.register_experiment(experiment)
        bb.experiment(experiment.id,window())
        assert not checked(lambda: aa.experiment(experiment.id,window()),False)
        assert not checked(lambda: aa.start_experiment(experiment.id),False)
    return {"cases":[running,owned],"scopes":[a.project,b.project],"histories":[history_a,history_b],
            "evidence":evidence,"foreign_experiment":experiment.id,
            "metrics":{"cross_scope_mutations":0,"denied_transitions":3,"denied_experiment_access":2,"sdk_calls":2,
                                           "active_snapshots":[first,foreign],"controlled_history_rows":84}}


def controlled_history(app, tenant: TenantRuntime, a: ProjectFixture, b: ProjectFixture) -> list[dict]:
    """Attach independent synthetic labels to real scoped ledger roots with no SDK calls."""
    now = datetime.now(UTC)
    body = b21.body()
    analysis = b21.analyze_request(body)
    context = Context(cutoff=now,task=analysis.task.primary,complexity=analysis.complexity.level,mode="unary")
    policy = b21.baseline_policy()
    baseline = rank_candidates(b21.profile(app,body,policy,now),policy,mode="unary",
                               legacy=b21.selection(b21.CHEAP),experimental_synthetic=True)
    rows = []
    prior = None
    for fixture, preferred in ((a,b21.CHEAP),(b,b21.LARGE)):
        scoped = tenant.services(fixture.actor(tenant))
        store, ledger = scoped.learning, scoped.ledger
        adaptive = AdaptivePolicy(id="b22-scope-fixture",scope=store.scope.deployment,metric=b21.METRIC,
                                  weight=Decimal(".5"),maximum_adjustment=Decimal(".2"))
        empty = retrieve(store,adaptive,context,synthetic=True)
        assert not empty.rows, [(row.features.scope,row.features.origin) for row in empty.rows]
        assert rerank(baseline,adaptive,context,empty,experimental_synthetic=True)[0] is baseline
        for alias in b21.ALIASES:
            selected = b21.selection(alias)
            limited = policy.model_copy(update={"allow":(alias,)})
            profiles = b21.profile(app,body,limited,now)
            historical = rank_candidates(profiles,limited,mode="unary",legacy=selected,experimental_synthetic=True)
            for index in range(22):
                at = now - timedelta(hours=1, seconds=index)
                source = LearningStore(ledger.sessions,store.scope,origin="synthetic" if index < 21 else "unverified",
                                       clock=lambda: at)
                correlation = b21.RequestContext(request_id=uuid4().hex,trace_id=uuid4().hex)
                parent = ledger.create_request(correlation.request_id,correlation.trace_id)
                source.enroll(parent,mode="unary",task=context.task,complexity=context.complexity)
                decision = b21.make_decision("intelligent",correlation,selected,historical,
                                             feature_schema=profiles.feature_schema,profile_version=profiles.version)
                decision = decision.model_copy(update={"at":at})
                attempt = ledger.prepare_attempt(parent,purpose="original",provider="openai",requested_model=alias,
                    decision=decision,reservation=ReservationProposal(method="buffered_text_v1",expected=Decimal(0),
                        amount=Decimal(0),input_tokens=10,output_cap=12,price_id="controlled-history",
                        provider="openai",model=alias))
                ledger.mark_dispatched(attempt,at)
                ledger.finalize(attempt,AttemptEvidence(status="completed",outcome="completed",received_response=True,
                                                        reported_model=alias,latency_ms=300))
                with ledger.sessions.begin() as sql:
                    sql.execute(update(ProviderCall).where(ProviderCall.id==attempt).values(created_at=at,finalized_at=at))
                ledger.close_foreground(parent,None,expects_verification=False)
                source.receipt(parent,attempt,complete=True,delivery="json_sent",partial=False,
                               decision=decision.bind(parent,attempt),financial_denial=None)
                correct = alias == preferred
                source.assessment(b21._assessment(parent,attempt,b21.label(correct,at),"passed" if correct else "failed")
                                  .model_copy(update={"at":at}))
        start = perf_counter()
        cohort = retrieve(store,adaptive,context,synthetic=True)
        total_ms = (perf_counter() - start) * 1000
        assert len(cohort.rows) == 42 and all(row.features.scope == store.scope.deployment for row in cohort.rows)
        assert not retrieve(store,adaptive,context).rows
        ranked, traces = rerank(baseline,adaptive,context,cohort,experimental_synthetic=True)
        assert ranked.selected and ranked.selected.alias == preferred
        # Even an accidentally mixed list is fenced again by the scorer.
        if prior is not None:
            mixed = Evidence((*cohort.rows,*prior.rows),"synthetic")
            assert rerank(baseline,adaptive,context,mixed,experimental_synthetic=True) == (ranked,traces)
        rows.append({"project":fixture.project,"preferred_model":preferred,"matching_rows":len(cohort.rows),
                     "fixture_history_ms":total_ms,"ordinary_live_rows":0,"scope":store.scope.deployment})
        prior = cohort
    return rows


async def worker_isolation(root: Path) -> dict:
    async with environment(root) as (app, ledger, tenant):
        a,b = provision(tenant,"A"),provision(tenant,"B")
        tags = ("worker-a","worker-b","worker-swap","worker-disabled","worker-stale")
        fixtures = tuple(verification.Fixture(
            Case(id=tag,task="fixture",request=CompletionRequest(prompt="What is the capital of France?",max_tokens=12),
                 answer=f"Mock answer {tag}."),True,4) for tag in tags)
        policy = verification._policies(fixtures)["all-applicable"]
        app.state.verification_mode, app.state.verification_policy = "selective", policy
        reliability = Reliability(ReliabilityPolicy(id="tenant-worker-fixture"),origin="synthetic_fixture")
        app.state.reliability = reliability
        published: list[str] = []
        base = Jobs(ledger,guarded=True)
        app.state.durable_verification = Scheduling(Publisher(base,published.append),
            PayloadCipher(tenant.cfg.background_payload_key),90,8)
        sdk = app.state.providers["openai"]._client.chat.completions
        with patch.object(sdk,"create",verification._sdk_for(fixtures)):
            results = [(await exchange(app,key,tag=tag,body=fixture.wire.request.model_dump(mode="json")))[0]
                       for key,tag,fixture in zip((a.key,b.key,a.key,b.key,a.key),tags,fixtures,strict=True)]
            assert all(r["status"] == 200 and r["calls"] == 1 for r in results)
            with ledger.sessions() as sql:
                jobs = [sql.scalar(select(BackgroundJob).where(BackgroundJob.request_id == r["request"])) for r in results]
                assert all(jobs)
                ids = [j.id for j in jobs]
                from_a = jobs[0].payload
            assert set(published) == {str(job) for job in ids}
            assert base.claim(ids[0]) is None
            assert Jobs(tenant.services(a.actor(tenant)).ledger,guarded=True).claim(ids[1]) is None
            from llm_cost_router.workers.celery_app import TASK, make_app
            local_task = make_app(tenant.cfg,broker="memory:").tasks[TASK]
            with patch("llm_cost_router.workers.celery_app.run_job") as entry:
                try:
                    local_task.apply(args=(str(ids[0]),),kwargs={"tenant_scope":project_scope(b.project)},throw=True)
                except TypeError:
                    pass
                else:
                    raise AssertionError("Celery task accepted extra tenant authority.")
                entry.assert_not_called()
            with ledger.sessions.begin() as sql:
                sql.execute(update(BackgroundJob).where(BackgroundJob.id == ids[2]).values(payload=from_a))
            owner_a = tenant.identity.authenticate(a.root.token.get_secret_value())
            owner_b = tenant.identity.authenticate(b.root.token.get_secret_value())
            tenant.identity.credential_status(owner_a,a.key.id)
            judge = JudgeEnvironment(MODEL_REGISTRY,app.state.providers,app.state.candidate_credentials,
                                     app.state.pricing_config,app.state.pricing_registry)

            @asynccontextmanager
            async def runtime(cfg):
                yield SelectiveVerification("selective",policy,judge,origin="synthetic_fixture"), reliability

            async def worker(index):
                scoped = tenant.worker_ledger(ids[index])
                assert scoped is not None
                probe = Probe(fixtures[index].wire)
                token = invocation.set(probe)
                try:
                    outcome = await execute(ids[index],Jobs(scoped,guarded=True),tenant.cfg,runtime=runtime)
                finally:
                    invocation.reset(token)
                return {"job":ids[index],"outcome":outcome,"calls":probe.calls}

            left,right,duplicate = await asyncio.gather(worker(0),worker(1),worker(0))
            if left["outcome"] == "not_claimed":
                left,duplicate = duplicate,left
            swapped = await worker(2)
            tenant.identity.project_status(owner_b,b.project,active=False)
            disabled = await worker(3)
            stale = tenant.worker_ledger(ids[4])
            assert stale is not None
            stale_jobs = Jobs(stale,guarded=True)
            claim = stale_jobs.claim(ids[4])
            assert claim
            test_hold = ReservationProposal(method="buffered_text_v1",expected=Decimal(".001"),amount=Decimal(".002"),
                input_tokens=10,output_cap=12,price_id="controlled-exposure",provider="openai",model="gpt-4o")
            binding = active_claim.set(claim.token)
            try:
                simulated = stale.prepare_attempt(claim.request_id,purpose="reference",provider="openai",
                    requested_model="gpt-4o",predecessor=claim.answer_id,reservation=test_hold)
                stale.mark_dispatched(simulated)
                with ledger.sessions.begin() as sql:
                    sql.execute(update(BackgroundJob).where(BackgroundJob.id == ids[4])
                                .values(lease_until=datetime.now(UTC)-timedelta(seconds=1)))
                assert stale_jobs.reap(1) == {"reconciliation_required":1}
                try:
                    stale.prepare_attempt(claim.request_id,purpose="judge",provider="openai",
                        requested_model="gpt-4o",predecessor=claim.answer_id,reservation=test_hold)
                except LedgerConflict:
                    pass
                else:
                    raise AssertionError("Stale worker prepared another call.")
            finally:
                active_claim.reset(binding)
            redelivery = await worker(4)
            assert redelivery["outcome"] == "not_claimed" and not redelivery["calls"]
            assert left["calls"] == right["calls"] == 2
            assert duplicate["outcome"] == "not_claimed" and not duplicate["calls"]
            assert swapped["outcome"] == "payload_unavailable" and not swapped["calls"]
            assert disabled["outcome"] == "tenant_inactive" and not disabled["calls"]
            with ledger.sessions() as sql:
                for index,within in enumerate((a,b,a,b,a)):
                    attempt_rows = sql.execute(select(ProviderCall,Reservation).join(Reservation,Reservation.attempt_id==ProviderCall.id)
                                               .where(ProviderCall.request_id==results[index]["request"])).all()
                    assert {reservation.period_id for _,reservation in attempt_rows} == {within.period}
                    assert len(attempt_rows) == (3 if index < 2 else 2 if index == 4 else 1)
                    if index < 2:
                        assert {attempt.purpose for attempt,_ in attempt_rows} == {"original","reference","judge"}
        observed = counts(tenant)
    return {"cases":results,"workers":[left,right,duplicate,swapped,disabled,redelivery],"scopes":[a.project,b.project],
            "metrics":{"sdk_calls":9,"original_calls":5,"background_calls":4,"unauthorized_calls":0,
                       "broker_metadata_rejections":1,"simulated_ambiguous_dispatches":1,
                       "cross_debits":0,"durable_counts":observed}}
