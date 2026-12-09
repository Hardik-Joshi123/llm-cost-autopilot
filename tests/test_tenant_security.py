"""B22 authentication and project boundaries through the actual ASGI application."""

from pathlib import Path
import logging
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from llm_cost_router.auth.permissions import AccessDenied, Permission
from llm_cost_router.api import app as api
from llm_cost_router.benchmarking import security_isolation as security
from llm_cost_router.cost.ledger import ProviderCallLedger
from llm_cost_router.database.ledger_models import ProviderCall
from llm_cost_router.database.identity_models import ApiCredential, ProjectRole
from llm_cost_router.observability.logging import redact_sensitive_text

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", security.MODES)
async def test_disposable_security_experiment(mode):
    result = await getattr(security, mode.replace("-", "_"))(ROOT)
    assert result["metrics"]["sdk_calls"] > 0


@pytest.mark.asyncio
async def test_colliding_project_identifiers_cannot_cross_org_constraints():
    async with security.environment(ROOT) as (_, _, tenant):
        a, b = security.provision(tenant, "A"), security.provision(tenant, "B")
        with pytest.raises(IntegrityError), tenant.identity.sessions.begin() as sql:
            sql.add(ProjectRole(organization_id=a.organization, project_id=b.project,
                                principal_id=a.principal, role="viewer", active=True))
        with tenant.identity.sessions() as sql:
            stored = sql.scalar(select(ApiCredential).where(ApiCredential.id == a.key.id))
            assert stored is not None and len(stored.verifier) == 64
            raw = a.key.token.get_secret_value()
            assert raw not in repr(stored.__dict__) and raw not in repr(a.key)
            assert raw not in redact_sensitive_text("Credential " + raw)
        assert a.key.token.get_secret_value() != b.key.token.get_secret_value()


@pytest.mark.asyncio
async def test_administrator_cannot_issue_credential_as_owner():
    async with security.environment(ROOT) as (_, _, tenant):
        project = security.provision(tenant, "A")
        admin = security.role_key(tenant, project, "administrator", frozenset({Permission.KEY_CREATE, Permission.INFERENCE}))
        actor = tenant.identity.authenticate(admin.token.get_secret_value())
        with pytest.raises(AccessDenied):
            tenant.identity.issue(actor, project.principal, project=project.project, name="denied",
                                  permissions=frozenset({Permission.INFERENCE}))


@pytest.mark.asyncio
async def test_revocation_before_dispatch_releases_hold_without_retry(monkeypatch):
    async with security.environment(ROOT) as (app, ledger, tenant):
        project = security.provision(tenant, "A")
        owner = tenant.identity.authenticate(project.root.token.get_secret_value())
        original = ProviderCallLedger.mark_dispatched

        def revoked(bound, *args):
            tenant.identity.credential_status(owner, project.key.id)
            return original(bound, *args)

        monkeypatch.setattr(ProviderCallLedger, "mark_dispatched", revoked)
        result, _ = await security.exchange(app,project.key,tag="revoked-at-dispatch")
        assert (result["status"],result["challenge"],result["calls"]) == (401,"Bearer",0)
        with ledger.sessions() as sql:
            rows = sql.scalars(select(ProviderCall)).all()
            assert len(rows) == 1 and rows[0].dispatched_at is None and rows[0].status == "not_dispatched"
        from llm_cost_router.database.budget_models import Reservation
        with ledger.sessions() as sql:
            holds = sql.scalars(select(Reservation)).all()
            assert len(holds) == 1 and holds[0].state == "released"


@pytest.mark.asyncio
async def test_secure_lifespan_checks_real_migrated_schema_without_legacy_storage(monkeypatch):
    async with security.environment(ROOT) as (_, ledger, tenant):
        monkeypatch.setattr(api.settings,"get_settings",lambda: tenant.cfg)
        monkeypatch.setattr(api.settings,"PROVIDER_LEDGER_ENABLED",True)
        monkeypatch.setattr(api,"get_session_factory",lambda: ledger.sessions)
        monkeypatch.setattr(api,"dispose_engine",lambda: None)
        monkeypatch.setattr(api,"init_db",lambda: pytest.fail("Authenticated mode wrote to legacy storage."))
        app = api.create_app()
        async with app.router.lifespan_context(app):
            project = security.provision(app.state.tenant_runtime, "A")
            schema = app.openapi()
            assert "PlatformBearer" in schema["components"]["securitySchemes"]
            assert schema["paths"]["/v1/completions"]["post"]["security"] == [{"PlatformBearer":[]}]
            assert schema["paths"]["/v1/completions"]["post"]["x-required-permission"] == "inference:execute"
            assert "/v1/stats" not in schema["paths"]
            auth = {"Authorization":"Bearer " + project.key.token.get_secret_value()}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://offline") as client:
                assert (await client.get("/v1/models")).status_code == 401
                assert (await client.get("/v1/models",headers=auth)).status_code == 200
                assert (await client.get("/docs",headers=auth)).status_code == 404


@pytest.mark.asyncio
async def test_application_logs_and_denials_exclude_credential_material(caplog):
    caplog.set_level(logging.INFO, logger="llm_cost_router.api.security")
    async with security.environment(ROOT) as (app, _, tenant):
        project = security.provision(tenant,"A")
        raw = project.key.token.get_secret_value()
        row, body = await security.exchange(app,project.key,tag="query-credential",
            path="/v1/models?%61pi_key=" + raw,method="GET")
        assert row["status"] == 401 and not row["calls"]
        assert raw not in repr(body) and raw not in caplog.text
        access = logging.LogRecord("uvicorn.access",logging.INFO,"fixture",1,"GET %s",("/" + raw,),None)
        assert not api._PrivateAccessLog().filter(access)


def test_legacy_rows_stay_unowned_and_populated_downgrade_refuses(ledger):
    from llm_cost_router.auth.identity import IdentityStore
    from llm_cost_router.database.identity_models import Organization, RequestOwner
    from test_ledger_migrations import migrate

    with ledger.sessions() as sql:
        engine = sql.get_bind()
    identity = ledger.create_request(uuid4().hex, uuid4().hex)
    migrate(engine,"011_adaptive_policy_versions",downgrade=True)
    migrate(engine,"head")
    assert ledger.snapshot(identity) is not None
    with ledger.sessions() as sql:
        assert sql.get(RequestOwner,identity) is None
    org, _, _ = IdentityStore(ledger.sessions).bootstrap("Fixture organization","Fixture owner")
    with pytest.raises(RuntimeError, match="cannot preserve"):
        migrate(engine,"011_adaptive_policy_versions",downgrade=True)
    with ledger.sessions() as sql:
        assert sql.get(Organization,org) is not None and sql.get(RequestOwner,identity) is None
