"""Console read projections over the migrated, disposable authenticated gateway."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
import pytest

from llm_cost_router.auth.permissions import Permission as P
from llm_cost_router.benchmarking.fixtures import invocation
from llm_cost_router.benchmarking.security_isolation import environment, exchange, provision, role_key

ROOT = Path(__file__).resolve().parents[1]


def headers(key, project=None):
    result = {"Authorization": "Bearer " + key.token.get_secret_value()}
    if project is not None:
        result["X-Project-ID"] = str(project)
    return result


@pytest.mark.asyncio
async def test_console_scope_permissions_and_bounded_windows():
    async with environment(ROOT, exact=True) as (app, _, tenant):
        alpha = provision(tenant, "Alpha", capacity="10")
        beta = provision(tenant, "Beta", capacity="20", parent=alpha)
        foreign = provision(tenant, "Foreign")
        viewer = role_key(tenant, alpha, "viewer", frozenset({P.MODELS, P.USAGE}))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            assert (await client.get("/v1/session")).status_code == 401
            assert (await client.get("/v1/console/cost", headers=headers(alpha.root))).status_code == 403
            assert (await client.get("/v1/session", headers=headers(alpha.key, beta.project))).status_code == 403
            response = await client.get("/v1/projects", headers=headers(alpha.root))
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert {row["id"] for row in response.json()} == {str(alpha.project), str(beta.project)}
            assert str(foreign.project) not in response.text
            response = await client.get("/v1/projects", headers=headers(alpha.key))
            assert [row["id"] for row in response.json()] == [str(alpha.project)]
            response = await client.get("/v1/session", headers=headers(alpha.key))
            assert response.json()["bound_project"] == str(alpha.project)
            assert response.json()["replay_enabled"] is True
            assert "verifier" not in response.text and "token" not in response.text
            assert (await client.get("/v1/console/quality", headers=headers(viewer))).status_code == 403
            assert (await client.get("/v1/console/budgets", headers=headers(viewer))).status_code == 403
            assert (await client.get("/v1/console/diagnostics", headers=headers(viewer))).status_code == 403
            assert (await client.get("/v1/console/audit", headers=headers(viewer))).status_code == 403
            assert (await client.get("/v1/console/requests?limit=101", headers=headers(viewer))).status_code == 422
            start = datetime.now(UTC) - timedelta(days=40)
            end = datetime.now(UTC)
            assert (await client.get("/v1/console/cost", headers=headers(viewer),
                                     params={"start": start.isoformat(), "end": end.isoformat()})).status_code in (400, 422)
            api = (await client.get("/openapi.json", headers=headers(viewer))).json()
            assert api["paths"]["/v1/console/cost"]["get"]["x-required-permission"] == "usage:read"
            assert api["paths"]["/v1/session"]["get"]["security"] == [{"PlatformBearer": []}]


@pytest.mark.asyncio
async def test_console_projects_exact_charges_request_ownership_and_provider_evidence():
    async with environment(ROOT) as (app, _, tenant):
        alpha = provision(tenant, "Alpha")
        beta = provision(tenant, "Beta", parent=alpha)
        operation, _ = await exchange(app, alpha.key, tag="console-fixture")
        assert operation["status"] == 200
        assert operation["calls"] == 1
        identity = str(operation["request"])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            a = headers(alpha.key)
            b = headers(beta.key)
            cost = (await client.get("/v1/console/cost", headers=a)).json()
            assert cost["requests"] == cost["attempts"] == cost["known_cost_attempts"] == 1
            assert isinstance(cost["known_usd"], str)
            assert cost["known_usd"] == cost["series"][0]["known_usd"] == cost["models"][0]["known_usd"]
            assert (await client.get("/v1/console/cost", headers=b)).json()["attempts"] == 0
            listed = (await client.get("/v1/console/requests", headers=a)).json()
            assert [row["id"] for row in listed["items"]] == [identity]
            filtered = await client.get("/v1/console/requests", headers=a, params={"provider": "openai", "state": "closed"})
            assert [row["id"] for row in filtered.json()["items"]] == [identity]
            assert (await client.get("/v1/console/requests", headers=a, params={"provider": "ollama"})).json()["items"] == []
            url = "/v1/console/request"
            params = {"identity": identity}
            detail = await client.get(url, params=params, headers=a)
            assert detail.status_code == 200
            assert detail.json()["financial"]["known_usd"] == cost["known_usd"]
            assert detail.json()["attempts"][0]["purpose"] == "original"
            assert "Mock answer console-fixture." not in detail.text
            assert "Identify the controlled fixture." not in detail.text
            assert (await client.get(url, params=params, headers=b)).status_code == 404
            provider = (await client.get("/v1/console/providers", headers=a)).json()
            assert sum(row["count"] for row in provider["evidence"]) == 1
            assert provider["latency"]["openai"] == {"samples": 1, "median": None, "p95": None}
            assert (await client.get("/v1/console/providers", headers=b)).json()["evidence"] == []
            assert (await client.get("/v1/console/quality?origin=unverified", headers=a)).json()["requested"] == 1
            for path in ("routing", "policies", "budgets"):
                assert (await client.get("/v1/console/" + path, headers=a)).status_code == 200
            diagnostics = await client.get("/v1/console/diagnostics?origin=unverified", headers=a)
            assert diagnostics.json()["requests"] == 1
            assert all(row["mae"] is None for row in diagnostics.json()["items"])


@pytest.mark.asyncio
async def test_console_separates_financial_denial_and_exact_project_budget():
    async with environment(ROOT, exact=True) as (app, _, tenant):
        alpha = provision(tenant, "Alpha", capacity="10")
        beta = provision(tenant, "Beta", capacity="20", parent=alpha)
        sdk = app.state.providers["openai"]._client.chat.completions
        generate = sdk.create

        async def charges(**kwargs):
            result = await generate(**kwargs)
            amount = {"settle-three": 6, "settle-seven": 14}[invocation.get().case.id]
            usage = CompletionUsage(prompt_tokens=2, completion_tokens=amount, total_tokens=2 + amount,
                                    prompt_tokens_details=PromptTokensDetails(cached_tokens=0))
            return result.model_copy(update={"usage": usage})

        sdk.create = charges
        first, _ = await exchange(app, alpha.key, tag="settle-three", body={"prompt": "Fixture.", "max_tokens": 6})
        second, _ = await exchange(app, beta.key, tag="settle-seven", body={"prompt": "Fixture.", "max_tokens": 14})
        denial, _ = await exchange(app, alpha.key, tag="deny-eight", body={"prompt": "Fixture.", "max_tokens": 16})
        assert first["status"] == second["status"] == 200
        assert denial["status"] == 409 and denial["calls"] == 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            a = (await client.get("/v1/console/budgets", headers=headers(alpha.key))).json()["items"]
            b = (await client.get("/v1/console/budgets", headers=headers(beta.key))).json()["items"]
            assert [row["id"] for row in a] == [str(alpha.period)]
            assert [row["id"] for row in b] == [str(beta.period)]
            assert float(a[0]["capacity"]) == 10 and float(b[0]["capacity"]) == 20
            assert (float(a[0]["settled"]), float(a[0]["available"])) == (3, 7)
            assert (float(b[0]["settled"]), float(b[0]["available"])) == (7, 13)
            assert not any(row["id"] == str(beta.period) for row in a)
