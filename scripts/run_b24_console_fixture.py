"""Start a loopback-only console fixture with fake SDKs and migrated temporary SQLite."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


async def serve(port: int, fixture: Path) -> None:
    import uvicorn
    from fastapi import Request
    from starlette.responses import JSONResponse
    from b24_console_data import budget_fixtures, financial_fixture, quality_fixture

    from llm_cost_router.api.schemas import CompletionRequest
    from llm_cost_router.auth.permissions import Permission as P
    from llm_cost_router.benchmarking import adaptive_optimization as b21
    from llm_cost_router.benchmarking.fixtures import Probe, invocation
    from llm_cost_router.benchmarking.metrics import Case
    from llm_cost_router.benchmarking.security_hardening import environment, policy, quota_state
    from llm_cost_router.benchmarking.security_isolation import counts, provision, role_key
    from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy, WarningPolicy

    async with environment(ROOT) as (app, _, tenant):
        alpha = provision(tenant, "Alpha")
        beta = provision(tenant, "Beta", capacity="20", parent=alpha)
        foreign = provision(tenant, "Foreign")
        viewer = role_key(tenant, alpha, "viewer", frozenset({P.USAGE, P.MODELS}))
        finance = provision(tenant, "Finance")
        quality = provision(tenant, "Quality")
        from datetime import UTC, datetime

        candidate_history = b21.synthetic_history(app.state.pricing_config, datetime.now(UTC))
        app.state.candidate_history = b21.EvidenceBook(candidate_history.model_copy(update={"records": tuple(
            row.model_copy(update={"method": b21.METRIC.prediction_method}) if isinstance(row, b21.QualityObservation) else row
            for row in candidate_history.records
        )}))
        financial_fixture(app, tenant, finance)
        quality_fixture(tenant, quality)
        previous = tenant.template
        tenant.template = BudgetPolicy(scope="b24-fixture", hard=HardPolicy(id="b24-reservations"), warnings=WarningPolicy(
            id="b24-warning-thresholds", spent_bps=(2000,), commitment_bps=(5000,),
        ))
        try:
            budget_a, budget_b = budget_fixtures(tenant)
        finally:
            tenant.template = previous
        quota = quota_state(app, policy(org=100, project=100, credential=100))
        control = uuid4().hex
        calls = 0
        slow = False
        fixture.write_text(json.dumps({
            "control": control, "root": alpha.root.token.get_secret_value(), "viewer": viewer.token.get_secret_value(),
            "alpha": str(alpha.project), "beta": str(beta.project), "foreign": str(foreign.project),
            "finance": finance.key.token.get_secret_value(), "quality": quality.key.token.get_secret_value(),
            "budgets": budget_a.root.token.get_secret_value(), "budget_a": budget_a.key.token.get_secret_value(),
            "budget_b": str(budget_b.project),
        }), encoding="utf-8")
        sdk = app.state.providers["openai"]._client.chat.completions
        generate = sdk.create

        class Slow:
            def __init__(self, result):
                self.result = result

            async def __aiter__(self):
                async for event in self.result:
                    yield event
                    await asyncio.sleep(1)

            async def close(self):
                await self.result.close()

        async def completion(**kwargs):
            nonlocal calls
            calls += 1
            result = await generate(**kwargs)
            return Slow(result) if slow and kwargs.get("stream") else result

        sdk.create = completion

        @app.middleware("http")
        async def offline(request: Request, call_next):
            nonlocal quota, slow
            if request.url.path == "/__fixture/ready":
                return JSONResponse({"ready": True})
            if request.url.path == "/__fixture/control" and request.headers.get("x-fixture-control") == control:
                action = request.query_params.get("action")
                if action == "slow":
                    slow = True
                elif action == "rate":
                    quota = quota_state(app, policy(org=1, project=1, credential=1))
                elif action == "unavailable":
                    quota.available = False
                elif action == "normal":
                    slow = False
                    quota = quota_state(app, policy(org=100, project=100, credential=100))
                return JSONResponse({"sdk_calls": calls, "records": counts(tenant)})
            if request.url.path != "/v1/completions":
                return await call_next(request)
            probe = Probe(Case(
                id="browser", task="fixture", request=CompletionRequest(prompt="Offline browser fixture."),
                answer='<img src=x onerror="window.__unsafe=1"> Synthetic answer.',
            ))
            token = invocation.set(probe)
            try:
                return await call_next(request)
            finally:
                invocation.reset(token)

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", access_log=False,
                                              log_level="warning"))
        try:
            await server.serve()
        finally:
            fixture.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8764)
    args = parser.parse_args()
    target = Path(os.environ["B24_FIXTURE_PATH"]).resolve()
    if ROOT in target.parents or Path(tempfile.gettempdir()).resolve() not in target.parents:
        parser.error("B24_FIXTURE_PATH must be under the system temporary directory and outside the repository.")
    # Avoid loading the workspace's .env. The disposable gateway injects every provider.
    os.chdir(target.parent)
    asyncio.run(serve(args.port, target))
