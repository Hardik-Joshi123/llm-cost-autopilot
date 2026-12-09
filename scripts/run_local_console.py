"""Serve the real authenticated API against disposable, non-networked B24 fixtures."""

import argparse
import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


async def serve(directory: Path, assets: Path, port: int) -> None:
    import uvicorn
    from fastapi import Request
    from fastapi.openapi.docs import get_swagger_ui_html
    from sqlalchemy import text
    from starlette.responses import FileResponse, JSONResponse

    from b24_console_data import budget_fixtures, financial_fixture, quality_fixture

    from llm_cost_router.api.schemas import CompletionRequest
    from llm_cost_router.auth.administration import TenantAdmin
    from llm_cost_router.auth.permissions import Permission as P
    from llm_cost_router.benchmarking import adaptive_optimization as b21
    from llm_cost_router.benchmarking import intelligent as b11
    from llm_cost_router.benchmarking.fixtures import Probe, invocation
    from llm_cost_router.benchmarking.metrics import Case
    from llm_cost_router.benchmarking.security_hardening import environment, policy, quota_state
    from llm_cost_router.benchmarking.security_isolation import counts, provision, role_key
    from llm_cost_router.benchmarking.verification import Fixture, _policies, _sdk_for
    from llm_cost_router.budget.policy import BudgetPolicy, HardPolicy, WarningPolicy

    async with environment(ROOT) as (app, ledger, tenant):
        b21.setup(app, ledger)
        tenant.template = BudgetPolicy(
            scope="manual-fixture", hard=HardPolicy(id="manual-reservations"),
            warnings=WarningPolicy(id="manual-warnings", spent_bps=(2000,), commitment_bps=(5000,)),
        )
        main = provision(tenant, "Playground")
        owner = tenant.identity.authenticate(main.root.token.get_secret_value(), main.project)
        updated = TenantAdmin(tenant, owner).revise_budget(main.period, Decimal("12"), revision=1)
        assert updated == 2
        blocked = provision(tenant, "Budget denial", capacity="0.000001", parent=main)
        viewer = role_key(tenant, main, "viewer", frozenset({P.USAGE, P.MODELS}))
        finance = provision(tenant, "Finance")
        quality = provision(tenant, "Quality")
        budget_a, _ = budget_fixtures(tenant)
        financial_fixture(app, tenant, finance)
        quality_fixture(tenant, quality)
        quota_state(app, policy(org=100, project=100, credential=100))
        control = uuid4().hex

        case = Case(
            id="manual", task="synthetic browser testing",
            request=CompletionRequest(prompt="What is the capital of France?"),
            answer="Mock inference: Paris is the capital of France.",
        )
        scenario = Fixture(case, True, 5)
        state = app.state
        state.routing_policy = b11.benchmark_policy("quality-first").model_copy(update={
            "allow": b21.ALIASES, "allow_scenario_cost": True,
        })
        state.candidate_history = b11.EvidenceBook(b11.synthetic_history(state.pricing_config, datetime.now(UTC)))
        state.verification_mode = "selective"
        verifier = _policies((scenario,))["all-applicable"]
        state.verification_policy = verifier.model_copy(update={
            "judge": verifier.judge.model_copy(update={"model": b21.CHEAP, "reference_model": b21.CHEAP}),
        })
        sdk = state.providers["openai"]._client.chat.completions
        generate = _sdk_for((scenario,))
        sdk_calls = 0

        class VisibleStream:
            def __init__(self, chunks):
                self.chunks = chunks

            async def __aiter__(self):
                async for chunk in self.chunks:
                    yield chunk
                    await asyncio.sleep(0.25)

            async def close(self):
                await self.chunks.close()

        async def complete(**kwargs):
            nonlocal sdk_calls
            sdk_calls += 1
            result = await generate(**kwargs)
            return VisibleStream(result) if kwargs.get("stream") else result

        sdk.create = complete
        with ledger.sessions() as session:
            revision = session.scalar(text("SELECT version_num FROM alembic_version"))

        @app.middleware("http")
        async def local_fixture(request: Request, call_next):
            path = request.url.path
            if request.method == "GET":
                if path == "/__manual/ready":
                    return JSONResponse({"ready": True, "mode": "mock", "alembic": revision})
                if path == "/__manual/counts" and request.headers.get("x-fixture-control") == control:
                    return JSONResponse({"sdk_calls": sdk_calls, "records": counts(tenant)})
                if path == "/docs":
                    return get_swagger_ui_html(
                        openapi_url="/__manual/openapi.json", title="LLM Cost Autopilot | Local mock",
                        swagger_js_url="/__manual/swagger-ui-bundle.js", swagger_css_url="/__manual/swagger-ui.css",
                        swagger_favicon_url="data:,", swagger_ui_parameters={"persistAuthorization": False},
                    )
                if path == "/__manual/openapi.json":
                    schema = app.openapi()
                    schema["paths"]["/v1/completions"]["post"].setdefault("parameters", []).append(
                        {"name": "Idempotency-Key", "in": "header", "required": False, "schema": {"type": "string"}},
                    )
                    return JSONResponse(schema)
                if path in ("/__manual/swagger-ui-bundle.js", "/__manual/swagger-ui.css"):
                    return FileResponse(assets / path.rsplit("/", 1)[-1])
            if path != "/v1/completions":
                return await call_next(request)
            bound = invocation.set(Probe(case))
            try:
                return await call_next(request)
            finally:
                invocation.reset(bound)

        keys = directory / "keys.json"

        def credential(fixture, issued=None):
            return {"project": str(fixture.project), "organization": str(fixture.organization),
                    "key": (issued or fixture.key).token.get_secret_value()}

        try:
            with keys.open("x", encoding="utf-8") as output:
                json.dump({"playground": credential(main), "budget_denial": credential(blocked),
                           "viewer": credential(main, viewer), "finance": credential(finance),
                           "quality": credential(quality), "budget_samples": credential(budget_a, budget_a.root),
                           "control": control}, output)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off",
                                                  access_log=False, log_level="warning"))

            async def watch_stop():
                while not (directory / "stop").is_file():
                    await asyncio.sleep(0.25)
                server.should_exit = True

            watcher = asyncio.create_task(watch_stop())
            try:
                await server.serve()
            finally:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
        finally:
            keys.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--swagger-assets", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8764)
    args = parser.parse_args()
    directory = args.directory.resolve()
    assets = args.swagger_assets.resolve()
    if not directory.is_dir() or Path(tempfile.gettempdir()).resolve() not in directory.parents:
        parser.error("Select a private disposable directory under the system temporary folder.")
    if not all((assets / name).is_file() for name in ("swagger-ui-bundle.js", "swagger-ui.css")):
        parser.error("Local Swagger UI assets are missing.")
    os.chdir(directory)
    asyncio.run(serve(directory, assets, args.port))
