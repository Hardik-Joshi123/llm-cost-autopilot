# Reproduce the T100 evaluation

Run from the repository root with Python 3.11, Node and a supported Playwright browser. Use a fresh output directory and a disposable Python environment without provider credentials. The suites use bounded offline fixtures and ephemeral databases. The summarized results are available as [public benchmark evidence](benchmarks.md).

## Backend and workload reproduction

Install the package and its locked CI verification dependencies following [CI and delivery](ci-cd.md). Use the project’s approved Python constraints when provisioning the environment. The modules named below run with the installed package. On PowerShell set the equivalent prefix variables through `$env` and pass each argument separately.

```sh
export PROJECT_ROOT="$(pwd)"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="$(mktemp -d)/b28"
python -I -c 'import socket; a,b=socket.socketpair(); a.close(); b.close()'
python -I -c 'import asyncio; asyncio.run(asyncio.sleep(0))'
python -B -m scripts.ci.check baseline "$RUN/verification" --junit --timeout 850 -- \
  python -B -m pytest -p pytest_asyncio.plugin -p no:cacheprovider -m 'not live_service' -q
python -B -m scripts.evaluate_final freeze --output "$RUN"
python -B -m scripts.ci.protected "$RUN/protected"
python -B -m scripts.evaluate_final classifier --output "$RUN"
python -B -m scripts.evaluate_final verification-control --output "$RUN"
python -B -m scripts.evaluate_final load --output "$RUN"
python -B -m scripts.evaluate_final history --output "$RUN"
python -B -m scripts.summarize_final "$RUN" "$RUN/summary"
python -B -m ruff check src tests scripts
MYPYPATH=src python -B -m mypy --explicit-package-bases --package llm_cost_router
```

Use an eight-second outer subprocess timeout for each preflight probe on a restricted Windows runner. Stop concurrent timing jobs if there is memory pressure; run the modes in sequence. Report comparisons with both arms’ delivery, quality and charge denominators. Timing can vary even when the protected non-timing projections match.

## Browser and static deployment

```sh
npm --prefix frontend ci
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run test
npm --prefix frontend run build
PLAYWRIGHT_JSON_OUTPUT_FILE="$RUN/playwright-results.json" npm --prefix frontend run test:e2e -- --output "$RUN/browser"
node scripts/measure_final_frontend.mjs frontend "$RUN/browser-performance.json"
python -B -m scripts.ci.stack static --output "$RUN/deployment"
python -B -m alembic -c alembic.ini upgrade head --sql
python -B -m scripts.ci.npm_audit frontend "$RUN/npm-audit.json"
```

The Playwright suite starts an authenticated synthetic FastAPI fixture on loopback. Its reporter records scenario outcomes. Browser timing uses a built Vite preview with demo data, fresh browser contexts and a local request policy. Compose static validation accepts `--compose <standalone executable>` when a Docker Engine is unavailable.

## Run live acceptance after approval

The existing [disposable Linux integration workflow](../.github/workflows/integration.yml) builds both production images and runs a controlled local-provider fixture inside its own Compose project. The workflow also exercises database roles, migration, real Redis, independent worker delivery, TLS/Nginx, monitoring and restore. With separate repository and execution approval, use GitHub Actions’ **Deployment verification** workflow on the reviewed ref or run:

```sh
gh workflow run integration.yml --ref "$REVIEWED_REF"
gh run watch "$DISPATCHED_RUN_ID" --exit-status
gh run download "$DISPATCHED_RUN_ID" --dir "$DISPOSABLE_OUTPUT"
```

Use a new project namespace and fresh volumes. Review the logs, image digests, secret and vulnerability scans, SQL role checks, HTTPS/SSE results, monitoring outputs and restore comparison. Record incomplete stages separately. The [deployment runbook](deployment.md) shows startup, verification and restore commands for a separately approved host.

For distributed fault acceptance, use controlled fixtures and arrange bounded PostgreSQL/Redis disruption, competing reservations on one period, and an independent worker interruption before and after dispatch. Record whether an attempt could have been sent, whether a new lease fences the previous owner, exact durable rows, replay behavior, stock of reserved and unknown exposure, and recovery time. Test both intact and expired leases. Require a verified backup and practice restore into a separate volume before a production change. For a real Ollama invocation, use an authorized local daemon and an already-installed model. Real provider checks, invoice reconciliation and evaluation of representative traffic require separate authorization, budgets and applicable privacy controls.
