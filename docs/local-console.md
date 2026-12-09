# Authenticated local console

Open the credential-free demo with `npm --prefix frontend ci` then `npm --prefix frontend run dev`. Open the loopback URL printed by Vite. The demo uses synthetic dashboard data. The authenticated fixture below starts the real React and FastAPI routes with migrated disposable SQLite, scoped platform keys, deterministic mocked provider adapters and synthetic usage. Provider credentials are unnecessary.

## Windows setup

Use Python 3.11, Node 22, npm and PowerShell 7.4 or later. Run these commands from the repository root. Create a fresh venv and install the locked runtime and build dependencies.

```powershell
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r deploy/docker/requirements-prod.txt -r deploy/docker/requirements-build.txt
$wheelDir = Join-Path $env:TEMP ('autopilot-wheel-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $wheelDir | Out-Null
& $python -m pip wheel --no-build-isolation --no-deps --wheel-dir $wheelDir .
$wheel = Get-ChildItem -LiteralPath $wheelDir -Filter '*.whl'
& $python -m pip install --no-index --no-deps $wheel.FullName
& $python -m pip check
npm.cmd --prefix frontend ci
```

Fetch pinned Swagger static assets once. The fixture serves these files on loopback.

```powershell
$assets = Join-Path $env:TEMP 'autopilot-local-assets'
New-Item -ItemType Directory -Path $assets -Force | Out-Null
npm.cmd pack swagger-ui-dist@5.31.0 --ignore-scripts --pack-destination $assets --silent
tar.exe -xf (Join-Path $assets 'swagger-ui-dist-5.31.0.tgz') -C $assets package/swagger-ui-bundle.js package/swagger-ui.css
pwsh -NoProfile -File .\scripts\local_console.ps1 Start -Python $python
```

Connect at [the React console](http://127.0.0.1:4174/connect) or explore [Swagger](http://127.0.0.1:8764/docs). Copy the test-only credential without displaying it.

```powershell
$run = Get-Content "$env:TEMP\llm-autopilot-local\session.json" -Raw | ConvertFrom-Json
$profiles = Get-Content (Join-Path $run.directory 'keys.json') -Raw | ConvertFrom-Json
Set-Clipboard -Value $profiles.playground.key
```

Paste it into **Platform API key**, click **Connect**, then clear the clipboard with `Set-Clipboard -Value ''`. The credential stays in memory until the console is reloaded or disconnected.

## Try the main flows

1. In **Playground**, send `What is the capital of France?` with a 24-token cap. The fixture gives a scripted answer. **Routing decisions** shows the chosen model, eligibility and candidate ranking.
2. Before leaving Playground, use **Replay last JSON**. The same accounting identity is returned without an additional provider dispatch.
3. Open **View request accounting**. After mock verification finishes, inspect original, reference and judge attempts and their settlement. **Request explorer** and **Cost analytics** show the same stored activity.
4. Enable **Stream response (SSE)** and run another prompt. Expect a response delta, a final event and its own accounting entry.
5. Connect with `$profiles.quality.key` and select **Synthetic evidence** in **Quality analytics**. Connect with `$profiles.finance.key` for incomplete-cost examples.
6. Connect with `$profiles.budget_denial.key`, then run the same prompt. The small fixture budget denies the call before dispatch. Inspect **Budgets** and **Request explorer**. The Budgets page displays admissions, reservations and warnings. Budget edits use the existing operator interface.
7. Connect with `$profiles.budget_samples.key` and select **Project Budget exposure** to inspect holds and unknown charges. The `viewer` profile illustrates permission-scoped navigation.

Stop or restart the fixture from the repository root. Restart reseeds the database and creates fresh keys.

```powershell
pwsh -NoProfile -File .\scripts\local_console.ps1 Status
pwsh -NoProfile -File .\scripts\local_console.ps1 Stop
pwsh -NoProfile -File .\scripts\local_console.ps1 Restart -Python $python
```

## Linux verification

The demo works with the same npm commands. For authenticated end-to-end verification, the maintained Linux harness installs the isolated runtime, starts the B24 fixture and Vite through Playwright, then shuts them down after the suite.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
export PROJECT_ROOT="$PWD"
bash scripts/ci/bootstrap.sh runtime
npm --prefix frontend ci
(cd frontend && ./node_modules/.bin/playwright install --with-deps chromium)
npm --prefix frontend run test:e2e
```

The interactive PowerShell process launcher is Windows-only. Linux production setup and service checks are documented separately. [CI guide](ci-cd.md) · [Deployment runbook](deployment.md)

If the manual workspace is running, set `B24_BACKEND_PORT=18764` and `B24_FRONTEND_PORT=14174` for the Playwright command to use separate listeners.
