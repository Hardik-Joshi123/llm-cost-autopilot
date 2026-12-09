<div align="center">

# LLM Cost Autopilot

<img src="docs/images/banner.svg" alt="A gateway routes requests to four provider nodes" width="100%" />

### Intelligent LLM routing. Accountable inference. Quality-aware optimization.

**Route across four LLM providers, reserve budget before dispatch, and explain every model decision and provider charge.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Redis](https://img.shields.io/badge/Redis-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Celery](https://img.shields.io/badge/Celery-37814A?logo=celery&logoColor=white)](https://docs.celeryq.dev/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

![Offline tests](https://img.shields.io/badge/Offline%20backend%20tests-1%2C608%20passed-16803C)
![Frontend tests](https://img.shields.io/badge/Frontend%20%2B%20browser-12%20passed-16803C)
![Providers](https://img.shields.io/badge/Provider%20integrations-4-6554C0)
![Status](https://img.shields.io/badge/Validation-Offline%20verified%20%7C%20live%20pending-D97706)

[Live app](https://llm-cost-autopilot-hardik.onrender.com/) · [Sample dashboard](https://hardik-joshi123.github.io/llm-cost-autopilot/) · [Architecture](#architecture) · [Benchmarks](#measured-results) · [Quick start](#getting-started)

</div>

---

<p align="center"><strong>63 to 34</strong> provider calls in the selective verification fixture · <strong>240 of 240</strong> local operations completed</p>

<div align="center">
  <img src="docs/images/overview-dark.png" alt="LLM Cost Autopilot dashboard in dark mode" width="100%" />
  <sub>Overview dashboard — synthetic demonstration data</sub>
</div>

## The problem

Most AI applications route requests to a single model. That is easy to implement, but it makes it difficult to control the cost of inference, adapt to task complexity, handle provider failures, or explain where the money went.

A cheaper model is not necessarily cheaper for the **entire workflow**. Retries, fallback, reference generation, evaluation and quality recovery can erase the apparent savings. A successful HTTP response does not necessarily mean a correct answer, either.

**LLM Cost Autopilot** brings model selection, financial accounting, quality evaluation and operational reliability into one policy-driven gateway. It is designed to make the full inference lifecycle inspectable, not just the initial model call.

<div align="center">

| Analyze | Select | Protect | Execute | Learn |
|:---:|:---:|:---:|:---:|:---:|
| Task & complexity | Cost, quality & latency | Quotas & budgets | Account every attempt | Evidence-driven policies |

</div>

## The console

The **live app** runs React and FastAPI on Render with Neon PostgreSQL. An issued platform API key opens the authenticated workspace and its dashboards. Live model generation requires server-side provider credentials. [Open the live app](https://llm-cost-autopilot-hardik.onrender.com/)

We migrated 35 application tables and 42 rows from Render PostgreSQL to Neon Free. The cutover preserved the existing app URL, platform key, project and budget. Render connects to Neon over certificate-verified TLS, with the connection string stored as a server-side secret. The live app no longer depends on Render PostgreSQL's 30-day database limit. Neon Free quotas apply. [Neon Free plan](https://neon.com/pricing)

The **sample dashboard** opens without credentials and uses synthetic data. The local console guide walks through authenticated mock inference and request accounting. [Sample dashboard](https://hardik-joshi123.github.io/llm-cost-autopilot/) · [Local console guide](docs/local-console.md)

<table>
<tr>
<td width="50%" align="center"><img src="docs/images/routing.png" alt="Routing decisions and candidate scores" width="100%"/><br/><b>Explainable routing</b><br/><sub>Candidate forecasts, rankings and constraints</sub></td>
<td width="50%" align="center"><img src="docs/images/cost.png" alt="Cost analytics and provider charges" width="100%"/><br/><b>Cost intelligence</b><br/><sub>Per-provider, model and operation breakdown</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="docs/images/playground.png" alt="Prompt playground and streaming controls" width="100%"/><br/><b>LLM playground</b><br/><sub>JSON, SSE, response metadata and replay</sub></td>
<td width="50%" align="center"><img src="docs/images/budgets.png" alt="Budget and reservation analytics" width="100%"/><br/><b>Budget management</b><br/><sub>Spend, holds, available capacity and warnings</sub></td>
</tr>
</table>

<p align="center"><sub>Views show synthetic demo data. <a href="docs/images/overview-light.png">Light overview</a> · <a href="docs/images/quality.png">Quality analytics</a></sub></p>

The React console also includes request exploration, quality analytics, provider observations, and permission-scoped policy, experiment and audit views. Its demo mode is deliberately separate from authenticated execution.

## What makes it different?

| Capability | Implementation |
|---|---|
| **Unified LLM gateway** | OpenAI, Anthropic, Gemini and Ollama through provider adapters, normalized outcomes and token usage, JSON and SSE streaming. |
| **Intelligent routing** | Request features, task categorization, complexity, capability filtering, historical predictions and configurable weighted ranking. |
| **Explainable decisions** | Inspect candidate scores, exclusion reasons, policy versions and the difference between selected, dispatched and delivered models. |
| **Complete cost intelligence** | Versioned pricing, cache-aware token accounting, exact decimal arithmetic, attempt-level ledger and reconciliation. Missing cost stays unknown. |
| **Quality evaluation** | Task-specific deterministic metrics, structured LLM judging, selective verification and bounded pre-delivery recovery for eligible JSON requests. |
| **Financial admission** | Transactional budget reservations, settlement, unresolved exposure, warnings and compatible budget-aware routing. |
| **Reliability** | Bounded deadlines, retry/backoff, circuit breakers, policy-controlled fallback and explicit handling of partial streams. |
| **Idempotent execution** | Tenant-scoped JSON replay, durable dispatch intent, fenced background jobs and conservative recovery of uncertain operations. |
| **Adaptive optimization** | Historical cohorts, feedback, offline policy comparisons, conservative score adjustment and approved policy activation/rollback. |
| **Multi-tenant security** | Scoped API keys, RBAC, organization/project isolation, Redis quota protocol, purpose-separated encryption and security audits. |
| **Operational visibility** | Structured logging, OpenTelemetry spans, Prometheus metrics, five Grafana dashboards and six alert rules. |
| **Deployment automation** | Production-oriented Dockerfiles, Compose, Nginx, migration gates and GitHub Actions verification/release workflows. |

## Architecture

The project uses a **modular monolith with independent background workers**. This keeps financial transactions and application policy cohesive without requiring a network of small microservices.

```mermaid
flowchart TD
    U[Applications / React console] --> N[Nginx edge in deployment]
    N --> G[FastAPI gateway]
    G --> A[Authentication, RBAC, quotas, idempotency]
    A --> R[Request intelligence and routing]
    R --> E[Hard eligibility and weighted ranking]
    E --> B[Budget admission and reliability controls]
    B --> P[Unified provider interface]
    P --> O[OpenAI]
    P --> C[Anthropic]
    P --> M[Gemini]
    P --> L[Ollama]
    O --> S[Normalize response and settle attempt]
    C --> S
    M --> S
    L --> S
    S --> Q[Quality evaluation and optional recovery]
    Q --> F[Response and metadata]
    A -. shared coordination .-> REDIS[(Redis)]
    B -. durable financial state .-> DB[(PostgreSQL)]
    S -. attempt ledger .-> DB
    R -. history and policies .-> DB
    Q -. optional deferred work .-> J[Durable jobs]
    J --> REDIS
    REDIS --> W[Celery worker]
    W -. claim and settle .-> DB
    W -. accounted calls .-> P
    G -. telemetry .-> T[OpenTelemetry / Prometheus]
    W -. telemetry .-> T
    T --> V[Grafana / optional collector]
```

*Logical overview of the implemented architecture. The local demo can run with SQLite and mocks; the distributed Compose topology awaits live integration acceptance. Optional verification may take place after delivery instead of before it.*

### 01 — The routing engine

```mermaid
flowchart LR
    A[Request features] --> B[Task and complexity]
    B --> C[Eligible deployments]
    C --> D[Cost / latency / quality forecasts]
    D --> E[Normalized weighted ranking]
    E --> F[Optional adaptive adjustment]
    F --> G[Financial admission]
    G --> H[Authorized execution]
```

The routing engine separates **hard constraints** from preferences. An incompatible deployment cannot win simply because it is cheap. Cost, latency and quality forecasts are normalized against configured anchors; the eligible model with the preferred weighted utility can be selected under the active policy. Missing evidence, cold starts, budget rules and policy versions are explicit.

A lightweight scikit-learn classifier uses character-level TF-IDF and structured features for task and complexity prediction. Its synthetic held-out generalization was limited, so the experimental classifier remains **shadow-only**, rather than being given unqualified control of routing.

### 02 — Every billable attempt matters

```mermaid
sequenceDiagram
    participant G as Gateway
    participant D as Durable ledger / budget
    participant P as LLM provider
    G->>D: Prepare attempt and reserve funds
    D-->>G: Commit admission
    G->>D: Persist dispatch intent
    G->>P: Execute authorized operation
    P-->>G: Response, usage or failure
    G->>D: Finalize observed evidence and settle
    Note over G,D: Unknown exposure remains protected
```

A logical request can create original, retry, fallback, reference, judge and escalation attempts. Each is independently attributed. Database transactions remain short and do not span external provider I/O. If a provider may have executed but its usage is unavailable, the system does not fabricate a zero charge or blindly replay that operation.

```text
Known request charge = sum(effective known attempt charges)
Complete request charge = unknown if required financial evidence is missing
Raw available budget = capacity - known spend - outstanding protected holds
```

The ledger is authoritative; telemetry is not a billing database. Budget admission protects known commitments, but it is not a universal guarantee about a provider's eventual invoice.

### 03 — Quality without unconditional judge calls

```mermaid
flowchart TD
    A[Original answer] --> B{Evaluation applicable?}
    B -->|No| N[Skip optional verification]
    B -->|Yes| C{Trusted local evidence sufficient?}
    C -->|Yes| D[Record deterministic evaluation]
    C -->|No| E[Policy-authorized judge or unavailable evidence]
    D --> F{Recovery eligible and needed?}
    E --> F
    F -->|No| G[Retain or withhold per policy]
    F -->|Yes| H[Bounded alternative generation and evaluation]
    H --> I{Alternative satisfies requirements?}
    I -->|Yes| J[Select replacement]
    I -->|No| G
```

This is a conceptual pre-delivery JSON recovery path. Optional post-delivery verification runs separately and cannot retroactively replace an already delivered response. Streaming output is not automatically regenerated after partial delivery. Judge scores are evidence, not universal ground truth.

## Measured results

<div align="center">

| **69.05%** | **45.40%** | **240 / 240** |
|:---:|:---:|:---:|
| Fewer additional verification calls | Lower matched synthetic verification-workflow charges | Successful measured local operations |
| 42 → 13 extra calls | 20 financially complete pairs | Mock SDKs, authenticated ASGI |

</div>

**All figures in this section come from controlled synthetic or local offline evaluations, not production invoices or real-model quality measurements.**

### Cost and quality trade-offs

| Experiment | Baseline | Candidate | Observed change | Population / caveat |
|---|---:|---:|---:|---|
| Legacy routing vs fixed model | $0.004674 | $0.003971 | **−15.04%** | 10/16 matched complete requests; both delivered 12/16 |
| Intelligent cost-first vs fixed | $0.004674 | $0.004347 | **−7.00%** | Same 10 complete pairs; cost-first was 9.47% more expensive than legacy |
| Selective vs all-applicable verification | 63 calls | 34 calls | **−46.03%** | 21 requests per arm; detection 5/6 → 4/6 |
| Additional verification calls | 42 | 13 | **−69.05%** | Original generations excluded |
| Matched verification-workflow charges | $0.008366 | $0.004568 | **−45.40%** | 20/21 complete pairs; one fewer labeled bad answer detected |
| Conditional quality recovery | 1/10 correct | 6/10 correct | **+5 known correct deliveries** | Four paired corrections, one newly evaluable case; more expenditure |
| Adaptive vs static ranking | $0.00674 | $0.00576 | **−14.54%** | 28/30 complete simulated pairs; correctness 24/30 → 23/30; no SDK calls in this comparison |

The comparisons expose how **foreground price, workflow cost, delivery and evaluation coverage** move together. Cost-first ranked routing cost more than legacy routing on these pairs, and selective verification detected one fewer labeled bad answer.

### Local load evaluation

240 authenticated in-process operations succeeded: **146 answer deliveries, 94 analytics reads and 52 completed streams** (streams are included in answer deliveries).

| Unary concurrency | Median latency | P95 latency | Successful answers/s |
|---:|---:|---:|---:|
| 1 | 122.85 ms | 136.96 ms | 8.38 |
| 2 | 217.34 ms | 279.20 ms | 8.94 |
| 5 | 295.43 ms | 1,984.60 ms | 9.62 |
| 10 | 698.90 ms | 2,383.34 ms | 7.55 |

Environment: Windows 11, Intel Core i3-1115G4, migrated SQLite, mock SDKs and simulated Redis quota protocol; 20 measured calls per cell. These are descriptive local measurements, not a deployed service-level objective or production capacity estimate.

### Verification snapshot

| Check | Reported outcome |
|---|---|
| Backend source and clean installed-package regression | **1,608 passed each**, 7 live-service tests deselected |
| Frontend unit / browser integration | **8 Vitest + 4 Playwright passed** |
| Protected historical workload reproduction | **41/41 commands**, 40 comparable non-timing projections matched |
| Observability experiments | **8/8 passed** |
| Ruff, targeted MyPy, TypeScript, ESLint, Vite build | Passed within checked scope |
| Compose configuration / workflow lint | 7 variants validated / Actionlint passed |

Historical evaluation: December 2026. See [public benchmark evidence](docs/benchmarks.md) and [reproduction commands](docs/final-evaluation.md). Actual hosted workflow results should be consulted separately; these are not live CI status badges.

## Technology stack

| Layer | Technology |
|---|---|
| API & application | Python 3.11+, FastAPI, Pydantic, HTTPX |
| Provider integrations | OpenAI SDK, Anthropic SDK, Google GenAI SDK, Ollama HTTP API |
| Machine learning | scikit-learn, NumPy, TF-IDF, Logistic Regression |
| Data & migrations | PostgreSQL, SQLAlchemy, Alembic; SQLite for local/testing paths |
| Shared state & background work | Redis, Celery |
| Web console | React, TypeScript, Vite, React Router, Recharts, Lucide, CSS |
| Observability | OpenTelemetry, Prometheus, Grafana |
| Deployment & delivery | Docker, Docker Compose, Nginx, GitHub Actions, GHCR release configuration |
| Tests | Pytest, Vitest, Playwright |

## Getting started

### 1. Explore the UI — no provider credentials required

Prerequisites: Node.js 22 and npm. From the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`) and choose **Demo mode**. The console displays synthetic data without making paid provider calls.

### 2. Try the authenticated local gateway

The Windows local console launcher exercises the real FastAPI application, scoped credentials, routing, accounting and budgets against a disposable migrated SQLite database with mocked providers.

Prerequisites: Python 3.11, a clean installed project environment, Node dependencies, and PowerShell 7. Follow the locked setup in [the CI guide](docs/ci-cd.md). For the launcher, supply your own isolated Python interpreter rather than depending on an author's machine-specific temporary environment:

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
pwsh -NoProfile -File .\scripts\local_console.ps1 Start -Python $python
```

Follow the [local console guide](docs/local-console.md) for exact setup, connection URL, disposable credential retrieval and shutdown commands. Try an ordinary JSON request, replay it, inspect its attempt ledger, enable SSE and test a budget denial. **Mock responses and calculated fixture charges do not represent real paid inference.**

### 3. Production-oriented deployment

The Compose stack defines a private PostgreSQL/Redis network, a one-shot migration service, a gateway, an independent worker and a React/Nginx edge. HTTPS and monitoring have explicit overlays.

Use the [deployment runbook](docs/deployment.md) to prepare required secret mounts, policies and database roles before starting the stack. With those prerequisites configured, the core entry point is:

```bash
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml build api web
docker compose --env-file /srv/autopilot/production.env -p autopilot -f docker-compose.prod.yml up -d --no-build
```

Do not expose an unconfigured gateway publicly. The production deployment is designed to fail closed when required controls are unavailable. Actual Linux container builds, live infrastructure and operational acceptance remain pending.

## API at a glance

The gateway exposes its own typed completion contract; it is not a claim of complete OpenAI API compatibility.

```http
POST /v1/completions
Authorization: Bearer <platform-api-key>
Idempotency-Key: example-request-001
Content-Type: application/json

{"prompt":"What is the capital of France?","max_tokens":24}
```

A supported JSON replay reuses the original key and identical request under valid current authorization. A different key starts a separate logical operation. Use a project-scoped test credential or the authorized project-selection header where required. Provider credentials belong on the backend, never in the browser.

| Endpoint | Purpose |
|---|---|
| `POST /v1/completions` | Unified completion and supported SSE execution |
| `GET /v1/models` | Authorized model/capability view |
| `GET /v1/session` | Authenticated session context |
| `GET /v1/usage` | Scoped usage information |
| `GET /v1/requests/{identity}` | Authorized request detail |
| `POST /v1/requests/{identity}/feedback` | Authorized delivered-answer feedback |
| `GET /v1/console/budgets` | Scoped budget read view |

The local OpenAPI/Swagger interface is available in the disposable console setup. Production infrastructure metrics are separately protected and not a tenant endpoint.

## Engineering decisions

| Decision | Why this design? |
|---|---|
| Custom provider adapters | Control native usage normalization, retry boundaries, dispatch identity and per-operation accounting without hiding billable calls. |
| Modular monolith | Keep policy and financial transactions cohesive; extract services when real scaling needs justify the operational cost. |
| PostgreSQL over an authoritative Redis counter | Financial records need durable relational integrity, transaction semantics, ownership and historical reconciliation. |
| Redis and Lua over process-local counters | Shared quota and circuit state needs atomic decisions across independent processes. |
| Celery with durable database jobs | Separate optional work from foreground responses while keeping job ownership, fencing and financial evidence authoritative. |
| Deterministic evaluators before remote judging | Avoid unnecessary model calls when trusted local evidence is sufficient. |
| Lightweight ML instead of a heavy transformer | Fast CPU inference, small artifacts and a testable baseline; shadow authority limits the impact of weak generalization. |
| SSE instead of WebSockets | Incremental server-to-client output fits the completion request lifecycle without requiring a bidirectional channel. |
| React over a dashboard-only framework | Explicit session and workspace state, permission-sensitive navigation, streaming and interactive analytics. |
| Exact money and explicit unknowns | A missing token count is not a free request; floating-point chart values are not financial authority. |

## Repository map

```text
src/llm_cost_router/     Backend, providers, routing, financial and security domains
frontend/               React console and browser tests
config/                 Non-secret configuration and policy examples
datasets/               Deterministic evaluation dataset
data/classifier/        Training inputs, group splits and trusted B09 artifact
benchmarks/             Synthetic workloads and immutable reference evidence
scripts/                Evaluation, CI and local development utilities
tests/                  Backend unit and integration tests
observability/          Metrics, dashboards, collector and alert configuration
deploy/                 Production container and reverse-proxy definitions
docs/                   Architecture, operational guides and curated evidence
.github/workflows/      CI, integration and reviewed release workflows
pyproject.toml          Python packaging and dependency definitions
```

This is a high-level map; consult the actual repository for migration and artifact paths.

## Development and testing

Use the clean verification dependency graph in [docs/ci-cd.md](docs/ci-cd.md), not an arbitrary shared Python installation. For the standard offline backend suite, after installing the required dependencies:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B -m pytest -p pytest_asyncio.plugin -p no:cacheprovider -m "not live_service" -q
python -m ruff check src tests scripts
```

On PowerShell, set the four environment variables using `$env:NAME = 'value'` before running the Python command. Keep actual provider credentials out of offline test subprocesses.

```bash
cd frontend
npm ci
npm run typecheck
npm run lint
npm test
npm run build
npm run test:e2e
```

The browser suite requires the supported browser and backend fixture prerequisites documented in the CI guide. The integration workflow is designed for disposable Linux infrastructure; image publication requires separate approval and release gates.

## Security and validation boundaries

- API-key authentication, scoped permissions, organization/project isolation and purpose-separated encrypted payloads are implemented. Tenant isolation is application-enforced, not PostgreSQL row-level security.
- Durable dispatch evidence and idempotency limit duplicate execution. They do not guarantee exactly-once charging by arbitrary upstream providers.
- Actual Docker builds, hosted CI, live PostgreSQL concurrency, Redis Lua execution, independent Celery interruption/recovery, deployed Nginx/TLS, monitoring and backup/restore require live acceptance.
- Real Ollama inference, provider health, invoice reconciliation and empirical cost/quality improvements have not been established by the synthetic benchmarks.
- Broad Python typing remains outstanding; targeted MyPy checks passed. Full container vulnerability scanning remains pending.

## Documentation

| Guide | Content |
|---|---|
| [Architecture](docs/architecture.md) | Design and execution boundaries |
| [Local console](docs/local-console.md) | Disposable, mock-backed walkthrough |
| [Deployment](docs/deployment.md) | Secrets, migration, Compose, monitoring and recovery |
| [CI/CD](docs/ci-cd.md) | Locked dependencies, verification and controlled release |
| [Benchmark evidence](docs/benchmarks.md) | Paired synthetic outcomes and coverage |
| [Final evaluation](docs/final-evaluation.md) | Reproduction commands and acceptance boundaries |

---

<div align="center">

**Hardik Joshi** · [GitHub](https://github.com/Hardik-Joshi123) · [MIT License](LICENSE)

</div>
