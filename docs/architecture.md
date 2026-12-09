# LLM Cost Autopilot architecture

The system is a Python modular monolith with an independent background worker and a browser console. The gateway selects a deployment using request requirements, operator policies and available evidence. PostgreSQL holds authoritative records whenever strict accounting and tenant mode are enabled.

```mermaid
flowchart LR
    Operator["React console or API client"] --> Proxy["Nginx and optional TLS"]
    Proxy --> API["FastAPI JSON and SSE gateway"]
    API --> Auth["Identity, role and project checks"]
    Auth --> Quota["Redis quota and circuit coordination"]
    Auth --> Routing["Capabilities, classification and ranking"]
    Routing --> Execution["Deadline, pre-dispatch funds and provider call"]
    Execution --> Providers["OpenAI, Anthropic, Gemini, Ollama"]
    Execution --> Ledger[("PostgreSQL attempt ledger, budgets and replay")]
    Execution --> Answer["Delivered response or bounded failure"]
    Ledger --> Publisher["Durable verification job publisher"]
    Publisher --> Worker["Independent Celery worker"]
    Worker --> Execution
    API --> Telemetry["Prometheus and OpenTelemetry"]
    Worker --> Telemetry
    Telemetry --> Monitoring["Optional Prometheus, Collector and Grafana"]
```

## Request and accounting flow

1. The ingress authenticates a credential, resolves project membership and enforces the endpoint’s permission and quota. Idempotency scopes a logical request and guards replay using the authorized project context.
2. The gateway extracts request features, filters deployments for compatibility, and ranks viable candidates against a versioned policy. The supervised B09 artifact can provide shadow observations. Adaptive ranking and experiments depend on scoped observations, compatible evidence and explicit policy activation.
3. Before a billable call, strict execution records an attempt and obtains financial admission where required. Each original, retry, fallback, reference, judge, verification or escalation operation has its own identity and purpose. Provider adapters normalize response outcomes and supply usage evidence. Missing spend remains pending, partial or unknown, with any available subtotal shown separately.
4. Worker mode persists verification intent before publication. A worker rechecks ownership and claims a bounded lease before dispatch. Possible dispatch retains its reconciliation requirement. Foreground recovery validates ownership of a replacement response, and SSE controls avoid restarting partially delivered content.
5. The console queries scoped API projections. Dashboards summarize completeness and risk. Audit events and telemetry use bounded attributes. Encrypted replay and worker payloads have scoped key purposes and retirement checks.

[Gateway](../src/llm_cost_router/api/routes.py) · [Ledger and execution](../src/llm_cost_router/cost/execution.py) · [Worker runtime](../src/llm_cost_router/workers/runtime.py) · [Identity](../src/llm_cost_router/auth/runtime.py)

## Deployment and evidence

The production Compose definition separates migrations, API, worker, PostgreSQL, Redis and the reverse proxy. The optional monitoring overlay adds a Collector, Prometheus and Grafana. Host secret files, the production readiness gate and isolated service networks are covered in the deployment runbook. The offline evaluation exercises real application logic using disposable SQLite, stubbed provider SDKs and controlled broker and Redis behavior. Infrastructure verification requires the disposable hosted workflow or a separately approved isolated deployment. [Deployment](deployment.md) · [Acceptance boundaries](benchmarks.md#acceptance-boundaries)
