# Operator observability

These files describe a local monitoring setup. Start monitoring components explicitly. B25 does not publish ports or change the application Compose stack.

## Gateway and worker configuration

Set these environment variables on the intended process. Defaults disable tracing and scraping.

| Environment variable | Default | Contract |
| --- | --- | --- |
| `AUTOPILOT_TELEMETRY_TRACING` | `off` | `off`, `local`, or `otlp` |
| `AUTOPILOT_TELEMETRY_ENVIRONMENT` | `development` | `development`, `test`, `staging`, or `production` resource label |
| `AUTOPILOT_TELEMETRY_SAMPLE_RATIO` | `0.1` | Trace ID probability in the closed interval from 0 through 1 |
| `AUTOPILOT_TELEMETRY_ENDPOINT` | Unset | Explicit operator OTLP HTTP protobuf URL ending in `/v1/traces` |
| `AUTOPILOT_TELEMETRY_ALLOW_LOCAL_HTTP` | `false` | Allow unauthenticated IP loopback HTTP in development or test |
| `AUTOPILOT_TELEMETRY_EXPORTER_TOKEN` | Unset | Optional bearer token from trusted secret configuration, for HTTPS |
| `AUTOPILOT_TELEMETRY_QUEUE_SIZE` | `512` | 32 through 4096 finished spans, including local ring capacity |
| `AUTOPILOT_TELEMETRY_EXPORT_TIMEOUT` | `2` seconds | Positive HTTP phase timeout up to 5 seconds |
| `AUTOPILOT_TELEMETRY_SHUTDOWN_TIMEOUT` | `3` seconds | Positive join bound up to 10 seconds |
| `AUTOPILOT_TELEMETRY_METRICS` | `false` | Expose an operator scrape in the gateway process |
| `AUTOPILOT_TELEMETRY_METRICS_TOKEN` | Unset | Separate operator secret, 32 through 256 printable ASCII characters |
| `AUTOPILOT_TELEMETRY_WORKER_METRICS_PORT` | Unset | Single-process loopback worker scrape port, if enabled |

For local in-process diagnostic tracing, set mode `local`. The fixed-size buffer is local to one process and is accessible programmatically through that process's runtime. For an explicitly running development collector, use:

```powershell
$env:AUTOPILOT_TELEMETRY_TRACING = 'otlp'
$env:AUTOPILOT_TELEMETRY_ENVIRONMENT = 'development'
$env:AUTOPILOT_TELEMETRY_ENDPOINT = 'http://127.0.0.1:4318/v1/traces'
$env:AUTOPILOT_TELEMETRY_ALLOW_LOCAL_HTTP = 'true'
$env:AUTOPILOT_TELEMETRY_SAMPLE_RATIO = '0.1'
python -m uvicorn llm_cost_router.api.app:app --host 127.0.0.1 --port 8000
```

Use `otelcol --config observability/otel-collector.yaml` only on the operator host where that binary is installed. The provided receiver listens locally and its debug exporter provides a local summary. Supply a secured storage exporter and authenticate the collector before deploying across hosts. The SDK uses an owned tracer provider per app and a single worker tracer provider per process. Caller traceparent is linked to a new independently sampled trace. Existing application IDs are preserved in span attributes. Tracestate and baggage are excluded. Durable authority always comes from the job store and authentication controls.

The outbound exporter validates HTTPS endpoints and certificates, rejects HTTP except explicitly allowed local mode, disables ambient proxies and redirects, sends one request per batch, and never queues more than the configuration permits. Shutdown waits at most its configured join budget. A stalled exporter cannot prevent process exit. Loss is possible during congestion, timeouts, shutdown or process interruption. An HTTP acknowledgment does not establish durable storage.

## Operator scrape

Set `AUTOPILOT_TELEMETRY_METRICS=true` and provide `AUTOPILOT_TELEMETRY_METRICS_TOKEN` through the trusted process secret store. Use the same secret in the gateway scrape credential file shown in `prometheus/prometheus.yml`. Place the files outside the repository and restrict filesystem access. An operator can verify the endpoint with:

```powershell
Invoke-WebRequest 'http://127.0.0.1:8000/metrics' -Headers @{Authorization=('Bearer ' + $env:AUTOPILOT_TELEMETRY_METRICS_TOKEN)}
```

The gateway interception matches only GET `/metrics` with no query and its independent operator token. Unauthorized requests receive 404. Platform keys cannot authorize this scrape. Apply an operator network allowlist and exclude `/metrics` from public reverse-proxy routes. For nonlocal access require TLS. The gateway and each worker have independent registries. The worker listener is loopback-only, starts on the first valid task in that process, and requires an explicitly selected port. Use one worker process per port or independently reachable process targets. Per-process counters reset on restart. These configs do not provide a multiprocess registry or globally exact totals.

Prometheus should read `observability/prometheus/prometheus.yml` and nearby `alerts.yml`, bind its UI/API to the operator interface, and have an explicit disk retention budget. Remove the worker scrape target where no worker listener is configured. Review initial thresholds against operational evidence before alerting. There is no alert delivery configuration.

## Grafana and B26 boundary

Use the two provider files under `observability/grafana/provisioning/` with the JSON dashboards under `observability/grafana/dashboards/`. The dashboard provider expects the JSON mounted at `/etc/grafana/autopilot-dashboards`. The datasource expects a local Prometheus at port 9090. The example pins Grafana to loopback and disables anonymous access and public signup. Set authenticated operator access and explicit trusted datasource routing. Tenant-visible financial access remains in the authenticated console.

Use the gateway/worker environment and process bindings, operator-only network, scrape credential files, authenticated Grafana access, and approved collector storage/retention for the deployment handoff. Start no monitoring services solely to validate these examples. The operator panels present counts and histogram estimates. The reconciled request ledger remains the financial authority.
