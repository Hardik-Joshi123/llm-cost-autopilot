"""Process-local infrastructure metrics. All label vocabularies are closed."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

PREFIX = "llm_autopilot_"
ROUTES = frozenset(("completion", "models", "session", "projects", "analytics", "feedback", "request",
                    "usage", "stats", "configuration", "schema", "unknown"))
METHODS = frozenset(("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "OTHER"))
HTTP_STATUS = frozenset(("2xx", "3xx", "4xx", "5xx", "none", "other"))
PROVIDERS = frozenset(("openai", "anthropic", "gemini", "ollama", "other"))
PURPOSES = frozenset(("original", "retry", "fallback", "reference", "judge", "verification", "escalation", "other"))
MODES = frozenset(("unary", "stream", "other"))
RESULTS = frozenset((
    "ok", "error", "cancelled", "incomplete", "completed", "failure", "unavailable", "timeout", "throttled",
    "denied", "scope_denied", "circuit_open", "rejected", "not_dispatched", "prepared", "possible", "known", "missing", "partial",
    "accepted", "replay", "new", "conflict", "in_progress", "expired", "ambiguous", "duplicate",
    "released", "settled", "reconciliation", "passed", "failed", "indeterminate", "skipped", "selected",
    "withheld", "retained", "changed", "insufficient", "suppressed", "claimed", "published", "scheduled", "stale",
    "saturated", "exported", "disconnect", "other",
    "truncated", "blocked", "empty", "non_text", "no_candidates",
))
OPERATIONS = frozenset((
    "auth.verify", "auth.authorize", "auth.revalidate", "quota.ingress", "quota.project", "quota.redis",
    "routing.analysis", "routing.classifier", "routing.eligibility", "routing.profiles", "routing.rank", "routing.decision",
    "routing.predict_cost", "routing.predict_latency", "routing.predict_quality",
    "routing.policy", "routing.adaptive", "routing.match", "routing.assignment", "history.read", "history.query",
    "history.cohort", "finance.reserve", "finance.prepare", "finance.dispatch_marker", "finance.settle",
    "finance.reconcile", "finance.warning", "finance.release", "reliability.retry", "reliability.backoff",
    "reliability.fallback", "reliability.circuit", "quality.plan", "quality.local", "quality.threshold",
    "quality.evaluate", "quality.escalate", "quality.select", "worker.schedule", "worker.publish",
    "worker.claim", "worker.execute", "worker.finalize", "replay.claim", "security.audit", "security.retention",
    "console.read", "other",
))
SHORT = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10)
LONG = (.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120)
COUNT = (0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


def bounded(value: str, vocabulary: frozenset[str]) -> str:
    return value if value in vocabulary else "other"


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        def counter(name, doc, labels):
            return Counter(PREFIX + name, doc, labels, registry=self.registry)

        def hist(name, doc, labels, buckets):
            return Histogram(PREFIX + name, doc, labels, registry=self.registry, buckets=buckets)

        self.http = counter("http_requests", "Finished HTTP ASGI requests excluding metrics.", ("route", "method", "status"))
        self.http_time = hist("http_request_duration_seconds", "HTTP ASGI lifetime including streamed delivery.", ("route",), LONG)
        self.active = Gauge(PREFIX + "http_active_requests", "Requests active in this gateway process.", registry=self.registry)
        self.operations = counter("operations", "Finished operation observations by boundary and controlled result.", ("operation", "result"))
        self.operation_time = hist("operation_duration_seconds", "Elapsed time at named operation boundaries.", ("operation",), SHORT)
        self.observations = hist("observations", "Cardinality of bounded work observed per relevant operation.", ("operation", "kind"), COUNT)
        self.dispatches = counter("provider_dispatches", "Adapter invocations with terminal evidence excluding definitive no-dispatch.",
                                  ("provider", "purpose", "mode"))
        self.possible = counter("provider_dispatch_markers", "Committed possible-dispatch markers before adapter invocation.",
                                ("provider", "purpose"))
        self.provider = counter("provider_outcomes", "Terminal adapter invocation observations.", ("provider", "purpose", "result"))
        self.provider_time = hist("provider_duration_seconds", "Elapsed adapter invocation time through terminal observation.",
                                  ("provider", "mode"), LONG)
        self.coverage = counter("provider_evidence", "Per-invocation usage and cost evidence availability.", ("kind", "result"))
        self.stream = counter("streams", "SSE lifecycle counts including start and one terminal result.", ("result",))
        self.stream_time = hist("stream_duration_seconds", "Streaming lifecycle through terminal observation.", (), LONG)
        self.stream_first = hist("stream_first_output_seconds", "Time to first upstream content or downstream emit.",
                                 ("boundary",), LONG)
        self.export = counter("telemetry_export_spans", "Span counts at export stage by result.", ("result",))

    def render(self) -> bytes:
        return generate_latest(self.registry)
