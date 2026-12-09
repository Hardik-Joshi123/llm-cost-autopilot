"""Reproduce B25 evidence with explicitly disposable targets and no real provider calls."""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

import yaml

from llm_cost_router.benchmarking.observability import cardinality, configured, history, overhead, selected, tracing
from llm_cost_router.benchmarking.telemetry_resilience import exporter_failure, privacy
from llm_cost_router.observability.metrics import METHODS, MODES, OPERATIONS, PROVIDERS, PURPOSES, RESULTS, ROUTES, SHORT, LONG, COUNT

ROOT = Path(__file__).resolve().parents[1]


def write(folder: Path, name: str, data) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def histogram() -> dict:
    runtime, _, _ = configured(traces=False)
    values = (.010, .020, .030, .050, .100)
    for value in values:
        runtime.metrics.operation_time.labels("history.query").observe(value)
    scrape = runtime.metrics.render().decode()
    count = selected(scrape, "operation_duration_seconds_count")[0].value
    total = selected(scrape, "operation_duration_seconds_sum")[0].value
    buckets = {row.labels["le"]: row.value for row in selected(scrape, "operation_duration_seconds_bucket")}
    assert count == 5 and abs(total - .210) < 1e-10
    assert [buckets[label] for label in ("0.01", "0.025", "0.05", "0.1", "+Inf")] == [1, 2, 4, 5, 5]
    return {"seconds": list(values), "count": count, "sum_seconds": total, "mean_seconds": total / count, "buckets": buckets}


def dashboards() -> dict:
    base = ROOT / "observability"
    collector = yaml.safe_load((base / "otel-collector.yaml").read_text(encoding="utf-8"))
    scrape = yaml.safe_load((base / "prometheus/prometheus.yml").read_text(encoding="utf-8"))
    alerts = yaml.safe_load((base / "prometheus/alerts.yml").read_text(encoding="utf-8"))
    yml = (base / "grafana/provisioning")
    source = yaml.safe_load((yml / "datasources/autopilot.yaml").read_text(encoding="utf-8"))
    provisioning = yaml.safe_load((yml / "dashboards/autopilot.yaml").read_text(encoding="utf-8"))
    assert collector["receivers"]["otlp"]["protocols"]["http"]["endpoint"].startswith("127.0.0.1:")
    assert set(scrape["rule_files"]) == {"alerts.yml"} and len(scrape["scrape_configs"]) == 2
    assert all(x["authorization"]["credentials_file"].startswith("/run/secrets/") for x in scrape["scrape_configs"])
    assert provisioning["providers"][0]["options"]["path"] == "/etc/grafana/autopilot-dashboards"
    runtime, _, _ = configured(traces=False)
    names = {"up"}
    for family in runtime.metrics.registry.collect():
        suffixes = {"counter": ("_total",), "histogram": ("_bucket", "_count", "_sum"), "gauge": ("",)}
        names.update(family.name + suffix for suffix in suffixes[family.type])
    allowed = {"route", "method", "status", "provider", "purpose", "result", "mode", "operation", "kind", "boundary", "le", "job"}
    used: Counter[str] = Counter()

    def verify(query: str) -> None:
        refs = set(re.findall(r"\b(?:llm_autopilot_[a-z0-9_]+|up)\b", query))
        assert refs and refs <= names
        used.update(refs)
        quote_free = re.sub(r'"(?:[^"\\]|\\.)*"', '""', query)
        assert all(quote_free.count(left) == quote_free.count(right) for left, right in (("(", ")"), ("{", "}"), ("[", "]")))
        assert set(re.findall(r'([a-z_]+)\s*(?:=~|=)\s*""', quote_free)) <= allowed
        for group in re.findall(r"by\s*\(([^()]+)\)", quote_free):
            assert {label.strip() for label in group.split(",")} <= allowed
        if "histogram_quantile" in query:
            assert "_bucket[" in query or "_bucket{" in query
            assert re.search(r"\bby\s*\([^)]*\ble\b", query)

    dashboards = []
    for path in sorted((base / "grafana/dashboards").glob("*.json")):
        record = json.loads(path.read_bytes())
        assert record["uid"].startswith("autopilot-") and record["time"]["from"] and record["panels"]
        for panel in record["panels"]:
            assert panel["description"] and panel["datasource"]["uid"] == source["datasources"][0]["uid"]
            for target in panel["targets"]:
                verify(target["expr"])
        dashboards.append({"path": path.relative_to(ROOT).as_posix(), "uid": record["uid"], "panels": len(record["panels"])})
    rules = [rule for group in alerts["groups"] for rule in group["rules"]]
    for rule in rules:
        verify(rule["expr"])
        assert rule["for"] and rule["labels"]["severity"] and rule["annotations"]["description"]
    assert len({record["uid"] for record in dashboards}) == len(dashboards) == 5
    # Every exporter-emitted series is bounded, including _created where enabled.
    bounded_series = {
        "http_requests_total": len(ROUTES) * len(METHODS) * 6 * 2,
        "http_request_duration_seconds": len(ROUTES) * (len(LONG) + 4),
        "operations_total": len(OPERATIONS) * len(RESULTS) * 2,
        "operation_duration_seconds": len(OPERATIONS) * (len(SHORT) + 4),
        "observations": len(OPERATIONS) * 6 * (len(COUNT) + 4),
        "provider_dispatches_total": len(PROVIDERS) * len(PURPOSES) * len(MODES) * 2,
        "provider_outcomes_total": len(PROVIDERS) * len(PURPOSES) * len(RESULTS) * 2,
        "provider_dispatch_markers_total": len(PROVIDERS) * len(PURPOSES) * 2,
        "provider_duration_seconds": len(PROVIDERS) * len(MODES) * (len(LONG) + 4),
        "provider_evidence_total": 2 * 2 * 2,
        "http_active_requests": 1,
        "streams_total": 6 * 2,
        "stream_duration_seconds": len(LONG) + 4,
        "stream_first_output_seconds": 2 * (len(LONG) + 4),
        "telemetry_export_spans_total": 5 * 2,
    }
    return {"dashboards": dashboards, "panels": sum(d["panels"] for d in dashboards), "alert_rules": len(rules),
            "query_metric_references": dict(used), "invalid_references": 0, "promtool_found": bool(shutil.which("promtool")),
            "validation": "static YAML, JSON, metric/label referencing and histogram aggregation checks",
            "query_execution": False, "maximum_theoretical_series": bounded_series}


async def run(mode: str, out: Path) -> dict:
    if mode == "tracing":
        summary, scrape = await tracing(ROOT)
        out.mkdir(parents=True, exist_ok=True)
        (out / "gateway.prom").write_text(scrape, encoding="utf-8")
        for index, worker in enumerate(summary.pop("worker_registry_exposition")):
            (out / f"worker-{index}.prom").write_text(worker, encoding="utf-8")
        return summary
    if mode == "metrics":
        return histogram()
    if mode == "cardinality":
        return await cardinality()
    if mode == "history-profiling":
        return await history(ROOT)
    if mode == "overhead":
        return await overhead(ROOT)
    if mode == "exporter-failure":
        return await exporter_failure(ROOT)
    if mode == "privacy":
        return await privacy(ROOT)
    return dashboards()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tracing", "metrics", "cardinality", "privacy", "exporter-failure",
                                         "history-profiling", "overhead", "dashboards"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    result = asyncio.run(run(args.mode, output))
    result["reproduce"] = f"python -B scripts/evaluate_observability.py {args.mode} --output-dir {output.as_posix()}"
    write(output, "run.json", result)
    files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS")
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files), encoding="utf-8",
    )
    print(f"B25 {args.mode} passed")


if __name__ == "__main__":
    main()
