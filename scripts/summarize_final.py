"""Summarize fresh T100 artifacts without mixing workloads or filling missing evidence."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from html import escape
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from scripts.evaluate_final import latency, save

D = Decimal
Row = dict[str, Any]


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def workload(directory: Path, number: int) -> tuple[str, Row]:
    batch = next((directory / "protected").glob(f"{number:02}-*"))
    paths = list(batch.rglob("run.json")) or list(batch.rglob("summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one protected artifact for {number:02}: {paths!r}")
    return paths[0].relative_to(directory).as_posix(), read(paths[0])


def pairs(left, right, value, identity) -> list:
    first = {identity(item): value(item) for item in left}
    second = {identity(item): value(item) for item in right}
    if first.keys() != second.keys() or len(first) != len(left) or len(second) != len(right):
        raise ValueError("Compared arms must use the same unique workload identities.")
    return [(key, item, second[key]) for key, item in first.items()]


def charge_pairs(paired) -> Row:
    complete = [(D(a), D(b)) for _, a, b in paired if a is not None and b is not None]
    left, right = ((sum(column, D(0)) for column in zip(*complete)) if complete else (None, None))
    return {"requested": len(paired), "matched_complete": len(complete),
            "excluded_missing_total": len(paired) - len(complete),
            "left_usd": left, "right_usd": right, "all_requested_total_available": len(complete) == len(paired),
            "savings_usd": left - right if left is not None and right is not None else None,
            "savings_percent": (left - right) * 100 / left if left and right is not None else None}


def correct_pairs(paired) -> Row:
    return dict(Counter(
        "missing_compatible_evidence" if a is None or b is None else
        "both_correct" if a and b else "both_incorrect" if not a and not b else
        "baseline_correct" if a else "candidate_correct"
        for _, a, b in paired
    ))


def cover(requested: int, delivered: int, evaluated: int, correct: int) -> Row:
    assert 0 <= correct <= evaluated <= delivered <= requested
    return {"requested": requested, "delivered": delivered, "evaluated": evaluated, "correct": correct,
            "unevaluated_or_indeterminate_delivery": delivered - evaluated, "undelivered": requested - delivered,
            "delivery_rate": delivered / requested if requested else None,
            "evaluation_coverage": evaluated / delivered if delivered else None,
            "evaluated_correctness": correct / evaluated if evaluated else None,
            "known_correct_delivery": correct / requested if requested else None}


def cost(arms: dict[str, list[Row]], b11: Row) -> tuple[Row, Row, Row]:
    details, distributions = {}, {}
    checks: Counter[str] = Counter()
    for arm, rows in arms.items():
        charges = [row["charge"] for row in rows if row["charge"]]
        known = [D(item["known_subtotal"]) for item in charges if item["known_subtotal"] is not None]
        priced = [D(item["total"]) for item in charges if item["total"] is not None]
        purposes: dict[str, Decimal] = defaultdict(Decimal)
        for item in charges:
            for purpose, value in item["by_purpose"].items():
                purposes[purpose] += D(value)
            if item["known_subtotal"] is not None:
                assert sum(map(D, item["by_purpose"].values()), D(0)) == D(item["known_subtotal"])
                classified = sum((D(item[key]) for key in ("generation_subtotal", "verification_subtotal")
                                  if item[key] is not None), D(0))
                assert classified == D(item["known_subtotal"])
                checks["known_and_purpose_conservation"] += 1
            if item["total"] is not None:
                assert item["status"] == "complete" and D(item["total"]) == D(item["known_subtotal"])
                checks["completed_parent_conservation"] += 1
            if item["counts"] and item["counts"]["unpriced"]:
                assert item["total"] is None
                checks["unknown_unpriced_parent_total"] += 1
        outcomes = Counter(row["outcome"] for row in rows)
        delivered = outcomes["completed"]
        correct = sum(row["correct"] is True for row in rows)
        known_on_delivery = [D(row["charge"]["total"]) for row in rows if row["outcome"] == "completed"
                             and row["charge"] and row["charge"]["total"] is not None]
        useful_complete = [row for row in rows if row["correct"] is True and row["charge"]
                           and row["charge"]["total"] is not None]
        details[arm] = {
            **cover(len(rows), delivered, sum(row["correct"] is not None for row in rows), correct),
            "complete_requests": len(priced), "known_usd": sum(known) if known else None,
            "all_requested_usd": sum(priced) if len(priced) == len(rows) else None,
            "known_by_purpose_usd": dict(purposes), "known_foreground_usd": sum(
                (amount for purpose, amount in purposes.items() if purpose in
                 ("original", "retry", "fallback", "escalation")), D(0)) if known else None,
            "potentially_dispatched_ledger_calls": sum(item["counts"]["potentially_dispatched"]
                                                       for item in charges if item["counts"]),
            "unpriced_attempts": sum(item["counts"]["unpriced"] for item in charges if item["counts"]),
            "outcomes": dict(outcomes), "financial_statuses": dict(Counter(item["status"] for item in charges)),
            "known_spend_per_delivered_usd": sum(known) / delivered if known and delivered else None,
            "known_spend_per_correct_delivery_usd": sum(known) / correct if known and correct else None,
            "complete_usd_per_complete_delivered": mean(known_on_delivery) if known_on_delivery else None,
            "complete_correct_deliveries": len(useful_complete),
            "complete_usd_per_evaluated_correct": mean(D(row["charge"]["total"]) for row in useful_complete)
            if useful_complete else None,
            "foreground_ms": latency([row["foreground_ms"] for row in rows if row["foreground_ms"] is not None]),
        }
        distributions[arm] = {
            "requested_models": dict(Counter(row["model"] for row in rows if row["model"])),
            "native_answer_models": dict(Counter(row["native_model"] for row in rows if row["native_model"])),
            "requested_native_mismatches": sum(bool(row["native_model"] and row["model"] != row["native_model"]) for row in rows),
            "candidate_observations": b11["runs"].get(arm, {}).get("routing"),
        }
    comparison = {}

    def identity(row: Row) -> tuple[str, int]:
        return row["case_id"], row["repetition"]

    for baseline in ("fixed", "routing"):
        for candidate in arms:
            if candidate == baseline or (baseline == "routing" and candidate == "fixed"):
                continue
            charge = charge_pairs(pairs(arms[baseline], arms[candidate], lambda row: (row["charge"] or {}).get("total"), identity))
            quality = correct_pairs(pairs(arms[baseline], arms[candidate], lambda row: row["correct"], identity))
            comparison[f"{baseline} vs {candidate}"] = {"cost": charge, "quality": quality}
    return {"arms": details, "matched": comparison,
            "limits": ["Fixture pricing and SDKs.", "The quality-first arm uses a different verification policy.",
                       "Known spend ratios are lower-bound numerator descriptions.", "Unavailable exposure is unquantified."]}, distributions, dict(checks)


def predict(cases: list[Row]) -> Row:
    results = {}
    for objective in ("cost", "latency", "quality"):
        records = [row for case in cases for row in case["predictions"] if row["objective"] == objective]
        matched = [(D(row["predicted"]), D(row["actual"])) for row in records if row["matching"] == "matched"
                   and row["predicted"] is not None and row["actual"] is not None]
        residuals = [actual - estimate for estimate, actual in matched]
        relative = [abs(actual - estimate) / abs(actual) for estimate, actual in matched if actual]
        absolute = list(map(abs, residuals))
        results[objective] = {"matched": len(matched), "missing_prediction": sum(row["predicted"] is None for row in records),
                              "missing_compatible_actual": sum(row["actual"] is None for row in records),
                              "signed_bias_actual_minus_prediction": mean(residuals) if matched else None,
                              "mean_absolute_error": mean(absolute) if matched else None,
                              "median_absolute_error": median(absolute) if matched else None,
                              "root_mean_squared_error": mean(x * x for x in residuals).sqrt() if matched else None,
                              "mean_absolute_relative_error": mean(relative) if relative else None, "nonzero_actual_count": len(relative),
                              "evidence_match_reasons": dict(Counter(row["matching"] for row in records))}
    return {"controlled_per_attempt": results, "foreground_and_workflow_forecast": None,
            "boundary": "Means and errors apply only within matching method, unit and ledger observation."}


def quality(verification: Row, off: Row, recovery: Row) -> Row:
    arms = {**verification["results"], "off": off}
    assert off["protected_case_sha256"] == verification["protected_case_sha256"]
    assert off["protected_answer_sha256"] == verification["protected_answer_sha256"]
    outcome = {"verification_arms": {name: arm["metrics"] for name, arm in arms.items()}, "verification_cost": {}}
    for name, trial in arms.items():
        labels = pairs(arms["off"]["cases"], trial["cases"], lambda row: row["expected_correct"], lambda row: row["case"])
        assert all(a == b for _, a, b in labels)
        outcome["verification_arms"][name]["fixture_ground_truth_coverage"] = cover(
            len(labels), trial["metrics"]["foreground_completed"], sum(a is not None for _, a, _ in labels),
            sum(a is True for _, a, _ in labels))
        outcome["verification_arms"][name]["labeled_detection_coverage"] = trial["metrics"]["binary_decision_coverage"]
        for baseline in ("off", "legacy", "all-applicable"):
            if baseline == name:
                continue
            outcome["verification_cost"][f"{baseline} vs {name}"] = charge_pairs(pairs(
                arms[baseline]["cases"], trial["cases"], lambda row: row["accounting"]["total"], lambda row: row["case"]))
    outcome["recovery_arms"] = {}
    for name, arm in recovery["results"].items():
        values = arm["metrics"]
        delivered = sum(n for state, n in values["delivery"].items() if state != "no_selection")
        outcome["recovery_arms"][name] = {**values, "coverage": cover(
            values["requests"], delivered, values["correct_delivered"] + values["incorrect_delivered"], values["correct_delivered"])}
    condition = recovery["results"]["conditional"]
    extra = condition["metrics"]["known_by_purpose_usd"].get("escalation")
    outcome["recovery_known_escalation_usd_per_recovered_correct"] = D(extra) / condition["metrics"]["corrected"]
    outcome["recovery_pairs"] = {}
    for baseline in ("original-only", "always-alternative"):
        arm = recovery["results"][baseline]
        outcome["recovery_pairs"][baseline] = {
            "cost": charge_pairs(pairs(arm["cases"], condition["cases"], lambda row: row["accounting"]["total"], lambda row: row["case"])),
            "correctness": correct_pairs(pairs(arm["cases"], condition["cases"], lambda row: row["delivered_correct"], lambda row: row["case"])),
        }
    outcome["unmeasured"] = ["User satisfaction", "Real judge accuracy", "End-to-end empirical preservation"]
    return outcome


def failures(data: dict[int, tuple[str, Row]]) -> Row:
    cases = {}
    allowed = ("http", "status", "error", "code", "cancelled", "deltas", "output_observed", "provider_invocations",
               "sdk_calls", "worker_sdk_calls", "calls", "stale_owner_denied", "rediscovered", "replay", "audit_reasons",
               "initial_state", "delivery_failed", "known_usd", "complete_usd", "scene", "scenario", "delivered_purpose")
    for number in (20, 21, 22, 23, 24, 25, 26):
        name, workload_data = data[number]
        runs = workload_data.get("results", {"single": workload_data})
        for arm, data_row in runs.items():
            rows = []
            for case in data_row.get("cases", []):
                financial = case.get("financial") or {}
                rows.append({"case": case["case"], **{key: case[key] for key in allowed if key in case},
                    "attempts": [{key: attempt.get(key) for key in ("purpose", "status", "provider")}
                                 for attempt in case.get("attempts", [])],
                    "financial": {key: financial[key] for key in ("status", "total", "known_subtotal", "counts") if key in financial}})
            cases[f"{number}/{arm}"] = {"source": name, "metrics": data_row.get("metrics"), "cases": rows}
    return {"execution": "Mock SDK faults, disposable SQLite and Redis/broker protocol simulations", "matrix": cases,
            "circuit_controls": data[20][1]["controls"],
            "blocked_live": ["PostgreSQL loss/recovery with multiple processes", "Independent worker kill and fencing",
                             "Redis restart/Lua and quota/circuit failover", "Network degraded proxy/SSE drain"]}


def adaptive(data: dict[int, tuple[str, Row]]) -> Row:
    _, ranking = data[38]
    groups: dict[str, Counter] = defaultdict(Counter)
    for item in ranking["held_out"]:
        segment = groups[item["task"]]
        segment["requested"] += 1
        segment["changed_selection"] += item["baseline"] != item["adaptive"]
        for arm in ("baseline", "adaptive"):
            model = item[arm]
            segment[arm + "_correct"] += item["labels"][model]["correct"]
            segment[arm + "_delivered"] += item["labels"][model]["status"] == "delivered"
            segment[arm + "_unknown_finance"] += item["labels"][model]["usd"] is None
    adjustments = [adjustment for decision in ranking["decisions"] for adjustment in decision["adjustments"]]
    return {"metrics": ranking["metrics"], "selection_by_task": groups, "adjustments": adjustments,
            "frozen_policy_fingerprint": ranking["policy_fingerprint"], "history": ranking["history"],
            "contextual_assignment": data[39][1]["metrics"], "shadow": data[40][1]["metrics"],
            "lifecycle": data[41][1]["metrics"], "off_policy": data[37][1]["off_policy"],
            "limits": ["Controlled labels and compatible pricing snapshots", "No causal or field quality claim",
                       "Execution of the shadow alternative was deliberately withheld"]}


def chart(path: Path, title: str, unit: str, values: list[tuple[str, float | None]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    height = 80 + len(values) * 30
    scale = max([v for _, v in values if v is not None], default=1) or 1
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="730" height="{height}" viewBox="0 0 730 {height}" role="img" aria-labelledby="title">',
             f'<title id="title">{escape(title)}</title><rect width="100%" height="100%" fill="#ffffff"/>',
             f'<text x="26" y="30" fill="#143047" font-family="sans-serif" font-size="17">{escape(title)}</text>']
    for index, (label, value) in enumerate(values):
        y = 59 + index * 30
        lines.append(f'<text x="26" y="{y}" fill="#143047" font-family="sans-serif" font-size="13">{escape(label)}</text>')
        if value is not None:
            width = value * 322 / scale
            lines.append(f'<rect x="235" y="{y-13}" width="{width:.1f}" height="14" fill="#276d88"/>')
        caption = f"{value:g} {unit}" if value is not None else "Unavailable"
        lines.append(f'<text x="573" y="{y}" fill="#143047" font-family="sans-serif" font-size="13">{escape(caption)}</text>')
    path.write_text("\n".join([*lines, "</svg>"]) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, output = args.input, args.output
    commands, observed = (read(source / "protected" / filename) for filename in ("manifest.json", "observability.json"))
    if len(commands) != 41 or len(observed) != 8 or any(row["exit"] for row in commands + observed):
        raise ValueError("The protected reruns are incomplete or failed.")
    data = {i: workload(source, i) for i in (*range(1, 16), *range(17, 42))}
    baseline, ranked = data[14][1], data[15][1]
    arms = {arm: [row for row in baseline["samples"] if row["policy"] == arm] for arm in baseline["metrics"]}
    arms.update({arm: content["samples"] for arm, content in ranked["runs"].items()})
    prices, routing, invariants = cost(arms, ranked)
    registry = baseline["models"]
    for name, rows in arms.items():
        observed_models = [row["native_model"] for row in rows if row["outcome"] == "completed" and row["native_model"]]
        route = routing[name]
        by_native = {record["native_model"]: record["provider"] for record in registry.values()}
        route["delivered_native_models"] = dict(Counter(observed_models))
        route["delivered_providers"] = dict(Counter(by_native.get(model, "unknown") for model in observed_models))
        if name in ranked["runs"]:
            records = [row.get("decision") or {} for row in ranked["runs"][name]["decisions"]]
            targets = [record["execution_target"] for record in records if record.get("execution_target")]
            route["selected_providers"] = dict(Counter(row["identity"]["provider"] for row in targets))
            route["selected_deployments"] = dict(Counter(row["alias"] for row in targets))
            route["no_execution_target"] = len(records) - len(targets)
    quality_data = quality(data[18][1], read(source / "verification-control.json"), data[19][1])
    quality_data["metric_coverage"] = {key: data[17][1][key] for key in
                                       ("aggregate", "case_coverage", "measurement_case_coverage", "expectations_by_kind")}
    prices["predictions"] = predict(data[36][1]["controlled_ledger"]["cases"])
    prices["sources"] = [data[i][0] for i in (14, 15, 18, 19, 32, 36, 38)]
    routing["budget_aware"] = data[32][1]["metrics"]
    routing["sources"] = [data[i][0] for i in (14, 15, 32)]
    allocation = data[33][1]["metrics"]
    for breakdown in allocation["breakdowns"].values():
        assert sum(map(D, breakdown.values()), D(0)) == D(allocation["guarded_known_usd"])
    finances = {"conservation": invariants, "allocation_dimensions_equal_authoritative_known_subtotal": True,
                "sources": {data[i][0]: data[i][1]["metrics"] for i in range(27, 34)}}
    security = {"evidence": "Offline test fixtures and telemetry canaries",
                "sources": {data[i][0]: data[i][1]["metrics"] for i in range(1, 14)},
                "privacy": read(source / "protected/observability/privacy/run.json")}
    contents = {"cost-comparison": prices, "routing-comparison": routing, "quality-comparison": quality_data,
                "adaptive-evaluation": adaptive(data), "financial-integrity": finances,
                "failure-matrix": failures(data), "security-results": security}
    output.mkdir(parents=True, exist_ok=True)
    for name, value in contents.items():
        save(output / f"{name}.json", value)
    chart(output / "matched-cost.svg", "B07/B11 matched complete synthetic charges (10 of 16 cases)", "USD",
          [(arm, float(prices["matched"][f"fixed vs {arm}"]["cost"]["right_usd"]) if
            prices["matched"][f"fixed vs {arm}"]["cost"]["right_usd"] is not None else None)
           for arm in ("routing", "cost-first", "quality-first", "cold-start", "blocked-cold-start")]
          + [("Fixed", float(prices["matched"]["fixed vs routing"]["cost"]["left_usd"]))])
    load_data = read(source / "load-results.json")
    for mode, metric, name, unit in (
        ("unary", "latency_ms", "unary-latency", "ms"),
        ("unary", "deliveries_per_second", "unary-throughput", "answers/s"),
        ("sse", "sse_first_delta_at_application_ms", "sse-first-delta", "ms"),
    ):
        values = [(f"Concurrency {row['concurrency']}",
                   row["measurements"][metric]["median"] if isinstance(row["measurements"][metric], dict)
                   else row["measurements"][metric]) for row in load_data["cells"] if row["mode"] == mode]
        chart(output / f"{name}.svg", f"{mode.upper()} local synthetic {metric.replace('_', ' ')}", unit, values)


if __name__ == "__main__":
    main()
