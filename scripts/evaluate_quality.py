"""Run B12 synthetic answer fixtures locally and emit content-free evaluation evidence."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.evaluation.contracts import EvaluationInput, EvaluationSummary, TextReference  # noqa: E402
from llm_cost_router.evaluation.dataset import AnswerFixture, Corpus, load_corpus, read_protected_inputs  # noqa: E402
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR, METRICS  # noqa: E402
from llm_cost_router.evaluation.reporting import aggregate, classification_report  # noqa: E402
from llm_cost_router.evaluation.text_metrics import normalize  # noqa: E402
DATA = ROOT / "datasets/evaluation/b12-v1"


def _checks(fixture: AnswerFixture, result: EvaluationSummary) -> list[dict[str, Any]]:
    by_id = {row.metric.id: row for row in result.metrics}
    records = []
    for check in fixture.expect:
        actual = by_id[check.metric]
        agree = check.status == actual.status and (check.passed is None or check.passed == actual.passed)
        if check.minimum_score is not None:
            agree = agree and actual.score is not None and actual.score >= check.minimum_score
        records.append({"expected": check.model_dump(mode="json"), "agreement": agree})
    return records


def run(corpus: Corpus) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, EvaluationInput]]:
    cases = {case.id: case for case in corpus.cases}
    outputs, by_split, by_kind = [], defaultdict(list), defaultdict(list)
    classifier_pairs: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    labels: dict[str, tuple[str, ...]] = {}
    evaluation_inputs = {}
    for fixture in corpus.fixtures:
        case = cases[fixture.case_id]
        item = EvaluationInput(
            id=fixture.id, case=case, answer=fixture.answer, outcome=fixture.outcome, provenance="synthetic_fixture",
            mode="stream" if case.request.stream else "unary", population="fixture_suite",
        )
        evaluation_inputs[fixture.id] = item
        result = LOCAL_EVALUATOR.evaluate(item)
        checks = _checks(fixture, result)
        outputs.append({"kind": fixture.kind, "split": case.split, "expectations": checks, "result": result.model_dump(mode="json")})
        by_split[case.split].append(result)
        by_kind[fixture.kind].append(result)
        if isinstance(case.reference, TextReference):
            spec = next((row for row in case.rubric.metrics if row.id == "classification"), None)
            if spec is not None and any(row.metric.id == "classification" and row.status == "evaluated" for row in result.metrics):
                label = normalize(case.reference.accepted[0], spec.normalization)
                prediction = normalize(item.answer, spec.normalization)
                accepted = {normalize(value, spec.normalization) for value in case.reference.accepted}
                allowed = tuple(normalize(value, spec.normalization) for value in case.reference.label_space)
                labels[case.id] = allowed
                classifier_pairs[case.id].append((label, label if prediction in accepted else prediction if prediction in allowed else None))
    summary = {
        "version": "b12-evaluation-v1", "evaluation_origin": "synthetic_fixture",
        "dataset_sha256": corpus.case_sha256, "fixture_sha256": corpus.fixture_sha256,
        "cases": len(corpus.cases), "fixtures": len(corpus.fixtures), "case_coverage": len({row.case_id for row in corpus.fixtures}),
        "measurement_case_coverage": len({row["result"]["case_id"] for row in outputs if row["result"]["evaluated"]}),
        "expectations": dict(Counter("agreed" if item["agreement"] else "disagreed" for row in outputs for item in row["expectations"])),
        "expectations_by_kind": {
            kind: dict(Counter("agreed" if item["agreement"] else "disagreed"
                               for row in outputs if row["kind"] == kind for item in row["expectations"]))
            for kind in sorted(by_kind)
        },
        "expectations_by_split": {
            split: dict(Counter("agreed" if item["agreement"] else "disagreed"
                                for row in outputs if row["split"] == split for item in row["expectations"]))
            for split in sorted(by_split)
        },
        "aggregate": aggregate([item for rows in by_split.values() for item in rows]),
        "splits": {key: aggregate(value)["coverage"] for key, value in sorted(by_split.items())},
        "fixture_kinds": {key: aggregate(value)["coverage"] for key, value in sorted(by_kind.items())},
        "challenge_fixture_ids": [row["result"]["id"] for row in outputs if row["split"] == "challenge"],
        "classification": {
            "method": "separate declared label spaces; macro F1 over labels with reference support",
            "cases": {key: classification_report(pairs, labels=labels[key]) for key, pairs in sorted(classifier_pairs.items())},
        },
        "registry": {key: {"version": row.identity.version, "references": sorted(row.references) if row.references else None,
                           "semantics": row.semantics, "bounded_score_range": [0, 1]} for key, row in METRICS.items()},
    }
    return outputs, summary, evaluation_inputs


def measure(inputs: dict[str, EvaluationInput], repetitions: int, warmup: int = 3) -> dict[str, Any]:
    targets = {
        "short_exact": "qa-tide-marker-1", "numeric": "math-sensor-increment-1",
        "extraction": "extract-marked-ports-1", "structured_json": "extract-invoice-shape-1",
        "medium_summary": "sum-vault-paragraph-1", "longer_reference": "sum-garden-rules-1",
        "static_python": "code-gen-initials-1", "mixed_metrics": "translate-en-spanish-1",
    }
    results = {}
    for label, key in targets.items():
        item = inputs[key]
        if label == "longer_reference":
            # Stress the local LCS path separately from the accuracy fixtures.
            reference = item.case.reference
            assert isinstance(reference, TextReference)
            extended = reference.model_copy(update={"accepted": tuple("\n".join([text] * 8) for text in reference.accepted)})
            item = item.model_copy(update={"answer": "\n".join([item.answer] * 8),
                                           "case": item.case.model_copy(update={"reference": extended})})

        def action() -> EvaluationSummary:
            return LOCAL_EVALUATOR.evaluate(item)

        for _ in range(warmup):
            action()
        ticks = []
        for _ in range(repetitions):
            start = perf_counter_ns()
            action()
            ticks.append((perf_counter_ns() - start) / 1_000_000)
        ticks.sort()
        results[label] = {
            "fixture": key, "answer_characters": len(item.answer),
            "reference_characters": sum(len(value) for value in item.case.reference.accepted)
            if isinstance(item.case.reference, TextReference) else None,
            "metrics": len(item.case.rubric.metrics), "samples": repetitions, "warmup": warmup,
            "timing_only_input_extension": label == "longer_reference",
            "median_ms": median(ticks), "p95_ms": ticks[ceil(0.95 * len(ticks)) - 1], "max_ms": ticks[-1],
        }
    return results


def _encode(value: Any) -> str:
    def decimal(value: object) -> str:
        if isinstance(value, Decimal):
            return str(value)
        raise TypeError("Unsupported artifact value.")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=decimal) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/evaluation/b12")
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    if not 5 <= args.repetitions <= 40:
        parser.error("Use 5–40 timing samples per profile.")
    corpus = load_corpus(DATA / "cases.jsonl", DATA / "responses.jsonl", protected=read_protected_inputs(ROOT))
    outputs, summary, inputs = run(corpus)
    lines = "".join(_encode(row) for row in outputs)
    summary["result_sha256"] = sha256(lines.encode()).hexdigest()
    summary["configuration"] = {"network": False, "provider_calls": 0, "reference_calls": 0, "judge_calls": 0,
                                "max_answer_characters": 20_000, "clock": "perf_counter_ns",
                                "timing_repetitions": args.repetitions, "warmup_per_profile": 3}
    summary["timings"] = measure(inputs, args.repetitions)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    contents = {
        "metrics.jsonl": lines, "summary.json": _encode(summary),
        "summary.md": (
            "# B12 local quality evaluation\n\n"
            f"{summary['cases']} reference cases, {summary['fixtures']} synthetic answer fixtures and "
            f"{summary['measurement_case_coverage']} cases with at least one measurement.\n\n"
            f"Expectation agreement {summary['expectations']}. Fixture coverage {summary['aggregate']['coverage']}.\n\n"
            "The output measures explicitly configured deterministic checks. Semantic quality and functional correctness "
            "remain unmeasured. This run used no provider calls.\n"
        ),
    }
    for file, content in contents.items():
        with (args.output_dir / file).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    print(f"{summary['cases']} cases; {summary['fixtures']} fixtures; {summary['expectations']}")
    print(f"Result SHA-256 {summary['result_sha256']}")
    print(args.output_dir.resolve())
    if summary["expectations"].get("disagreed"):
        parser.exit(1, "One or more independently specified expectations failed.\n")


if __name__ == "__main__":
    main()
