"""Validate the B12 quality corpus and reproduce its manifests offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.evaluation.dataset import Corpus, load_corpus, read_protected_inputs, split_manifest  # noqa: E402

DATA = ROOT / "datasets/evaluation/b12-v1"


def write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"An existing artifact differs: {path.name}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def manifests(corpus: Corpus) -> dict[str, object]:
    by_metric = Counter(spec.id for row in corpus.cases for spec in row.rubric.metrics)
    open_ended = sum(any(spec.id in ("semantic", "functional") for spec in row.rubric.metrics) for row in corpus.cases)
    unmeasured = sum(all(spec.id in ("semantic", "functional") for spec in row.rubric.metrics) for row in corpus.cases)
    splits = split_manifest(corpus.cases)
    dataset = corpus.cases[0].dataset.model_dump()
    return {
        "manifest.json": {
            "dataset": dataset, "sha256": corpus.case_sha256, "cases": len(corpus.cases),
            "families": len({row.family for row in corpus.cases}),
            "category": dict(Counter(row.category for row in corpus.cases)),
            "language": dict(Counter(row.language for row in corpus.cases)),
            "difficulty": dict(Counter(row.difficulty for row in corpus.cases)),
            "references": dict(Counter(row.reference.type if row.reference else "rubric_only_or_missing" for row in corpus.cases)),
            "metric": dict(by_metric), "splits": {key: len(items) for key, items in splits.items()},
            "fully_deterministic": len(corpus.cases) - open_ended,
            "partially_deterministic": open_ended - unmeasured, "unmeasured": unmeasured,
            "semantic_or_functional_open": open_ended,
            "provenance": dict(Counter(row.provenance for row in corpus.cases)),
            "protected_requests_checked": corpus.protected_inputs, "protected_overlap": 0,
            "duplicate_cases_or_families": 0, "conflicting_reference_rows": 0, "rejected_rows": 0,
            "reproduce": "python -B scripts/validate_evaluation_dataset.py",
        },
        "split-manifest.json": {"dataset": dataset, "groups_crossing_splits": 0, "splits": splits},
        "response-manifest.json": {
            "dataset": dataset, "version": corpus.fixtures[0].version, "sha256": corpus.fixture_sha256,
            "fixtures": len(corpus.fixtures), "kind": dict(Counter(row.kind for row in corpus.fixtures)),
            "outcomes": dict(Counter(row.outcome for row in corpus.fixtures)),
            "provenance": corpus.fixtures[0].origin, "expectations": sum(len(row.expect) for row in corpus.fixtures),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    corpus = load_corpus(DATA / "cases.jsonl", DATA / "responses.jsonl", protected=read_protected_inputs(ROOT))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, manifest in manifests(corpus).items():
        write_json(args.output_dir / name, manifest)
    print(f"{len(corpus.cases)} cases; {len(corpus.fixtures)} fixtures; {corpus.protected_inputs} protected requests checked")
    print(f"Cases SHA-256 {corpus.case_sha256}")
    print(f"Responses SHA-256 {corpus.fixture_sha256}")


if __name__ == "__main__":
    main()
