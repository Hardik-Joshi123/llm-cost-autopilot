"""Build or verify the versioned B09 request-intelligence dataset."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.metrics import load_workload  # noqa: E402
from llm_cost_router.classifier.dataset import (  # noqa: E402
    DATASET_VERSION, audit, coverage_flags, dataset_bytes, distribution, json_bytes, load_dataset, parse_source, partition,
    read_bounded, split_dataset,
)


def build(source: Path, protected: Path) -> dict[str, bytes]:
    inputs = read_bounded(source)
    rows = parse_source(inputs.decode("utf-8"))
    workload, benchmark_digest = load_workload(protected)
    findings = audit(rows, [case.request for case in workload.cases])
    contents = dataset_bytes(rows)
    digest = sha256(contents).hexdigest()
    manifest = split_dataset(rows, digest)
    split_bytes = json_bytes(manifest.model_dump(mode="json"))
    splits = partition(rows, manifest, digest)
    dataset = {
        "dataset_version": DATASET_VERSION, "dataset_sha256": digest, "splits_sha256": sha256(split_bytes).hexdigest(),
        "source_sha256": sha256(inputs).hexdigest(), "annotation_rubric": "annotation-rubric-v1",
        "provenance": "codex-synthetic-author-v1", "generation": "deterministic authored records",
        "rejected_examples": 0, "benchmark_sha256": benchmark_digest, "overlap_audit": findings,
        "total": distribution(rows), "partitions": {name: distribution(values) for name, values in splits.items()},
        "limitations": ["Synthetic author labels with no independent human review.",
                        "Group metadata and bounded lexical audits cannot rule out all semantic overlap."],
    }
    return {"examples.jsonl": contents, "splits.json": split_bytes, "manifest.json": json_bytes(dataset)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "validate"))
    parser.add_argument("--output", type=Path, default=ROOT / "data/classifier/b09-v1")
    args = parser.parse_args()
    try:
        artifacts = build(ROOT / "data/classifier/b09-source.txt", ROOT / "benchmarks/fixtures/baseline-v1.json")
        if args.action == "build":
            args.output.mkdir(parents=True, exist_ok=False)
            for name, payload in artifacts.items():
                (args.output / name).write_bytes(payload)
        else:
            for name, payload in artifacts.items():
                if read_bounded(args.output / name) != payload:
                    raise ValueError(f"Dataset verification mismatch for {name}.")
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and type(exc) is ValueError:
            parser.exit(2, str(exc) + "\n")
        parser.exit(2, "Dataset build or validation failed. Check metadata and the output location.\n")
    print(args.output / "manifest.json")
    rows, _ = load_dataset(args.output / "examples.jsonl")
    print(json_bytes(coverage_flags(rows)).decode("utf-8").strip())


if __name__ == "__main__":
    main()
