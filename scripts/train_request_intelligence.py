"""Train, evaluate and verify a trusted local supplementary classifier."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.metrics import load_workload  # noqa: E402
from llm_cost_router.classifier.analysis import analyze_request  # noqa: E402
from llm_cost_router.classifier.dataset import SplitManifest, audit, json_bytes, load_dataset, partition, read_bounded  # noqa: E402
from llm_cost_router.classifier.supervised import MODEL_FILE, MODEL_ROOT, TARGETS, load_trusted_bundle, model_input, ranked_predictions  # noqa: E402
from llm_cost_router.classifier.train_supervised import TrainingConfig, make_bundle, train  # noqa: E402


def execute(data_dir: Path, bundle_root: Path, evaluation_dir: Path, config: TrainingConfig) -> None:
    bundle = bundle_root / config.model_version
    if evaluation_dir.exists() or bundle.exists():
        raise ValueError("Choose fresh bundle and evaluation destinations.")
    examples, digest = load_dataset(data_dir / "examples.jsonl")
    split_bytes = read_bounded(data_dir / "splits.json")
    split_digest = sha256(split_bytes).hexdigest()
    data_manifest = json.loads(read_bounded(data_dir / "manifest.json"))
    if data_manifest["dataset_sha256"] != digest or data_manifest["splits_sha256"] != split_digest:
        raise ValueError("Dataset or split bytes differ from their audited manifest.")
    workload, benchmark_digest = load_workload(ROOT / "benchmarks/fixtures/baseline-v1.json")
    if data_manifest["benchmark_sha256"] != benchmark_digest:
        raise ValueError("Protected benchmark version differs from the audit.")
    audit(examples, [case.request for case in workload.cases])
    partitions = partition(examples, SplitManifest.model_validate_json(split_bytes), digest)
    estimators, results = train(partitions, config)
    manifest, blob = make_bundle(estimators, results, config, digest, split_digest)
    metadata = json_bytes(manifest.model_dump(mode="json"))

    with TemporaryDirectory(prefix="b09-trusted-reload-") as temp:
        stage_root = Path(temp)
        stage = stage_root / config.model_version
        stage.mkdir()
        (stage / MODEL_FILE).write_bytes(blob)
        (stage / "manifest.json").write_bytes(metadata)
        loaded = load_trusted_bundle(stage_root, config.model_version)
        feature_rows = [model_input(row.request, analyze_request(row.request).features) for row in partitions["test"]]
        for target in TARGETS:
            if ranked_predictions(estimators[target], feature_rows) != ranked_predictions(loaded.estimators[target], feature_rows):
                raise RuntimeError("Reload predictions differ from the fitted pipeline.")
        results["reload"] = {"exact_ranked_prediction_parity": True, "requests": len(feature_rows)}

    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / MODEL_FILE).write_bytes(blob)
    (bundle / "manifest.json").write_bytes(metadata)
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    results.update({"model_version": config.model_version, "dataset_sha256": digest, "splits_sha256": split_digest})
    (evaluation_dir / "evaluation.json").write_bytes(json_bytes(results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/classifier/b09-v1")
    parser.add_argument("--bundle-root", type=Path, default=ROOT / MODEL_ROOT)
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT / "reports/ml/b09")
    parser.add_argument("--model-version", default="b09-v1")
    args = parser.parse_args()
    try:
        execute(args.dataset, args.bundle_root, args.evaluation_dir, TrainingConfig(model_version=args.model_version))
    except RuntimeError as exc:
        parser.exit(2, str(exc) + "\n")
    except (OSError, ValueError, KeyError):
        parser.exit(2, "Training could not validate inputs or publish artifacts. Check the chosen local directories.\n")
    print(args.evaluation_dir / "evaluation.json")


if __name__ == "__main__":
    main()
