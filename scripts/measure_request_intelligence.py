"""Measure the saved B09 classifier locally without gateway or provider I/O."""

import argparse
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits  # noqa: E402

from llm_cost_router.api.schemas import CompletionRequest  # noqa: E402
from llm_cost_router.classifier.categorization import categorize  # noqa: E402
from llm_cost_router.classifier.complexity import analyze_complexity  # noqa: E402
from llm_cost_router.classifier.dataset import json_bytes  # noqa: E402
from llm_cost_router.classifier.request_features import extract_features  # noqa: E402
from llm_cost_router.classifier.supervised import MODEL_ROOT, load_trusted_bundle  # noqa: E402

MEASUREMENTS = 60
WARMUPS = 5


def stats(samples: list[float]) -> dict[str, float | int]:
    ordered = sorted(samples)
    return {"n": len(ordered), "median_ms": median(ordered), "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1],
            "max_ms": ordered[-1]}


def measure() -> dict:
    cases = {
        "short": CompletionRequest(prompt="What does a hygrometer measure?"),
        "medium": CompletionRequest(prompt="Design a concurrency policy for a shared printer queue with stalled workers and deadlines."),
        "long": CompletionRequest(prompt="Summarize this document: " + "The fictional observatory held an open day. " * 1300),
        "conversation": CompletionRequest(messages=[
            {"role": "assistant", "content": "The timer uses a mutable global index in the previous example."},
            {"role": "user", "content": "Explain why the previous version fails under concurrency."},
        ]),
        "multilingual": CompletionRequest(prompt="इस वाक्य का फ्रेंच में अनुवाद करें: आज मौसम साफ है।"),
        "repetitive": CompletionRequest(prompt="Analyze. " * 7200),
    }
    result: dict = {"measurements_per_case": MEASUREMENTS, "warmups_per_case": WARMUPS, "cases": {}}
    loads = []
    with threadpool_limits(limits=1):
        for _ in range(WARMUPS):
            load_trusted_bundle(ROOT / MODEL_ROOT, "b09-v1")
        for _ in range(12):
            at = perf_counter_ns()
            model = load_trusted_bundle(ROOT / MODEL_ROOT, "b09-v1")
            loads.append((perf_counter_ns() - at) / 1e6)
        result["loading"] = stats(loads)
        result["artifact_sha256"] = model.manifest.artifact_sha256
        result["artifact_bytes"] = model.manifest.artifact_bytes
        result["runtime"] = model.manifest.runtime
        for name, case in cases.items():
            extraction, inference, total = [], [], []
            for i in range(WARMUPS + MEASUREMENTS):
                start = perf_counter_ns()
                features = extract_features(case)
                features_done = perf_counter_ns()
                task = categorize(features)
                complexity = analyze_complexity(features, task)
                infer_start = perf_counter_ns()
                model.predict(case, features, task.primary, complexity.level)
                finish = perf_counter_ns()
                if i >= WARMUPS:
                    extraction.append((features_done - start) / 1e6)
                    inference.append((finish - infer_start) / 1e6)
                    total.append((finish - start) / 1e6)
            result["cases"][name] = {"characters": features.characters, "extraction": stats(extraction),
                                     "ml_inference": stats(inference), "combined": stats(total)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ml/b09/timings.json")
    args = parser.parse_args()
    metrics = measure()
    with args.output.open("xb") as handle:
        handle.write(json_bytes(metrics))
    print(args.output)
