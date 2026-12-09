"""Evaluate B11 policies through the real gateway with isolated offline fixtures."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.intelligent import run_intelligent, write_intelligent  # noqa: E402
from llm_cost_router.benchmarking.metrics import BenchmarkConfig, load_workload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/benchmarks/b11-intelligent")
    parser.add_argument("--timeout-seconds", type=float, default=5)
    args = parser.parse_args()
    config = BenchmarkConfig(timeout_seconds=args.timeout_seconds)
    with args.reference_run.open("rb") as source:
        raw = source.read(2_000_001)
    if len(raw) > 2_000_000:
        parser.error("Reference run exceeds the size limit.")
    baseline = json.loads(raw)
    workload, checksum = load_workload(ROOT / "benchmarks/fixtures/baseline-v1.json")
    result = asyncio.run(run_intelligent(workload, checksum, baseline, root=ROOT, timeout=config.timeout_seconds))
    print(write_intelligent(result, args.output_dir))


if __name__ == "__main__":
    main()
