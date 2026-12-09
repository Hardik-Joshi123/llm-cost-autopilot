"""Run the bounded offline cost baseline through the strict gateway."""

import argparse
import asyncio
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_cost_router.benchmarking.metrics import BenchmarkConfig, load_workload  # noqa: E402
from llm_cost_router.benchmarking.runner import run_benchmark, write_artifacts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline",), default="offline")
    parser.add_argument("--workload", type=Path, default=PROJECT_ROOT / "benchmarks/fixtures/baseline-v1.json")
    parser.add_argument("--reference-model", default="gpt-4o")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=5)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/benchmarks")
    args = parser.parse_args()

    try:
        config = BenchmarkConfig.model_validate({
            "mode": args.mode, "fixed_model": args.reference_model, "repetitions": args.repetitions,
            "concurrency": args.concurrency, "timeout_seconds": args.timeout_seconds,
        })
        workload, checksum = load_workload(args.workload)
        run = asyncio.run(run_benchmark(workload, checksum, config, project_root=PROJECT_ROOT))
        destination = write_artifacts(run, args.output_dir)
    except (KeyError, OSError, ValueError):
        parser.exit(2, "Benchmark rejected. Check workload, model, run bounds and output directory.\n")
    except Exception:
        parser.exit(1, "Offline benchmark failed.\n")
    print(destination)


if __name__ == "__main__":
    main()
