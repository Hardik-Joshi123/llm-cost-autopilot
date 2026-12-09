"""Run a bounded B19 financial experiment into a fresh output directory."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking import budget_management  # noqa: E402

EXPERIMENTS = {
    "enforcement": budget_management.enforcement,
    "warnings": budget_management.warning_experiment,
    "routing": budget_management.routing_experiment,
    "allocation": budget_management.allocation_experiment,
}


async def run(name: str) -> dict:
    async with asyncio.timeout(100):
        return await EXPERIMENTS[name](ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.experiment))
    destination = args.output_dir or ROOT / "reports" / "budgets" / f"b19-{args.experiment}"
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "run.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    metrics = json.dumps(result["metrics"], indent=2, default=str)
    (destination / "summary.md").write_text(
        f"# B19 {args.experiment} experiment\n\n{result['environment']}\n\n"
        f"Workload SHA-256 `{result['manifest_sha256']}`\n\n"
        f'Reproduce with `python -B scripts/evaluate_budget_management.py {args.experiment} --output-dir <fresh-directory>`.\n\n'
        f"```json\n{metrics}\n```\n", encoding="utf-8",
    )
    print(metrics)
    print(destination.resolve())


if __name__ == "__main__":
    main()
