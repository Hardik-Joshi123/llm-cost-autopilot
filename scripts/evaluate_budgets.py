"""Run one bounded B18 experiment and write a fresh JSON and Markdown artifact."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking import budgets  # noqa: E402

EXPERIMENTS = {"reservations": budgets.reservations, "reconciliation": budgets.reconciliation, "gateway": budgets.gateway}


async def run(name):
    async with asyncio.timeout(90):
        return await EXPERIMENTS[name](ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.experiment))
    out = args.output_dir or ROOT / "reports" / "budgets" / f"b18-{args.experiment}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.json").write_text(json.dumps(result, default=str, indent=2) + "\n", encoding="utf-8")
    summary = json.dumps(result["metrics"], default=str, indent=2)
    (out / "summary.md").write_text(
        f"# B18 {args.experiment} experiment\n\n{result['environment']}\n\n"
        f"Workload SHA-256 `{result['manifest_sha256']}`\n\n"
        f'Reproduce with `python -B scripts/evaluate_budgets.py {args.experiment} --output-dir <fresh-directory>`.\n\n'
        f"```json\n{summary}\n```\n", encoding="utf-8",
    )
    print(summary)
    print(out.resolve())


if __name__ == "__main__":
    main()
