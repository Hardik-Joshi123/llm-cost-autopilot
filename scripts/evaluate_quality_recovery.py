"""Replay B14 quality recovery with strict disposable accounting and no live calls."""

import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.recovery import experiment  # noqa: E402


def serialize(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError("Unexpected benchmark value.")


def main() -> None:
    flags = argparse.ArgumentParser(description=__doc__)
    flags.add_argument("--output-dir", type=Path, default=ROOT / "reports/evaluation/b14")
    args = flags.parse_args()
    result = asyncio.run(experiment(ROOT))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "run.json").write_text(json.dumps(result, indent=2, default=serialize) + "\n", encoding="utf-8")
    lines = ["# B14 offline quality recovery", "",
             "Synthetic SDK answers with strict, disposable accounting and quality audit records.", "",
             "| Policy | Requests | Calls | Correct delivery | Known USD subtotal |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, result_row in result["results"].items():
        row = result_row["metrics"]
        lines.append(f"| {name} | {row['requests']} | {row['provider_invocations']} | "
                     f"{row['correct_delivered']} | {row['known_subtotal_usd']} |")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
