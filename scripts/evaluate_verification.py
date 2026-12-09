"""Execute B13 verification using synthetic SDK fixtures and isolated SQLAlchemy storage."""

import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.verification import evaluate_verification  # noqa: E402


def _decimal(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError("Unsupported artifact value.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/evaluation/b13")
    args = parser.parse_args()
    experiment = asyncio.run(evaluate_verification(ROOT))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = json.dumps(experiment, indent=2, default=_decimal) + "\n"
    (args.output_dir / "run.json").write_text(result, encoding="utf-8")
    rows = ["# B13 offline verification", "",
            "Scripted judgments and synthetic prices exercise the active gateway and strict ledger.", "",
            "| Policy | Foreground | Provider calls | Known USD subtotal | Complete |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name, output in experiment["results"].items():
        values = output["metrics"]
        rows.append(f"| {name} | {values['foreground_completed']} | {values['total_operations']} | "
                    f"{values['known_subtotal']} | {values['financial_complete']} |")
    (args.output_dir / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
