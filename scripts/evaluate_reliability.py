"""Compare reliability policies using the active gateway and synthetic SDK faults."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.reliability import experiment, serialize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/reliability/b15")
    destination = parser.parse_args().output_dir
    results = asyncio.run(experiment(ROOT))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "run.json").write_text(json.dumps(results, indent=2, default=serialize) + "\n", encoding="utf8")
    lines = [
        "# B15 synthetic reliability comparison", "",
        "Active ASGI gateway, controlled SDK faults, disposable strict accounting and fixture pricing.", "",
        "| Policy | Requested | Completed | Calls | Known USD | Fully priced |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results["results"].items():
        row = result["metrics"]
        lines.append(f"| {name} | {row['requests']} | {row['completed']} | {row['provider_invocations']} | "
                     f"{row['known_subtotal_usd']} | {row['fully_accounted_requests']} |")
    lines.extend(["", "Faults, controls, timing and per-attempt financial evidence are in run.json."])
    (destination / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    print(destination.resolve())


if __name__ == "__main__":
    main()
