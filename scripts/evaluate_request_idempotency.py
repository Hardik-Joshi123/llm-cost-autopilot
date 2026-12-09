"""Replay the request idempotency experiment offline."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.request_idempotency import experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/reliability/b17-request-idempotency")
    destination = parser.parse_args().output_dir
    data = asyncio.run(experiment(ROOT))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "run.json").write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    summary = json.dumps(data["metrics"], indent=2, default=str)
    (destination / "summary.md").write_text("# B17 offline experiment\n\n```json\n" + summary + "\n```\n", encoding="utf8")
    print(summary)
    print(destination.resolve())


if __name__ == "__main__":
    main()
