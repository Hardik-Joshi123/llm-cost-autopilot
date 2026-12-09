"""Run the B16 durable verification without a live broker experiment."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.background_jobs import experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/jobs/b16")
    path = parser.parse_args().output_dir
    data = asyncio.run(experiment(ROOT))
    path.mkdir(parents=True, exist_ok=False)
    (path / "run.json").write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    metrics = data.get("metrics") or {k: v["metrics"] for k, v in data["results"].items()}
    summary = "# Durable verification without a live broker\n\nSynthetic cases executed with disposable accounting.\n\n```json\n"
    (path / "summary.md").write_text(summary + json.dumps(metrics, indent=2, default=str) + "\n```\n", encoding="utf8")
    print(json.dumps(metrics, default=str))
    print(path.resolve())


if __name__ == "__main__":
    main()
