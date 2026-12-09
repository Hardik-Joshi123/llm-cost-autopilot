"""Run the B16 controlled provider fallback experiment."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking.fallback import experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/reliability/b16-fallback")
    path = parser.parse_args().output_dir
    data = asyncio.run(experiment(ROOT))
    path.mkdir(parents=True, exist_ok=False)
    (path / "run.json").write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    metrics = data.get("metrics") or {k: v["metrics"] for k, v in data["results"].items()}
    summary = "# Controlled provider fallback\n\nSynthetic cases executed with disposable accounting.\n\n```json\n"
    (path / "summary.md").write_text(summary + json.dumps(metrics, indent=2, default=str) + "\n```\n", encoding="utf8")
    print(json.dumps(metrics, default=str))
    print(path.resolve())


if __name__ == "__main__":
    main()
