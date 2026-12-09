"""Run one disposable B20 experiment and export checksummed offline evidence."""

import argparse
import asyncio
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking import adaptive_foundation as workload  # noqa: E402


def encode(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return asdict(value)
    return str(value)


async def run(mode):
    async with asyncio.timeout(120):
        return await getattr(workload, mode.replace("-", "_"))(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=workload.MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(run(args.mode))
    sources = [ROOT / "src/llm_cost_router/benchmarking/adaptive_foundation.py", Path(__file__).resolve()]
    manifest = {
        "batch": "B20", "mode": args.mode, "provenance": "synthetic", "source": report["source"],
        "backend": "disposable SQLite or in-memory ranking",
        "sources": {str(file.relative_to(ROOT)).replace("\\", "/"): sha256(file.read_bytes()).hexdigest() for file in sources},
        "limitations": ["SDK calls are scripted", "Local timings are descriptive", "No production or causal estimates"],
        "reproduce": f"python -B scripts/evaluate_adaptive_foundation.py {args.mode} --output-dir <fresh-directory>",
    }
    payload = json.dumps({"manifest": manifest, **report}, default=encode, indent=2, allow_nan=False) + "\n"
    checksum = sha256(payload.encode("utf8")).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "run.json").write_bytes(payload.encode("utf8"))
    (args.output_dir / "SHA256SUMS").write_text(f"{checksum}  run.json\n", encoding="utf8")
    print(args.output_dir.resolve(), checksum)


if __name__ == "__main__":
    main()
