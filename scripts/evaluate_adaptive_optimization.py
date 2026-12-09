"""Execute and checksum one bounded synthetic B21 workload."""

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

from llm_cost_router.benchmarking import adaptive_optimization as workload  # noqa: E402


def encode(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return asdict(value)
    return str(value)


async def run(name):
    async with asyncio.timeout(120):
        return await getattr(workload, name)(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=workload.MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = asyncio.run(run(args.mode))
    sources = [Path(__file__).resolve(), *sorted((ROOT / "src/llm_cost_router/learning").glob("*.py")),
               *(ROOT / "src/llm_cost_router" / name for name in (
                   "benchmarking/adaptive_optimization.py", "api/routes.py", "api/app.py", "router/ranking.py",
                   "database/adaptive_models.py", "database/migrations/versions/011_adaptive_policy_versions.py",
               ))]
    manifest = {"batch": "B21", "mode": args.mode, "provenance": "synthetic", "backend": "disposable SQLite and mocked SDKs",
                "sources": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in sources},
                "reproduce": f"python -B scripts/evaluate_adaptive_optimization.py {args.mode} --output-dir <fresh-directory>",
                "limitations": ["Synthetic historical outcomes and held-out labels", "No live or causal effectiveness claim"]}
    payload = (json.dumps({"manifest": manifest, "arithmetic": workload.arithmetic(), **data}, default=encode,
                          indent=2, allow_nan=False) + "\n").encode("utf8")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    digest = sha256(payload).hexdigest()
    (out / "run.json").write_bytes(payload)
    (out / "SHA256SUMS").write_text(f"{digest}  run.json\n", encoding="utf8")
    (out / "summary.md").write_text(f"# B21 {args.mode}\n\nSynthetic workload. SHA-256 `{digest}`.\n\n"
        f"~~~json\n{json.dumps(data['metrics'], default=encode, indent=2)}\n~~~\n", encoding="utf8")
    print(out.resolve(), digest)


if __name__ == "__main__":
    main()
