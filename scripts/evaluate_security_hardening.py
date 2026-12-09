"""Run a bounded B23 security workload and write checksummed evidence."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking import security_hardening as workload  # noqa: E402


async def run(mode: str):
    async with asyncio.timeout(120):
        return await getattr(workload, mode.replace("-", "_"))(ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=workload.MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = asyncio.run(run(args.mode))
    source = ROOT / "src/llm_cost_router"
    files = [Path(__file__), *sorted((source / "auth").glob("*.py")), source / "benchmarking/security_hardening.py",
             source / "api/authentication.py", source / "workers/runtime.py", source / "database/security_models.py"]
    manifest = {
        "mode":args.mode,"environment":"disposable SQLite, Redis protocol simulation and mocked SDKs",
        "deadline_seconds":120,"command":f"python -B scripts/evaluate_security_hardening.py {args.mode} --output-dir <fresh-directory>",
        "sources":{f.resolve().relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest() for f in files},
    }
    payload = (json.dumps({"manifest":manifest, **data},default=str,indent=2,allow_nan=False)+"\n").encode()
    if re.search(rb"llm22_[a-f0-9]{32}_[A-Za-z0-9_-]{43}", payload):
        raise ValueError("Credential material in generated evidence.")
    output = args.output_dir
    output.mkdir(parents=True,exist_ok=False)
    summary = sha256(payload).hexdigest()
    (output/"run.json").write_bytes(payload)
    (output/"SHA256SUMS").write_text(f"{summary}  run.json\n",encoding="utf8")
    (output/"summary.md").write_text(
        f"# B23 {args.mode}\n\nDisposable SQLite and synthetic inputs. SHA-256 `{summary}`.\n\n"
        f"~~~json\n{json.dumps(data['metrics'],default=str,indent=2)}\n~~~\n",encoding="utf8",
    )
    print(output.resolve(),summary)


if __name__ == "__main__":
    main()
