"""Execute one bounded B22 security workload in a disposable SQLite gateway."""

import argparse
import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_cost_router.benchmarking import security_isolation as workload  # noqa: E402


async def run(mode: str):
    async with asyncio.timeout(120):
        return await getattr(workload, mode.replace("-", "_"))(ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=workload.MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = asyncio.run(run(args.mode))
    package = ROOT / "src/llm_cost_router"
    files = [Path(__file__).resolve(), *sorted((package / "auth").glob("*.py"))]
    files.extend(package / name for name in (
        "benchmarking/security_isolation.py", "api/authentication.py", "api/routes.py", "api/tenant_routes.py",
        "database/identity_models.py", "database/migrations/versions/012_identity_rbac_tenants.py",
    ))
    manifest = {
        "batch": "B22", "mode": args.mode, "provenance": "synthetic",
        "backend": "disposable SQLite and mocked provider SDKs; in-process worker services",
        "deadline_seconds": 120, "verifier": "SHA-256 v1 with random 256-bit secret; no authorization cache",
        "reproduce": f"python -B scripts/evaluate_security.py {args.mode} --output-dir <fresh-directory>",
        "sources": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files},
    }
    # Only synthetic output markers and selected status/ownership fields are recorded.
    payload = (json.dumps({"manifest":manifest, **data},default=str,indent=2,allow_nan=False) + "\n").encode()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    digest = sha256(payload).hexdigest()
    (out / "run.json").write_bytes(payload)
    (out / "SHA256SUMS").write_text(f"{digest}  run.json\n", encoding="utf8")
    (out / "summary.md").write_text(
        f"# B22 {args.mode}\n\nDisposable SQLite and mocked SDKs. SHA-256 `{digest}`.\n\n"
        f"~~~json\n{json.dumps(data['metrics'],default=str,indent=2)}\n~~~\n",encoding="utf8"
    )
    print(out.resolve(),digest)


if __name__ == "__main__":
    main()
