"""Gate production npm advisories and distinguish registry failures."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frontend", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    command = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    start = monotonic()
    result = {"status": "scanner-error", "npm_exit": None, "advisories": {}, "seconds": 0.0}
    status = 2
    try:
        run = subprocess.run([command, "audit", "--omit=dev", "--package-lock-only", "--audit-level=high", "--json"],
                             cwd=args.frontend, capture_output=True, timeout=90)
        result["npm_exit"] = run.returncode
        report = json.loads(run.stdout)
        counts = report["metadata"]["vulnerabilities"]
        result["advisories"] = counts
        if run.returncode in (0, 1) and not report.get("error"):
            high = counts["high"] + counts["critical"]
            if high:
                result["status"], status = "findings", 1
            elif run.returncode == 0:
                result["status"], status = "passed", 0
            result["packages"] = {name: item["severity"] for name, item in report.get("vulnerabilities", {}).items()}
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        pass
    result["seconds"] = round(monotonic() - start, 3)
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    raise SystemExit(status)


if __name__ == "__main__":
    main()
