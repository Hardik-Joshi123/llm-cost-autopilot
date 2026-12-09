"""Rerun the accepted workload manifest and compare B26's stable evidence fields."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import monotonic

from scripts.ci.check import environment, scan

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "benchmarks/reference/b26-protected"
ORIGINAL_LOCATION = Path("reports/deployment/b26-protected")
UUID = re.compile(r"^[a-fA-F0-9]{8}-[a-fA-F0-9-]{27}$")
VARIABLE = re.compile(r"(^|_)(latency|latencies|timing|timings|overhead|deadline|ms|seconds|throughput|duration|at|elapsed|hash|sha256|ids?|fingerprint|identity|example)(_|$)")
GROUPS = ("metrics", "comparison", "comparisons", "arithmetic_example", "worked_arithmetic", "matched_cost",
          "aggregate", "expectations", "expectations_by_kind", "case_coverage")
CASE_FIELDS = frozenset(("case", "status", "http_status", "code", "calls", "invocations", "upstream_calls", "sdk_calls",
                         "replay", "purpose", "outcome", "known_usd", "complete_usd", "correct", "delivered",
                         "scenario", "policy", "model"))
EXPERIMENTS = ("tracing", "metrics", "cardinality", "privacy", "exporter-failure", "history-profiling", "overhead", "dashboards")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def accepted_path(original: str) -> Path:
    """Resolve unchanged historical manifest paths inside the published reference tree."""
    relative = Path(original).relative_to(ORIGINAL_LOCATION)
    path = (BASELINE / relative).resolve()
    if not path.is_relative_to(BASELINE):
        raise ValueError("Protected baseline path escaped its directory.")
    return path


def prune(value):
    if isinstance(value, dict):
        return {key: prune(item) for key, item in value.items()
                if key != "latest_dispatch" and not VARIABLE.search(key) and not UUID.fullmatch(key)}
    if isinstance(value, list):
        return [prune(item) for item in value]
    return "<generated-id>" if isinstance(value, str) and UUID.fullmatch(value) else value


def selected(data: dict) -> dict:
    groups = {key: prune(data[key]) for key in GROUPS if key in data}
    for key in ("runs", "results"):
        if isinstance(data.get(key), dict):
            nested = {label: selected(item) for label, item in data[key].items() if isinstance(item, dict)}
            if any(nested.values()):
                groups[key] = nested
    for key in ("cases", "samples", "results"):
        if isinstance(data.get(key), list):
            cases = [{field: prune(value) for field, value in item.items() if field in CASE_FIELDS}
                     for item in data[key] if isinstance(item, dict)]
            if any(cases):
                groups[key] = sorted(cases, key=lambda record: json.dumps(record, sort_keys=True))
    return groups


def primary(directory: Path) -> Path:
    for filename in ("run.json", "summary.json"):
        paths = sorted(directory.rglob(filename))
        if len(paths) == 1:
            return paths[0]
    raise ValueError("Protected workload output is missing or ambiguous.")


def execute(args: list[str], target: Path | None) -> dict:
    started = monotonic()
    try:
        code = subprocess.run([sys.executable, *args[1:]], cwd=ROOT, env=environment(),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=200).returncode
    except subprocess.TimeoutExpired:
        code = 124
    files = {}
    if target and target.is_dir():
        scan(target)
        files = {p.relative_to(target).as_posix(): digest(p) for p in sorted(target.rglob("*")) if p.is_file()}
    row = {"command": shlex.join(args), "exit": code, "seconds": round(monotonic() - started, 3), "files": files}
    print(f"{Path(args[2]).name}: exit {code}", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    originals = json.loads((BASELINE / "manifest.json").read_bytes())
    if len(originals) != 41:
        raise ValueError("The protected manifest is incomplete.")
    for original in originals:
        for relative, expected in original["files"].items():
            if digest(accepted_path(relative)) != expected:
                raise ValueError("An accepted baseline artifact differs from its recorded hash.")
    if args.validate_only:
        print(f"Validated {len(originals)} commands and {sum(len(row['files']) for row in originals)} artifact hashes.")
        return
    if args.output is None:
        parser.error("Supply a fresh output directory.")
    output = args.output.resolve()
    if output.is_relative_to(BASELINE) or output.exists():
        parser.error("Select a fresh output directory.")
    output.mkdir(parents=True)
    rows = []
    reference = None
    for original in originals:
        argv = shlex.split(original["command"])
        source = (ROOT / argv[2]).resolve()
        if argv[:2] != ["python", "-B"] or not source.is_relative_to(ROOT / "scripts"):
            raise ValueError("Invalid protected command.")
        prior = target = None
        if "--output-dir" in argv:
            index = argv.index("--output-dir") + 1
            prior = accepted_path(argv[index])
            target = output / prior.name
            argv[index] = target.as_posix()
        if "--reference-run" in argv:
            if reference is None:
                raise ValueError("The current B07 reference run is unavailable.")
            argv[argv.index("--reference-run") + 1] = reference.as_posix()
        row = execute(argv, target)
        row["comparison"] = "validator exit only"
        if target is not None and prior is not None:
            if row["exit"]:
                row["comparison"] = "failed"
            else:
                old, current = primary(prior), primary(target)
                previous = selected(json.loads(old.read_bytes()))
                row["comparison"] = "matched" if previous and previous == selected(json.loads(current.read_bytes())) else "different"
                row["baseline_sha256"], row["current_sha256"] = digest(old), digest(current)
                if source.name == "baseline_test.py":
                    reference = current
        rows.append(row)
        (output / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    observed = []
    for name in EXPERIMENTS:
        path = output / "observability" / name
        observed.append(execute(["python", "-B", "scripts/evaluate_observability.py", name, "--output-dir", path.as_posix()], path))
        (output / "observability.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    if any(row["exit"] or row["comparison"] not in {"matched", "validator exit only"} for row in rows) or any(row["exit"] for row in observed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
