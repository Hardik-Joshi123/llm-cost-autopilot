"""Run bounded commands and retain only controlled diagnostic evidence."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import monotonic
import xml.etree.ElementTree as ET


SECRET = re.compile(
    rb"llm22_[0-9a-f]{32}_[A-Za-z0-9_-]{43}|(?:sk-proj-|sk-ant-api[0-9]+-|AIza)[A-Za-z0-9_-]{30,}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----\r?\n[A-Za-z0-9+/=]{48,}"
)
SUMMARY = re.compile(r"\b(\d+)\s+(passed|failed|skipped|deselected|error|errors|flaky)\b")
PROVIDER_ENV = frozenset({"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                          "OPENAI_BASE_URL", "B24_ARTIFACT_DIR", "B24_FIXTURE_PATH"})


def environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in PROVIDER_ENV and not key.upper().startswith("VITE_")}
    env.update(dict.fromkeys(("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTHONDONTWRITEBYTECODE",
                              "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"))
    return env


def scan(path: Path, canary: bytes = b"") -> int:
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Expected evidence or bundle files are missing.")
    for file in files:
        data = file.read_bytes()
        if SECRET.search(data) or (canary and canary in data) or (path.name == "dist" and b"/__fixture/" in data):
            raise ValueError("A secret or private fixture signature matched the output.")
    return len(files)


def junit(source: Path, destination: Path) -> None:
    tree = ET.parse(source)
    for suite in tree.iter("testsuite"):
        suite.attrib.pop("hostname", None)
        suite.attrib.pop("timestamp", None)
    for node in tree.iter("testcase"):
        for child in list(node):
            if child.tag in {"failure", "error", "skipped"}:
                child.attrib.clear()
                child.text = None
            else:
                node.remove(child)
    for container in tree.iter():
        for child in list(container):
            if child.tag in {"system-out", "system-err", "properties"}:
                container.remove(child)
        for key, value in container.attrib.items():
            if SECRET.search(value.encode()):
                container.attrib[key] = "[redacted]"
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--optional", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="Retain scrubbed output for source analysis only.")
    parser.add_argument("--junit", action="store_true")
    try:
        separator = sys.argv.index("--")
    except ValueError:
        parser.error("Supply the command after --.")
    args = parser.parse_args(sys.argv[1:separator])
    command = sys.argv[separator + 1:]
    if not command:
        parser.error("A command is required.")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix="autopilot-check-") as directory:
        raw = Path(directory) / "junit.xml"
        if args.junit:
            command.extend((f"--junitxml={raw}", "-o", "junit_logging=no"))
        try:
            process = subprocess.run(command, env=environment(), capture_output=True, timeout=args.timeout, check=False)
            code, output = process.returncode, process.stdout + process.stderr
        except subprocess.TimeoutExpired:
            code, output = 124, b""
        if raw.exists():
            junit(raw, args.artifacts / f"{args.name}.xml")
    counts = {label: int(number) for number, label in SUMMARY.findall(output.decode("utf-8", errors="replace"))}
    if args.diagnostic:
        scrubbed = SECRET.sub(b"[redacted]", output)
        (args.artifacts / f"{args.name}.txt").write_bytes(scrubbed[:262144])
    result = {"check": args.name, "exit": code, "seconds": round(monotonic() - start, 3),
              "counts": counts, "optional": args.optional}
    summary = json.dumps(result, indent=2) + "\n"
    (args.artifacts / f"{args.name}.json").write_text(summary, encoding="utf-8")
    print(json.dumps(result))
    if code and not args.optional:
        sys.exit(code)


if __name__ == "__main__":
    main()
