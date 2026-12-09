"""Evaluate actual GitHub job results for the pull-request and release gates."""

import argparse
import json
import os


REQUIRED = {
    "ci": frozenset({"backend", "frontend", "workflows"}),
    "integration": frozenset({"quality", "containers", "protected"}),
    "release": frozenset({"identity", "verification"}),
}


def failures(gate: str, results: dict[str, str]) -> dict[str, str]:
    return {name: results.get(name, "missing") for name in sorted(REQUIRED[gate]) if results.get(name) != "success"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=sorted(REQUIRED))
    args = parser.parse_args()
    needs = json.loads(os.environ["CI_JOB_RESULTS"])
    blocked = failures(args.gate, {name: result["result"] for name, result in needs.items()})
    if blocked:
        print(f"Required jobs: {json.dumps(blocked, sort_keys=True)}")
        raise SystemExit(1)
    print("Every required job succeeded.")


if __name__ == "__main__":
    main()
