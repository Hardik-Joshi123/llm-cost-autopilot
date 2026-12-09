"""Operator-only reconciliation of an explicitly selected ledger request or local evidence file."""

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from llm_cost_router.cost.ledger import ProviderCallLedger  # noqa: E402
from llm_cost_router.cost.reconciliation import apply_correction, evidence_input, inspect_request, preview  # noqa: E402
from llm_cost_router.database.session import dispose_engine, get_session_factory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("accounting_id", type=UUID)
    inspect.add_argument("--stale-seconds", type=int, required=True)
    review = commands.add_parser("preview")
    review.add_argument("evidence", type=Path)
    apply = commands.add_parser("apply")
    apply.add_argument("evidence", type=Path)
    apply.add_argument("--approve", required=True, help="Trusted operator's non-secret audit label")
    args = parser.parse_args()

    try:
        ledger = ProviderCallLedger(get_session_factory())
        if args.command == "inspect":
            findings = inspect_request(ledger, args.accounting_id, now=datetime.now(UTC),
                                       stale_after=timedelta(seconds=args.stale_seconds))
            print(json.dumps([item.model_dump(mode="json") for item in findings], indent=2))
        else:
            with args.evidence.open("rb") as handle:
                contents = handle.read(65537)
            if len(contents) > 65536:
                raise ValueError("Evidence file exceeds the size limit.")
            evidence = evidence_input.validate_json(contents)
            if args.command == "preview":
                print(preview(ledger, evidence).model_dump_json(indent=2))
            else:
                print(json.dumps({"correction_id": str(apply_correction(ledger, evidence, approved_by=args.approve))}))
        return 0
    except (SQLAlchemyError, OSError, ArithmeticError, ValueError):
        print("Reconciliation could not process the requested operation.", file=sys.stderr)
        return 2
    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
