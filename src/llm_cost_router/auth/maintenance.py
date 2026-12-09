"""Trusted local audit retention and encryption dependency inspection."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from llm_cost_router.auth.audit import Event, RetentionPolicy, SecurityAudit, append, retain
from llm_cost_router.auth.secrets import EncryptionSettings, Purpose, check_retained
from llm_cost_router.database.session import get_db_session, get_session_factory
from llm_cost_router.settings import Settings, get_settings


def review_keyring(audit: SecurityAudit, cfg: Settings, purpose: Purpose, proposed: Path) -> dict[str, object]:
    """Use on a quiesced deployment before removing any decrypt-only key."""
    field = "replay_keyring_file" if purpose == "replay" else "background_keyring_file"
    candidate = cfg.model_copy(update={field: proposed})
    try:
        ciphers = EncryptionSettings.load(candidate)
        cipher = ciphers.replay if purpose == "replay" else ciphers.worker
        if cipher is None:
            raise ValueError("Encryption authority is unavailable.")
        with get_db_session(audit.sessions) as session:
            dependencies = check_retained(session, purpose, cipher)
            append(session, Event.KEY_READINESS, "completed", kind="operator")
    except (ValueError, SQLAlchemyError):
        audit.observe(Event.KEY_RETIREMENT_DENIED, "denied", kind="operator")
        raise ValueError("The proposed keys cannot preserve retained encrypted records.") from None
    return {"purpose": purpose, "active": cipher.active, "readable_ids": cipher.key_ids, "retained": dependencies}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="operation", required=True)
    retention = actions.add_parser("retain")
    retention.add_argument("--policy", required=True, type=Path)
    retention.add_argument("--before", required=True, type=datetime.fromisoformat)
    retention.add_argument("--execute", action="store_true")
    keyring = actions.add_parser("check-keyring")
    keyring.add_argument("--purpose", required=True, choices=("replay", "worker"))
    keyring.add_argument("--proposed", required=True, type=Path)
    args = parser.parse_args()
    try:
        cfg = get_settings()
        if cfg.tenant_mode != "authenticated" or not cfg.security_audit_enabled:
            raise ValueError
        audit = SecurityAudit(get_session_factory())
        if args.operation == "retain":
            with args.policy.open("rb") as handle:
                raw = handle.read(8193)
            if len(raw) > 8192:
                raise ValueError
            policy = RetentionPolicy.model_validate_json(raw)
            result = asdict(retain(audit, policy, args.before, execute=args.execute))
        else:
            result = review_keyring(audit, cfg, args.purpose, args.proposed)
    except (ValueError, OSError, SQLAlchemyError):
        parser.exit(1, "Security maintenance could not be completed.\n")
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
