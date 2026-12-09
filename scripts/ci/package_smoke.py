"""Inspect the installed wheel and independently resolve the deployed schema and model."""

from importlib.metadata import files, version
from pathlib import Path
import re

from alembic.script import ScriptDirectory

from llm_cost_router.api.app import create_app
from llm_cost_router.classifier.supervised import load_trusted_bundle
from llm_cost_router.deployment import _alembic
from llm_cost_router.settings import get_settings
from llm_cost_router.workers.celery_app import QUEUE

HEAD = "013_security_audit_and_retention"


def main() -> None:
    inventory = files("llm-cost-autopilot")
    assert inventory is not None
    forbidden = re.compile(r"(^|/)(\.env[^/]*|reports|tests|secrets)(/|$)|\.(db|sqlite3?|pem|key)$")
    assert not any(forbidden.search(entry.as_posix()) for entry in inventory)
    assert any(HEAD in entry.name for entry in inventory)
    cfg = get_settings()
    assert ScriptDirectory.from_config(_alembic(cfg)).get_heads() == [HEAD]
    load_trusted_bundle(Path(cfg.project_root) / "data/classifier/models", "b09-v1")
    assert create_app() and QUEUE == "llm-cost-verification"
    assert version("opentelemetry-api") == version("opentelemetry-sdk") == version("opentelemetry-proto")
    print("Installed package, migration chain, B09 bundle, API and Celery imports verified.")


if __name__ == "__main__":
    main()
