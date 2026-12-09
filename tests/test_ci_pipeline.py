"""Focused regression tests for build gates and the isolated provider fixture."""

import io
import json
from pathlib import Path
import tarfile
from unittest.mock import Mock

from cryptography.fernet import Fernet
import httpx
from pydantic import SecretStr
import pytest
import yaml

from llm_cost_router import deployment
from llm_cost_router.auth.runtime import TenantRuntime
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.settings import Settings
from scripts.ci import live_fixture
from scripts.ci.check import junit
from scripts.ci.gate import REQUIRED, failures
from scripts.ci.image_scan import inspect_archive


@pytest.mark.parametrize(("gate", "job", "status"), [
    ("ci", "backend", "failure"),
    ("ci", "frontend", "failure"),
    ("ci", "workflows", "skipped"),
    ("integration", "containers", "failure"),
    ("integration", "containers", "skipped"),
    ("integration", "protected", "cancelled"),
    ("release", "identity", "skipped"),
    ("release", "verification", None),
])
def test_required_gate_fails_closed(gate, job, status):
    values = dict.fromkeys(REQUIRED[gate], "success")
    assert failures(gate, {**values, "optional-diagnostic": "failure"}) == {}
    if status is None:
        values.pop(job)
    else:
        values[job] = status
    assert failures(gate, values) == {job: status or "missing"}


@pytest.mark.parametrize("gate", tuple(REQUIRED))
def test_workflow_dependencies_match_gate(gate):
    file = Path(".github/workflows") / f"{gate}.yml"
    manifest = yaml.load(file.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(manifest["jobs"]["acceptance"]["needs"]) == REQUIRED[gate]
    assert manifest["permissions"] == {"contents": "read"}
    assert "pull_request_target" not in manifest["on"]


def test_production_compose_defaults_satisfy_tenant_startup_invariants(tmp_path, monkeypatch):
    from llm_cost_router.api.schemas import CompletionRequest
    from llm_cost_router.classifier.analysis import analyze_request
    from scripts.ci.stack import MATH_PROMPT, prepare

    task = analyze_request(CompletionRequest(prompt=MATH_PROMPT)).task
    assert task.primary == "mathematics" and not task.ambiguous
    prepare(tmp_path)
    compose = yaml.safe_load(Path("docker-compose.prod.yml").read_text(encoding="utf-8"))
    configuration = compose["services"]["api"]["environment"]
    env = {key.lower(): value for key, value in configuration.items()
           if key in {"ENVIRONMENT", "DEBUG", "POSTGRES_USER", "PROVIDER_LEDGER_ENABLED", "SECURITY_AUDIT_ENABLED",
                      "TENANT_MODE", "BUDGET_MODE", "REQUEST_IDEMPOTENCY_MODE", "BACKGROUND_JOB_MODE",
                      "JOB_IDEMPOTENCY_MODE", "RELIABILITY_MODE", "VERIFICATION_MODE"}}
    cfg = Settings(_env_file=None, **env, rate_limit_policy_file=tmp_path / "policy/rate-limit.json",
                   replay_keyring_file=tmp_path / "secrets/replay_keyring",
                   background_keyring_file=tmp_path / "secrets/background_keyring",
                   request_idempotency_key=SecretStr(Fernet.generate_key().decode()),
                   postgres_password=SecretStr("fixture-db"), redis_password=SecretStr("fixture-redis"))
    # Preserve B23 mounted-field provenance without requiring Docker bind mounts.
    runtime_cfg = cfg.model_copy(update={"secret_mount": Path("/run/secrets")})
    runtime_cfg.model_fields_set.difference_update({"postgres_password", "redis_password", "request_idempotency_key"})
    monkeypatch.setattr(deployment, "TelemetryConfig", Mock())
    deployment._validate(runtime_cfg, runtime=True)
    assert TenantRuntime(Mock(), runtime_cfg, None).encryption.replay is not None
    with pytest.raises(ValueError, match="Required tenant"):
        deployment._validate(runtime_cfg.model_copy(update={"request_idempotency_mode": "isolated"}), runtime=True)


async def _request(adapter, stream):
    req = ProviderRequest(model="gpt-4o-mini", prompt="Rewrite: fixture.")
    if stream:
        return [event async for event in adapter.stream(req)]
    return await adapter.complete(req)


@pytest.mark.asyncio
async def test_fixture_adapter_delivers_json_and_stream_without_network(monkeypatch):
    counter = Mock()
    monkeypatch.setattr(live_fixture, "get_redis_client", lambda: counter)
    async with live_fixture.FixtureOpenAI() as adapter:
        response = await _request(adapter, False)
        events = await _request(adapter, True)
    assert response.content == live_fixture.ANSWER
    assert "".join(event.delta for event in events if event.delta) == live_fixture.ANSWER
    assert counter.hincrby.call_count == 2
    assert counter.hincrby.call_args.args == (live_fixture.COUNTS, "original", 1)


@pytest.mark.asyncio
async def test_fixture_transport_rejects_external_destination(monkeypatch):
    counter = Mock()
    monkeypatch.setattr(live_fixture, "get_redis_client", lambda: counter)
    with pytest.raises(RuntimeError, match="destination"):
        await live_fixture.transport(httpx.Request("POST", "https://external.invalid/v1/chat/completions"))
    counter.hincrby.assert_not_called()


def add(container, name, value):
    entry = tarfile.TarInfo(name)
    entry.size = len(value)
    container.addfile(entry, io.BytesIO(value))


@pytest.mark.parametrize("leak", [False, True])
def test_image_secret_scan_includes_compressed_layer_bytes(tmp_path, leak):
    marker = b"b27-ci-canary-" + b"x" * 64
    nested = io.BytesIO()
    with tarfile.open(fileobj=nested, mode="w:gz") as layer:
        add(layer, "opt/file.txt", b"a" * 65520 + marker if leak else b"clean")
    archive = tmp_path / "image.tar"
    with tarfile.open(archive, "w") as outer:
        add(outer, "manifest.json", json.dumps([{"Layers": ["blob"]}]).encode())
        add(outer, "blob", nested.getvalue())
    if leak:
        with pytest.raises(ValueError, match="secret signature"):
            inspect_archive(archive, marker)
    else:
        assert inspect_archive(archive, marker) == (1, 1)


def test_safe_junit_preserves_status_and_drops_diagnostics(tmp_path):
    raw = tmp_path / "private.xml"
    summary = tmp_path / "summary.xml"
    raw.write_text('<testsuite tests="1"><testcase name="fixture"><failure message="Private diagnostic">'
                   'private prompt</failure><system-out>secret fixture output</system-out></testcase></testsuite>')
    junit(raw, summary)
    result = summary.read_text()
    assert "<failure" in result and "fixture" in result
    assert "private prompt" not in result and "secret fixture output" not in result
