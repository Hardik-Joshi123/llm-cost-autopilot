"""Security hardening checkpoints on disposable infrastructure."""

from datetime import UTC, datetime
from pathlib import Path

from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import inspect, select
from unittest.mock import patch

from llm_cost_router.api import app as gateway
from llm_cost_router.auth.audit import Event, RetentionPolicy, append
from llm_cost_router.auth.secrets import EncryptionSettings, Keyring, PayloadEncryption
from llm_cost_router.benchmarking import security_hardening as b23
from llm_cost_router.benchmarking import security_isolation as fixture
from llm_cost_router.core.exceptions import ConfigurationError
from llm_cost_router.database.security_models import SecurityEvent
from llm_cost_router.settings import Settings
from test_ledger_migrations import migrate

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode",b23.MODES)
async def test_b23_executed_workload(mode):
    result = await getattr(b23,mode.replace("-","_"))(ROOT)
    assert result["metrics"]


@pytest.mark.parametrize("change",[
    {"ttl_seconds":1}, {"inference_cost":51}, {"revision":0}, {"namespace":"untrusted:scope"},
    {"quotas":[{"dimension":"ingress","per_minute":"NaN","burst":1}]},
])
def test_rate_policy_rejects_invalid_configuration(change):
    raw = b23.policy().model_dump(mode="json")
    raw.update(change)
    import json
    with pytest.raises(ValidationError):
        b23.RatePolicy.model_validate_json(json.dumps(raw))


def test_secret_source_precedence_and_masking(tmp_path,monkeypatch):
    value = "fixture valid password  "
    (tmp_path/"postgres_password").write_bytes((value+"\r\n").encode())
    monkeypatch.delenv("POSTGRES_PASSWORD",raising=False)
    cfg = Settings(_env_file=None,secret_mount=tmp_path)
    assert cfg.get_secret_value("postgres_password") == value
    assert value not in repr(cfg) and value not in cfg.model_dump_json()
    monkeypatch.setenv("POSTGRES_PASSWORD","explicit source")
    chosen = Settings(_env_file=None,secret_mount=tmp_path)
    assert chosen.get_secret_value("postgres_password") == "explicit source"
    assert Settings(_env_file=None,secret_mount=tmp_path,postgres_password="").get_secret_value("postgres_password") == ""


def test_invalid_active_key_and_cross_purpose_reuse():
    same = Fernet.generate_key().decode()
    with pytest.raises(ValidationError) as exc:
        Keyring(purpose="replay",active="second",keys={"first":SecretStr(same)})
    assert same not in str(exc.value)
    cfg = Settings(_env_file=None,request_idempotency_key=same,background_payload_key=same)
    with pytest.raises(ValueError,match="distinct keys"):
        EncryptionSettings.load(cfg)


def test_internal_envelope_authenticates_key_identity():
    old = SecretStr(Fernet.generate_key().decode())
    new = SecretStr(Fernet.generate_key().decode())
    original = PayloadEncryption("worker",legacy=None,ring=Keyring(purpose="worker",active="first",keys={"first":old}))
    rotated = PayloadEncryption("worker",legacy=None,
        ring=Keyring(purpose="worker",active="second",keys={"first":old,"second":new}))
    sealed = original.encrypt(b"private data")
    assert rotated.decrypt(sealed) == b"private data"
    assert rotated.encrypt(b"private data").startswith(b"b23:worker:second:")
    from cryptography.fernet import InvalidToken
    with pytest.raises(InvalidToken):
        rotated.decrypt(sealed.replace(b":first:",b":second:",1))


def test_audit_migration_preserves_populated_history(ledger):
    revision = "012_identity_rbac_tenants"
    with ledger.sessions() as sql:
        engine = sql.get_bind()
    migrate(engine,revision,downgrade=True)
    assert "security_audit_events" not in inspect(engine).get_table_names()
    migrate(engine,"head")
    with ledger.sessions.begin() as sql:
        identity = append(sql,Event.AUTH_DENIED,"denied")
    with pytest.raises(RuntimeError,match="preserve security audit"):
        migrate(engine,revision,downgrade=True)
    with ledger.sessions() as sql:
        assert sql.scalar(select(SecurityEvent.id)) == identity


def test_retention_rejects_mutation_history():
    with pytest.raises(ValidationError):
        RetentionPolicy(name="fixture",days=30,batch=100,events=(Event.BUDGET_REVISED,))
    assert datetime.now(UTC).utcoffset() is not None


@pytest.mark.asyncio
async def test_production_requires_b23_controls_before_opening_database(monkeypatch):
    cfg = Settings(_env_file=None,environment="production",tenant_mode="authenticated",postgres_password="synthetic")
    monkeypatch.setattr(gateway.settings,"get_settings",lambda:cfg)
    app = gateway.create_app()
    with pytest.raises(ConfigurationError,match="shared ingress quota"):
        async with app.router.lifespan_context(app):
            pytest.fail("Required security controls were bypassed.")
    assert app.state.tenant_required


@pytest.mark.asyncio
async def test_replay_audit_failure_keeps_existing_charge_and_replay():
    async with b23.environment(ROOT) as (app, _, tenant):
        project = fixture.provision(tenant,"Projection")
        original,_ = await fixture.exchange(app,project.key,tag="bill",idempotency="audit-projection")
        assert original["status"]==200 and original["calls"]==1
        before = fixture.counts(tenant)
        known = fixture.operator(tenant,project).usage().known_usd
        from sqlalchemy.exc import OperationalError
        with patch("llm_cost_router.auth.audit.append",side_effect=OperationalError(None,None,RuntimeError("fixture outage"))):
            replay,_ = await fixture.exchange(app,project.key,tag="projection-outage",idempotency="audit-projection")
        assert replay["status"]==200 and not replay["calls"] and replay["replay"]
        assert before == fixture.counts(tenant) and fixture.operator(tenant,project).usage().known_usd == known
