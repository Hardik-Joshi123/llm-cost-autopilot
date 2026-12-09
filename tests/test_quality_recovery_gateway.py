import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect

from llm_cost_router import settings
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.core.exceptions import ConfigurationError, ProviderTimeoutError
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.cost.ledger import LedgerConflict
from llm_cost_router.database.quality_audit import append_quality, load_quality
from llm_cost_router.database.routing_decisions import load_decision as load_routing
from llm_cost_router.evaluation.contracts import Versioned
from llm_cost_router.evaluation.thresholds import Requirement, ThresholdPolicy
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.providers.usage import normalize_usage
from llm_cost_router.router.config import RoutingConfig
from llm_cost_router.router.router import Router
from llm_cost_router.verification.policy import LocalBinding
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.verification.selective import VerificationDecision
from test_evaluation_contracts import case
from test_gateway_ledger import setup
from test_judge_evaluation import output
from test_ledger_migrations import migrate
from test_quality_thresholds import condition
from test_routing_decisions import new_decision
from test_selective_verification import override, policy
from test_streaming_gateway import scope, sse

BODY = {"prompt": "A crate contains 12 parts and 3 of them are removed. How many remain?"}
ORIGINAL = "gpt-4o-mini"
ALTERNATIVE = "gpt-4o"


def configure(app, raw=BODY, *, settings_policy=None, judge=False, **overrides):
    record = case(names=("numeric",), reference={"type": "number", "expected": "9"}).model_copy(
        update={"request": CompletionRequest.model_validate(raw)}
    )
    if judge:
        requirements = (condition(judge=True),)
    else:
        requirements = (Requirement(
            id="local-numeric", method=Versioned(id="local-reference"), rubric=Versioned(id=record.rubric.id, version=record.rubric.version),
            metric=Versioned(id="numeric"), comparison="must_pass",
        ),)
    bound = LocalBinding(case=record, threshold=ThresholdPolicy(id="local-policy", requirements=requirements))
    override(app, settings_policy or policy(local_cases=(bound,)))
    app.state.router = Router(RoutingConfig(routing=dict.fromkeys(("tier_1", "tier_2", "tier_3"), ORIGINAL)))
    app.state.recovery_policy = RecoveryPolicy(id="b14-test", candidates=(ALTERNATIVE,), **overrides)


def fake(app, monkeypatch, original, alt, *, unavailable=False, judge=False, fallback=None):
    calls = []

    async def send(upstream):
        if upstream.system_instruction and upstream.system_instruction.startswith("Assess only"):
            calls.append("judge")
            text = upstream.messages[0].content
            return output(scores={"relevance": 5 if '"candidate":"9"' in text else 3}, model=upstream.model)
        if upstream.model == ALTERNATIVE:
            calls.append("alternative")
            if fallback == "timeout":
                raise ProviderTimeoutError("private provider secret")
            reply = output(content=alt, model=upstream.model, outcome="blocked" if fallback == "blocked" else "completed")
            use = None if unavailable else normalize_usage(
                "openai", input_tokens=140, output_tokens=30, raw_usage={"prompt_tokens_details": {"cached_tokens": 0}},
            )
            return reply.model_copy(update={"usage": use})
        calls.append("original")
        return output(content=original, model=upstream.model)

    monkeypatch.setattr(app.state.providers["openai"], "complete", send)
    return calls


@pytest.mark.parametrize(("original", "alternative", "kind", "expected", "text"), [
    ("9", "8", "original_retained", ("original",), "9"),
    ("8", "9", "alternative_selected", ("original", "alternative"), "9"),
    ("8", "7", "original_retained", ("original", "alternative"), "8"),
    ("8", "nonnumeric", "original_retained", ("original", "alternative"), "8"),
    ("unknown", "9", "alternative_selected", ("original", "alternative"), "9"),
])
def test_actual_json_replacement_owns_content_usage_and_financials(monkeypatch, ledger, tmp_path, original, alternative,
                                                                  kind, expected, text):
    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, allow_indeterminate=original == "unknown")
        calls = fake(app, monkeypatch, original, alternative)
        response = client.post("/v1/completions", json=BODY)
        assert client.get("/v1/quality-evaluations").status_code == 404
        assert client.post("/v1/completions", json={**BODY, "model": ALTERNATIVE}).status_code == 422
    assert response.status_code == 200, response.text
    assert response.headers["x-quality-recovery"] == kind and tuple(calls) == expected
    packet = response.json()
    assert packet["output"] == text and packet["model_used"] == (ALTERNATIVE if kind == "alternative_selected" else ORIGINAL)
    assert packet["usage"]["input_tokens"] == (140 if kind == "alternative_selected" else 100)
    parent = UUID(response.headers["x-accounting-id"])
    header, attempts = ledger.snapshot(parent)
    assert [row.purpose for row in attempts] == ["original"] + (["escalation"] if len(calls) == 2 else [])
    assert header.verification == "completed"
    assert aggregate_request(ledger, parent).total == sum((output_price(row) for row in attempts))
    if len(calls) == 2:
        assert attempts[1].predecessor_id == attempts[0].id
        assert packet["financial"]["foreground_token_cost"]["total"] == attempts[0].evidence["total"]
    records = {row.slot: row for row in load_quality(ledger.sessions, parent)}
    assert records["selection"].payload["selected"]["alias"] == packet["model_used"]
    assert records["delivery"].payload["state"] == "json_sent"
    assert records["original_evaluation"].attempt_id == attempts[0].id
    assert ("alternative_evaluation" in records) == (len(calls) == 2)
    serialized = repr([row.payload for row in records.values()])
    assert "A crate contains" not in serialized and "nonnumeric" not in serialized


def output_price(row):
    from decimal import Decimal
    return Decimal(row.evidence["total"])


@pytest.mark.parametrize(("fault", "status", "expected"), [
    ("authorization", 503, ("original",)),
    ("selection", 503, ("original", "alternative")),
    ("timeout", 200, ("original", "alternative")),
    ("blocked", 200, ("original", "alternative")),
    ("unknown_usage", 200, ("original", "alternative")),
    ("ceiling", 200, ("original",)),
    ("withheld", 502, ("original", "alternative")),
])
def test_durable_failure_modes_never_retry(monkeypatch, ledger, tmp_path, fault, status, expected):
    app = setup(monkeypatch, ledger, tmp_path)
    seen = []
    active = append_quality

    def persist(sessions, parent, attempt, slot, entry):
        seen.append(parent)
        if slot == fault:
            raise LedgerConflict("private database error")
        return active(sessions, parent, attempt, slot, entry)

    monkeypatch.setattr("llm_cost_router.verification.recovery.append_quality", persist)
    config = {"required": True, "failure": "withhold", "stream": "reject"} if fault == "withheld" else (
        {"ceiling_usd": 0} if fault == "ceiling" else {}
    )
    with TestClient(app) as client:
        configure(app, **config)
        calls = fake(app, monkeypatch, "8", "7" if fault == "withheld" else "9",
                     unavailable=fault == "unknown_usage", fallback=fault)
        response = client.post("/v1/completions", json=BODY)
    assert response.status_code == status and tuple(calls) == expected
    assert "private" not in response.text
    identity = seen[0]
    header, attempts = ledger.snapshot(identity)
    assert len(attempts) == len(calls)
    records = {row.slot: row for row in load_quality(ledger.sessions, identity)}
    if fault == "unknown_usage":
        assert aggregate_request(ledger, identity).total is None and response.json()["model_used"] == ALTERNATIVE
    if fault in ("authorization", "selection"):
        assert header.verification == "failed" and response.json()["error_code"] == "QUALITY_AUDIT_UNAVAILABLE"
        assert records["original_evaluation"].attempt_id == attempts[0].id
        assert aggregate_request(ledger, identity).known_subtotal is not None
    if fault == "withheld":
        assert records["selection"].payload["selected"] is None and "output" not in response.json()


def test_paid_judges_for_original_and_alternative_link_to_the_correct_attempt(monkeypatch, ledger, tmp_path):
    from llm_cost_router.evaluation.judge import JudgeSettings
    from test_judge_evaluation import rubric
    from test_selective_verification import threshold

    app = setup(monkeypatch, ledger, tmp_path)
    with TestClient(app) as client:
        configure(app, settings_policy=policy(judge=JudgeSettings(
            model="claude-sonnet-5", rubric=rubric(), allow_cross_provider=True), threshold=threshold()),
            alternative_evaluation="local_or_direct", max_operations=3, unknown_cost="allow")
        calls = fake(app, monkeypatch, "8", "9")

        async def judge_response(request):
            parsed = request.messages[0].content
            calls.append("judge")
            return output(scores={"relevance": 5 if '"candidate":"9"' in parsed else 3}, model=request.model).model_copy(
                update={"provider": "anthropic", "usage": None}
            )

        monkeypatch.setattr(app.state.providers["anthropic"], "complete", judge_response)
        reply = client.post("/v1/completions", json=BODY)
    assert reply.status_code == 200 and reply.json()["model_used"] == ALTERNATIVE
    assert calls == ["original", "judge", "alternative", "judge"]
    parent = UUID(reply.headers["x-accounting-id"])
    _, attempts = ledger.snapshot(parent)
    assert [row.purpose for row in attempts] == ["original", "judge", "escalation", "judge"]
    assert [attempts[i].predecessor_id for i in (1, 2, 3)] == [attempts[0].id, attempts[0].id, attempts[2].id]
    assert aggregate_request(ledger, parent).counts.unpriced == 2


def test_ordinary_sse_never_switches_and_strict_sse_is_rejected(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    raw = {**BODY, "stream": True}
    with TestClient(app) as client:
        configure(app, raw)
        calls = fake(app, monkeypatch, "8", "9")

        async def stream(request):
            yield ProviderResponseChunk(delta="8")
            yield ProviderResponseChunk(terminal=True, index=1, model=request.model, reported_model=request.model,
                                        provider="openai", outcome="completed", usage=output().usage)

        monkeypatch.setattr(app.state.providers["openai"], "stream", stream)
        response = client.post("/v1/completions", json=raw)
        app.state.recovery_policy = RecoveryPolicy(id="strict", stream="reject", required=True, failure="withhold")
        reject = client.post("/v1/completions", json=raw)
    assert not calls and reject.json()["error_code"] == "QUALITY_STREAMING_UNSUPPORTED"
    events = sse(response.text)
    assert [item[0] for item in events] == ["delta", "final"] and events[0][1]["delta"] == "8"
    parent = UUID(events[-1][1]["financial"]["request_accounting"]["accounting_id"])
    decisions = {row.slot: row.payload for row in load_quality(ledger.sessions, parent)}
    assert decisions["delivery"]["state"] == "sse_terminal"
    assert decisions["original_evaluation"]["quality"]["status"] == "failed"


@pytest.mark.asyncio
async def test_disconnect_and_cancelled_escalation_preserve_attempts(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    scope_obj = scope()
    started = asyncio.Event()
    received = False
    cancellation_target = []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": CompletionRequest.model_validate(BODY).model_dump_json().encode(),
                    "more_body": False}
        await asyncio.Future()

    async def send(_):
        pytest.fail("A cancellation before delivery should not send a body.")

    async def provider(request):
        if request.model == ALTERNATIVE:
            started.set()
            await asyncio.Future()
        return output(content="8", model=request.model)

    original_persist = append_quality

    def store_parent(sessions, parent, attempt, slot, entry):
        cancellation_target.append(parent)
        return original_persist(sessions, parent, attempt, slot, entry)

    monkeypatch.setattr("llm_cost_router.verification.recovery.append_quality", store_parent)
    async with app.router.lifespan_context(app):
        configure(app)
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        task = asyncio.create_task(app(scope_obj, receive, send))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    header, attempts = ledger.snapshot(cancellation_target[0])
    assert header.verification == "failed"
    assert [(row.purpose, row.status) for row in attempts] == [("original", "completed"), ("escalation", "cancelled")]
    assert {row.slot for row in load_quality(ledger.sessions, header.id)} == {"original_evaluation", "authorization", "escalation"}


@pytest.mark.asyncio
async def test_sse_disconnect_records_server_state_without_escalation(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    original = {**BODY, "stream": True}
    sent = asyncio.Event()
    received = False
    state = scope()
    evidence = []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": CompletionRequest.model_validate(original).model_dump_json().encode(),
                    "more_body": False}
        await sent.wait()
        return {"type": "http.disconnect"}

    async def send(packet):
        if packet.get("body", b"").startswith(b"event: delta"):
            sent.set()

    async def generate(_):
        yield ProviderResponseChunk(delta="partial")
        await asyncio.Future()

    def register(sessions, parent, attempt, slot, entry):
        evidence.append(parent)
        return append_quality(sessions, parent, attempt, slot, entry)

    monkeypatch.setattr("llm_cost_router.api.routes.append_quality", register)
    async with app.router.lifespan_context(app):
        configure(app, original)
        calls = fake(app, monkeypatch, "8", "9")
        monkeypatch.setattr(app.state.providers["openai"], "stream", generate)
        await asyncio.wait_for(app(state, receive, send), 5)
    assert not calls and evidence
    records = {row.slot: row.payload for row in load_quality(ledger.sessions, evidence[0])}
    assert records["delivery"]["state"] == "disconnected"
    assert records["original_evaluation"]["quality"]["status"] != "passed"
    assert [row.status for row in ledger.snapshot(evidence[0])[1]] == ["cancelled"]


def test_audit_conflicts_concurrent_requests_and_downgrade_protection(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    ids = {"x-request-id": uuid4().hex, "x-trace-id": uuid4().hex}
    with TestClient(app) as client:
        configure(app)
        fake(app, monkeypatch, "8", "9")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: client.post("/v1/completions", json=BODY, headers=ids), range(2)))
    parents = [UUID(reply.headers["x-accounting-id"]) for reply in results]
    assert len(set(parents)) == 2 and all(reply.json()["model_used"] == ALTERNATIVE for reply in results)
    row = next(row for row in load_quality(ledger.sessions, parents[0]) if row.slot == "original_evaluation")
    read = VerificationDecision.model_validate(row.payload)
    assert append_quality(ledger.sessions, parents[0], row.attempt_id, "original_evaluation", read) == row.id
    with pytest.raises(LedgerConflict):
        append_quality(ledger.sessions, parents[1], row.attempt_id, "original_evaluation", read)
    with pytest.raises(LedgerConflict, match="size limit"):
        append_quality(ledger.sessions, parents[0], row.attempt_id, "original_evaluation",
                       read.model_copy(update={"reason": "x" * 70_000}))
    with pytest.raises(LedgerConflict, match="Conflicting"):
        append_quality(ledger.sessions, parents[0], row.attempt_id, "original_evaluation",
                       read.model_copy(update={"reason": "different"}))
    with ledger.sessions() as session:
        engine = session.get_bind()
    with pytest.raises(RuntimeError, match="cannot preserve"):
        migrate(engine, "004_routing_decisions", downgrade=True)
    assert len(ledger.snapshot(parents[0])[1]) == 2


def test_migration_roundtrip_preserves_populated_routing_link(ledger):
    with ledger.sessions() as session:
        engine = session.get_bind()
    decision = new_decision()
    target = decision.execution_target.identity
    request = ledger.create_request(decision.request_id, decision.trace_id)
    attempt = ledger.prepare_attempt(request, purpose="original", provider=target.provider, requested_model=target.native_model,
                                     decision=decision)
    assert load_routing(ledger.sessions, request) is not None
    migrate(engine, "004_routing_decisions", downgrade=True)
    assert "quality_evaluations" not in inspect(engine).get_table_names()
    migrate(engine, "head")
    assert "quality_evaluations" in inspect(engine).get_table_names()
    assert load_routing(ledger.sessions, request).attempt_id == attempt


def test_explicit_recovery_requires_selective_mode_and_ledger(monkeypatch, ledger, tmp_path):
    config = Path(__file__).resolve().parents[1] / "config/quality-recovery.example.json"
    app = setup(monkeypatch, ledger, tmp_path)
    cfg = settings.get_settings().model_copy(update={"recovery_mode": "json", "recovery_policy_file": config})
    monkeypatch.setattr(settings, "get_settings", lambda: cfg)
    with pytest.raises(ConfigurationError, match="requires selective"):
        with TestClient(app):
            pytest.fail("An incompatible recovery policy should fail startup.")


def test_enabled_recovery_checks_migration_before_provider_initialization(monkeypatch, ledger, tmp_path):
    folder = Path(__file__).resolve().parents[1] / "config"
    app = setup(monkeypatch, ledger, tmp_path)
    with ledger.sessions() as session:
        engine = session.get_bind()
    migrate(engine, "004_routing_decisions", downgrade=True)
    cfg = settings.get_settings().model_copy(update={
        "recovery_mode": "json", "recovery_policy_file": folder / "quality-recovery.example.json",
        "verification_mode": "selective", "verification_policy_file": folder / "selective-verification.example.json",
    })
    monkeypatch.setattr(settings, "get_settings", lambda: cfg)
    with pytest.raises(ConfigurationError, match="Apply the quality audit migration"):
        with TestClient(app):
            pytest.fail("Migration validation must precede provider initialization.")


def test_ledger_rejects_escalation_without_committed_authorization(ledger):
    identity = ledger.create_request(uuid4().hex, uuid4().hex)
    original = ledger.prepare_attempt(identity, purpose="original", provider="openai", requested_model=ORIGINAL)
    ledger.close_foreground(identity, None, expects_verification=True)
    ledger.transition_verification(identity, "running")
    with pytest.raises(LedgerConflict, match="durable authorization"):
        ledger.prepare_attempt(identity, purpose="escalation", provider="openai",
                               requested_model=ALTERNATIVE, predecessor=original)
    header, rows = ledger.snapshot(identity)
    assert header.attempt_count == len(rows) == 1
