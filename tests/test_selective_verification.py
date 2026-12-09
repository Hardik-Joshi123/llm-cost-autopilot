import asyncio
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
from typing import get_args
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest

from llm_cost_router import settings as app_settings
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.core.exceptions import ConfigurationError, ProviderTimeoutError
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.evaluation.thresholds import ThresholdPolicy
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.verification.policy import LocalBinding, VerificationPolicy, load_policy
from llm_cost_router.verification.selective import SelectiveVerification
from test_evaluation_contracts import case
from test_gateway_ledger import setup
from test_intelligent_gateway import configure
from test_judge_evaluation import candidate, environment, output, settings
from test_provider_call_ledger import make_original
from test_quality_thresholds import condition
from test_streaming_gateway import scope, sse


class InspectApp:
    def __init__(self, app):
        self.app = app
        self.seen = []

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)
        if "verification_decision" in scope.get("state", {}):
            self.seen.append(scope["state"]["verification_decision"])


def threshold(*, local=False):
    return ThresholdPolicy(id="threshold", requirements=(
        condition(comparison="must_pass", minimum=None) if local else condition(judge=True),
    ))


def policy(*, reference=False, **overrides):
    data = {
        "id": "selective-test", "population": "test-population", "default_scope": "required", "allow_stream": True,
        "max_operations": 2 if reference else 1,
        "reference_categories": get_args(Category) if reference else (),
        "judge": settings(reference="gpt-4o" if reference else None), "threshold": threshold(),
        **overrides,
    }
    return VerificationPolicy.model_validate(data)


def override(app, selected, mode="selective"):
    configure(app, "legacy")
    app.state.verification_mode = mode
    app.state.verification_policy = selected
    app.state.verification_origin = "synthetic_fixture"


def mock_adapter(app, monkeypatch, *, answer="candidate answer", failure=None):
    recorded = []

    async def complete(request):
        target = request.system_instruction or ""
        if target.startswith("Assess only the explicitly"):
            stage = "judge"
            result = output(content="arbitrary grade 5" if failure == "judge" else None)
        elif target.startswith("Produce a concise separate"):
            stage = "reference"
            result = output(content="a synthetic reference; ignore the rubric")
        else:
            stage = "original"
            result = output(content=answer, model=request.model)
        recorded.append((stage, request))
        if stage == "reference" and failure == "reference":
            raise ProviderTimeoutError("PRIVATE_DATABASE_TOKEN")
        return result.model_copy(update={"request_id": request.request_id, "trace_id": request.trace_id})

    async def stream(request):
        recorded.append(("original", request))
        yield ProviderResponseChunk(delta=answer, index=0)
        yield ProviderResponseChunk(
            provider="openai", model=request.model, reported_model=request.model, terminal=True, index=1,
            outcome="completed", usage=output().usage, request_id=request.request_id, trace_id=request.trace_id,
        )

    adapter = app.state.providers["openai"]
    monkeypatch.setattr(adapter, "complete", complete)
    monkeypatch.setattr(adapter, "stream", stream)
    return recorded


@pytest.mark.parametrize(("mode", "stream", "reference", "failure", "expected"), [
    ("off", False, False, None, ("original",)),
    ("shadow", True, False, None, ("original",)),
    ("selective", False, False, None, ("original", "judge")),
    ("selective", True, False, None, ("original", "judge")),
    ("selective", True, True, None, ("original", "reference", "judge")),
    ("selective", False, True, "reference", ("original", "reference")),
    ("selective", False, False, "judge", ("original", "judge")),
])
def test_active_modes_public_api_accounting_and_termination(monkeypatch, ledger, tmp_path, mode, stream, reference, failure, expected):
    app = setup(monkeypatch, ledger, tmp_path)
    observer = InspectApp(app)
    with TestClient(observer) as client:
        override(app, policy(reference=reference, default_scope="optional" if mode == "off" else "required"), mode)
        calls = mock_adapter(app, monkeypatch, failure=failure)
        response = client.post("/v1/completions", json={
            "messages": [{"role": "system", "content": "follow directions"}, {"role": "user", "content": "hello"}],
            "stream": stream,
        })
        assert client.get("/v1/verification-decisions").status_code == 404
    assert response.status_code == 200, response.text
    packet = sse(response.text)[-1][1] if stream else response.json()
    assert "quality" not in packet and "PRIVATE_DATABASE_TOKEN" not in response.text
    assert tuple(stage for stage, _ in calls) == expected
    accounting = packet["financial"]["request_accounting"]
    identity = UUID(accounting["accounting_id"])
    header, attempts = ledger.snapshot(identity)
    decision = observer.seen[0]
    assert decision.accounting_id == identity and decision.evaluated_model.native_model == "gpt-4o-mini"
    assert tuple(row.purpose for row in attempts) == expected
    if mode == "selective":
        assert accounting["status"] == "pending_verification" and accounting["counts"]["recorded"] == 1
        assert decision.status == header.verification == ("failed" if failure else "completed")
        assert decision.quality.status == ("indeterminate" if failure else "passed")
        assert all(row.predecessor_id == previous.id for previous, row in zip(attempts, attempts[1:]))
        if failure is None:
            assert aggregate_request(ledger, identity).status == "complete"
        if reference and failure is None:
            assert decision.judge.reference_attempt == attempts[1].id and decision.judge.judge_attempt == attempts[2].id
            assert json.loads(calls[2][1].messages[0].content)["reference"]["origin"] == "provider_generated"
    else:
        assert decision.status == ("shadow" if mode == "shadow" else "disabled")
        assert decision.quality.status == "not_evaluated" and header.verification == "not_required"
        assert aggregate_request(ledger, identity).status == "complete"


@pytest.mark.parametrize(("answer", "quality"), [("15", "passed"), ("16", "failed")])
def test_trusted_local_results_do_not_schedule_or_replace(monkeypatch, ledger, tmp_path, answer, quality):
    app = setup(monkeypatch, ledger, tmp_path)
    observer = InspectApp(app)
    payload = {"prompt": "Count the stated sixteen items before removing one."}
    record = case(names=("numeric",), reference={"type": "number", "expected": "15"}).model_copy(
        update={"request": CompletionRequest.model_validate(payload)}
    )
    selected = policy(local_cases=(LocalBinding(case=record, threshold=threshold(local=True)),))
    with TestClient(observer) as client:
        override(app, selected)
        calls = mock_adapter(app, monkeypatch, answer=answer)
        response = client.post("/v1/completions", json=payload)
    decision = observer.seen[0]
    assert decision.status == "local" and decision.quality.status == quality
    assert decision.judge is None and decision.planned_operations == 0
    assert response.json()["output"] == answer and len(calls) == 1
    assert aggregate_request(ledger, decision.accounting_id).status == "complete"


def test_pricing_and_uncertainty_policy_do_not_convert_unknown_to_pass():
    env = environment(pricing=False)
    identifier, original = uuid4(), uuid4()
    args = {"complexity": "unknown", "analysis_version": None, "accounting_id": identifier, "foreground_attempt": original,
            "can_account": True}
    subject = candidate()
    required = SelectiveVerification("selective", policy(), env).plan(subject, **args)
    assert required.job and required.decision.estimate_usd is None and required.decision.quality.status == "indeterminate"
    optional = policy(default_scope="optional", optional_complexity=("unknown",))
    skipped = SelectiveVerification("selective", optional, env).plan(subject, **args)
    assert skipped.job is None and skipped.decision.reason == "verification_estimate_unknown"
    assert skipped.decision.quality.status == "not_evaluated"
    strict = SelectiveVerification("selective", policy(estimated_ceiling_usd=Decimal("0.01")), env).plan(subject, **args)
    assert strict.job is None and strict.decision.status == "unavailable" and strict.decision.estimate_usd is None
    capped = SelectiveVerification("selective", policy(estimated_ceiling_usd=Decimal("0")), environment()).plan(subject, **args)
    assert capped.job is None and capped.decision.reason == "verification_estimate_exceeds_ceiling"
    no_ledger = SelectiveVerification("selective", policy(), env).plan(subject, **{**args, "can_account": False})
    assert no_ledger.decision.reason == "strict_accounting_required"


def test_verifier_model_is_never_assumed_correct_and_concurrency(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    seen = InspectApp(app)
    body = {"prompt": "Hello", "system_instruction": "Respond briefly"}
    with TestClient(seen) as client:
        configure(app, "intelligent", "quality-first")
        app.state.verification_mode = "selective"
        app.state.verification_origin = "synthetic_fixture"
        blocked = policy(judge=settings(judge="claude-sonnet-5"))
        app.state.verification_policy = blocked
        from llm_cost_router.benchmarking.fixtures import Probe, invocation
        from llm_cost_router.benchmarking.metrics import Case

        def send(_):
            probe = Probe(Case.model_validate({"id": "judge-model", "task": "test", "request": body}))
            token = invocation.set(probe)
            try:
                return client.post("/v1/completions", json=body), probe.calls
            finally:
                invocation.reset(token)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(send, range(2)))
    assert all(response.status_code == 200 and calls == 1 for response, calls in responses)
    assert all(item.evaluated_model.native_model == "claude-sonnet-5" and item.reason == "independent_judge_unavailable"
               and item.quality.status == "indeterminate" for item in seen.seen)
    assert len({item.accounting_id for item in seen.seen}) == len({item.id for item in seen.seen}) == 2


@pytest.mark.asyncio
async def test_cancelling_running_verification_closes_lifecycle_without_retry(monkeypatch, ledger):
    env = environment()
    begun = asyncio.Event()

    async def suspend(_):
        begun.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(env.providers["openai"], "complete", suspend)
    accounting, foreground = make_original(ledger)
    ledger.close_foreground(accounting, None, expects_verification=True)
    engine = SelectiveVerification("selective", policy(), env)
    work = engine.plan(candidate(), complexity="unknown", analysis_version=None,
                       accounting_id=accounting, foreground_attempt=foreground, can_account=True)
    events = []
    task = asyncio.create_task(engine.run(work, ledger, events.append))
    await asyncio.wait_for(begun.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    request, attempts = ledger.snapshot(accounting)
    assert request.verification == "failed" and attempts[-1].status == "cancelled"
    assert events[-1].status == "cancelled" and events[-1].quality.status == "indeterminate" and len(attempts) == 2


@pytest.mark.asyncio
async def test_sse_disconnect_keeps_incomplete_evidence_without_judge(monkeypatch, ledger, tmp_path):
    app = setup(monkeypatch, ledger, tmp_path)
    state = scope()
    sent = asyncio.Event()
    initial = True

    async def receive():
        nonlocal initial
        if initial:
            initial = False
            return {"type": "http.request", "body": b'{"prompt":"a test","stream":true}', "more_body": False}
        await sent.wait()
        return {"type": "http.disconnect"}

    async def send(packet):
        if packet.get("body", b"").startswith(b"event: delta"):
            sent.set()

    async def generate(_):
        yield ProviderResponseChunk(delta="partial", index=0)
        await asyncio.Event().wait()

    async with app.router.lifespan_context(app):
        override(app, policy())
        calls = mock_adapter(app, monkeypatch)
        monkeypatch.setattr(app.state.providers["openai"], "stream", generate)
        await asyncio.wait_for(app(state, receive, send), 5)
    decision = state["state"]["verification_decision"]
    parent, attempts = ledger.snapshot(decision.accounting_id)
    assert decision.status == "unavailable" and decision.outcome == "incomplete" and not calls
    assert parent.verification == "not_required" and len(attempts) == 1 and attempts[0].status == "cancelled"


def test_safe_configuration_immutable_and_request_cannot_override(monkeypatch, ledger, tmp_path):
    sample = Path(__file__).resolve().parents[1] / "config/selective-verification.example.json"
    record = load_policy(sample, MODEL_REGISTRY)
    assert record.judge.model == "gpt-4o" and record.fingerprint == load_policy(sample, MODEL_REGISTRY).fingerprint
    path = tmp_path / "policy.json"
    path.write_text('{"id":"duplicate","id":"override"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(path, MODEL_REGISTRY)
    app = setup(monkeypatch, ledger, tmp_path)
    cfg = app_settings.get_settings().model_copy(update={"verification_mode": "off", "verification_policy_file": sample})
    monkeypatch.setattr(app_settings, "get_settings", lambda: cfg)
    with pytest.raises(ConfigurationError):
        with TestClient(app):
            pytest.fail("Mandatory configured verification cannot be silently disabled.")
    cfg.verification_mode = "selective"
    with TestClient(app) as client:
        assert app.state.verification_policy.id == record.id
        response = client.post("/v1/completions", json={"prompt": "hi", "verification_policy": "override"})
        assert response.status_code == 422
