import asyncio
from decimal import Decimal
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

from fastapi.testclient import TestClient
import httpx
import pytest

from llm_cost_router import settings
from llm_cost_router.api import app as app_module, routes
from llm_cost_router.classifier.supervised import MODEL_ROOT, SupervisedClassifier
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.providers.interface import ProviderResponseChunk
from test_cost_calculation import config
from test_gateway_ledger import FIRST, FOREGROUND, foreground, setup
from test_ledger_verifier import NATIVE, PRICING, sdk_message
from test_request_analysis import ObserveAnalysis
from test_streaming_gateway import sse


def mode(monkeypatch, value="shadow"):
    monkeypatch.setattr(settings.get_settings(), "request_intelligence_mode", value)
    monkeypatch.setattr(settings, "PROVIDER_LEDGER_ENABLED", False)
    monkeypatch.setattr(routes, "verify_response", Mock())


def test_default_routing_does_not_load_a_classifier_bundle(monkeypatch):
    mode(monkeypatch, "off")
    loader = Mock(side_effect=AssertionError("default must not deserialize a model"))
    monkeypatch.setattr(app_module, "load_shadow", loader)
    app = app_module.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        call = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", call)
        response = client.post("/v1/completions", json={"prompt": "What color is amber?"})
    assert response.status_code == 200 and response.json()["model_used"] == FOREGROUND
    assert observed.records[0]["request_analysis"].supervised.status == "disabled"
    loader.assert_not_called()
    call.assert_awaited_once()


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_and_corrupted_artifacts_are_explicit_safe_fallbacks(monkeypatch, tmp_path, capsys, corrupt):
    mode(monkeypatch)
    monkeypatch.setattr(app_module, "MODEL_ROOT", tmp_path)
    if corrupt:
        data = tmp_path / "b09-v1"
        shutil.copytree(settings.PROJECT_ROOT / MODEL_ROOT / "b09-v1", data)
        (data / "estimators.joblib").write_bytes(b"sensitive corrupted content")
    app = app_module.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        call = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", call)
        response = client.post("/v1/completions", json={"prompt": "Calculate 15 + 9."})
    assert response.status_code == 200
    result = observed.records[0]["request_analysis"]
    assert result.task.primary == "mathematics" and result.supervised.status == "artifact_unavailable"
    assert result.supervised.category is result.supervised.complexity is None
    assert result.supervised.heuristic_fallback and "sensitive corrupted" not in capsys.readouterr().out + response.text
    call.assert_awaited_once()


def test_inference_failure_keeps_the_heuristic_and_safe_logs(monkeypatch, capsys):
    mode(monkeypatch)
    failure = Mock(side_effect=RuntimeError("secret sparse user input"))
    monkeypatch.setattr(SupervisedClassifier, "predict", failure)
    app = app_module.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        call = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", call)
        reply = client.post("/v1/completions", json={"prompt": "Calculate 20 + 7."})
    assert reply.status_code == 200 and "secret sparse" not in reply.text + capsys.readouterr().out
    analysis = observed.records[0]["request_analysis"]
    assert analysis.supervised.status == "inference_unavailable" and analysis.supervised.heuristic_fallback
    assert analysis.supervised.category is None and analysis.task.primary == "mathematics"
    call.assert_awaited_once()


def test_shadow_json_and_sse_have_strict_billing_and_one_inference_each(monkeypatch, ledger, tmp_path):
    mode(monkeypatch)
    app = setup(monkeypatch, ledger, tmp_path)
    observed = ObserveAnalysis(app)
    loader = Mock(wraps=app_module.load_shadow)
    monkeypatch.setattr(app_module, "load_shadow", loader)
    predict = SupervisedClassifier.predict
    invocations = []

    def record(self, request, features, *heuristic):
        invocations.append(features)
        return predict(self, request, features, *heuristic)

    monkeypatch.setattr(SupervisedClassifier, "predict", record)
    foreground_mock = AsyncMock(return_value=foreground())
    judge = AsyncMock(side_effect=[sdk_message("reference"), sdk_message("5")] * 2)
    streaming_mock = Mock()

    async def chunks(request):
        streaming_mock(request)
        yield ProviderResponseChunk(delta="a", index=0)
        yield ProviderResponseChunk(delta="b", index=1)
        yield ProviderResponseChunk(provider="openai", model=FOREGROUND, reported_model=FOREGROUND,
                                    provider_response_id="b09-sse", index=1, terminal=True, outcome="completed",
                                    usage=foreground().usage)

    with TestClient(observed) as client:
        app.state.pricing_config = PRICING.model_copy(update={"executions": (
            *PRICING.executions, *app.state.pricing_config.executions,
        )})
        registry = app.state.pricing_registry
        app.state.pricing_registry = type(registry)(records=(
            *registry.records, config("anthropic", NATIVE, id="judge-price", effective_from=FIRST),
        ))
        monkeypatch.setattr(app.state.providers["openai"], "complete", foreground_mock)
        monkeypatch.setattr(app.state.providers["openai"], "stream", chunks)
        monkeypatch.setattr(app.state.providers["anthropic"], "_get_client",
                            lambda: SimpleNamespace(messages=SimpleNamespace(create=judge)))
        body = {"prompt": "Translate this sentence into Spanish: The door is open."}
        normal = client.post("/v1/completions", json=body)
        stream = client.post("/v1/completions", json={**body, "stream": True})
    assert normal.status_code == stream.status_code == 200
    loader.assert_called_once()
    assert len(invocations) == 2 and judge.await_count == 4
    foreground_mock.assert_awaited_once()
    streaming_mock.assert_called_once()
    states = [record["request_analysis"] for record in observed.records]
    assert states[0].features is invocations[0] and states[1].features is invocations[1]
    assert states[0].features.streaming is False and states[1].features.streaming is True
    a, b = (state.supervised for state in states)
    assert a.model_version == b.model_version == "b09-v1"
    assert a.category_probability is not None and a.complexity_probability is not None
    assert a.model_dump(exclude={"latency_ms"}) == b.model_dump(exclude={"latency_ms"})
    stream_events = sse(stream.text)
    assert [event for event, payload in stream_events] == ["delta", "delta", "final"]
    for packet in (normal.json(), stream_events[-1][1]):
        assert "supervised" not in packet
        pending = packet["financial"]["request_accounting"]
        assert pending["status"] == "pending_verification" and pending["counts"]["recorded"] == 1
        identity = UUID(pending["accounting_id"])
        assert [call.purpose for call in ledger.snapshot(identity)[1]] == ["original", "reference", "judge"]
        assert aggregate_request(ledger, identity).total == Decimal("0.006104")


@pytest.mark.asyncio
async def test_concurrent_requests_have_distinct_state_and_safe_abstention(monkeypatch):
    mode(monkeypatch)
    loader = Mock(wraps=app_module.load_shadow)
    monkeypatch.setattr(app_module, "load_shadow", loader)
    app = app_module.create_app()
    observed = ObserveAnalysis(app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observed), base_url="http://offline",
    ) as client:
        foreground_mock = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", foreground_mock)
        instructions = [
            {"prompt": "Translate this line into Spanish: Open the door"},
            {"messages": [{"role": "assistant", "content": "PRIVATE-ANSWER-ONLY"}]},
        ]
        responses = await asyncio.gather(*(client.post("/v1/completions", json=body) for body in instructions))
    assert all(response.status_code == 200 for response in responses)
    loader.assert_called_once()
    assert foreground_mock.await_count == 2
    results = {record["request_analysis"].features.form: record["request_analysis"] for record in observed.records}
    assert results["prompt"].supervised.complexity_probability is not None
    abstained = results["messages"].supervised
    assert abstained.status == "abstained" and abstained.category_abstention == "no_actionable_text"
    assert "PRIVATE-ANSWER-ONLY" not in repr(results["prompt"])
