import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

from fastapi.testclient import TestClient
import httpx
import pytest

from llm_cost_router import settings
from llm_cost_router.api import app as api_app, routes
from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.request_features import extract_features
from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.models.capabilities import GATEWAY_CAPABILITIES
from llm_cost_router.models.registry import MODEL_REGISTRY
from llm_cost_router.providers.interface import ProviderResponseChunk
from llm_cost_router.router.prediction_evidence import EvidenceBook, QualityObservation
from llm_cost_router.router.profiles import profile_candidates
from scripts.evaluate_candidate_predictions import AT, fixtures
from test_cost_calculation import config
from test_gateway_ledger import FIRST, FOREGROUND, foreground, setup
from test_ledger_verifier import NATIVE, PRICING, sdk_message
from test_request_analysis import ObserveAnalysis
from test_streaming_gateway import sse


def configure(monkeypatch, mode="shadow"):
    monkeypatch.setattr(settings.get_settings(), "candidate_profile_mode", mode)
    monkeypatch.setattr(settings.get_settings(), "candidate_evidence_file", None)
    monkeypatch.setattr(settings, "PROVIDER_LEDGER_ENABLED", False)
    monkeypatch.setattr(routes, "verify_response", Mock())


def fixture_profiles(request, history=None):
    models, pricing, prices, snapshot = fixtures()
    return profile_candidates(request, extract_features(request), models, {"openai": GATEWAY_CAPABILITIES},
                              pricing=pricing, prices=prices, history=history or EvidenceBook(snapshot), at=AT)


def test_worked_candidates_keep_independent_metrics_and_no_winner():
    request = CompletionRequest(prompt="sensitive fixture content", stream=True)
    result = fixture_profiles(request)
    a, b, c, d = result.candidates
    assert (a.eligibility.state, b.eligibility.state, c.eligibility.state, d.eligibility.state) == (
        "eligible", "eligible", "ineligible", "eligible",
    )
    assert (a.cost.foreground_estimate, b.cost.foreground_estimate) == (Decimal(".002"), Decimal(".006"))
    assert (a.quality.score, b.quality.score) == (.78, .91)
    assert (a.latency[0].median_ms, b.latency[0].median_ms) == (900, 1400)
    assert a.cost.status == a.quality.status == a.latency[0].status == "synthetic"
    assert c.cost is None and not c.latency and any(reason.capability.value == "streaming" for reason in c.eligibility.hard_reasons)
    assert d.cost.foreground_estimate is None and d.latency[0].median_ms is None and d.quality.score is None
    assert result.timing.history_lookups == 3 and result.timing.database_queries == 0
    assert "sensitive fixture content" not in result.model_dump_json()
    assert "winner" not in result.model_dump()
    assert result.diagnostics()["known_foreground_cost"] == result.diagnostics()["known_quality"] == 2


def test_history_failure_preserves_known_cost_and_eligibility():
    class BrokenBook(EvidenceBook):
        def for_model(self, *args):
            raise OSError("sensitive observation file contents")

    result = fixture_profiles(CompletionRequest(prompt="hello"), BrokenBook())
    a = result.candidates[0]
    assert a.eligibility.state == "eligible" and a.unavailable == ("history",)
    assert a.cost.status == "scenario" and a.cost.foreground_estimate == Decimal(".0256")
    assert a.latency[0].median_ms is None and "source_unavailable" in a.latency[0].limitations
    assert "sensitive observation" not in result.model_dump_json()


def test_default_skips_shadow_and_preserves_legacy_route(monkeypatch):
    configure(monkeypatch, "off")
    evaluate = Mock(side_effect=AssertionError("shadow called while disabled"))
    monkeypatch.setattr(routes, "profile_candidates", evaluate)
    app = api_app.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        provider = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        response = client.post("/v1/completions", json={"prompt": "Hello"})
    assert response.status_code == 200 and response.json()["model_used"] == FOREGROUND
    assert observed.records[0]["candidate_profiles"].status == "disabled"
    evaluate.assert_not_called()
    provider.assert_awaited_once()


def test_missing_source_and_b09_abstention_keep_request_route(monkeypatch, tmp_path, capsys):
    configure(monkeypatch)
    monkeypatch.setattr(settings.get_settings(), "candidate_evidence_file", tmp_path / "private-secret-evidence-name.json")
    monkeypatch.setattr(settings.get_settings(), "request_intelligence_mode", "shadow")
    for alias in (FOREGROUND, "gpt-4o"):
        monkeypatch.setitem(MODEL_REGISTRY, alias, MODEL_REGISTRY[alias].model_copy(update={
            "context_window_tokens": 8192, "context_window_scope": "input_and_output",
        }))
    app = api_app.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        generate = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", generate)
        response = client.post("/v1/completions", json={"messages": [{"role": "assistant", "content": "Finished."}]})
    assert response.status_code == 200 and response.json()["model_used"] == FOREGROUND
    state = observed.records[0]
    assert state["request_analysis"].supervised.status == "abstained"
    original = next(row for row in state["candidate_profiles"].candidates if row.eligibility.alias == FOREGROUND)
    assert original.eligibility.state == "eligible" and original.cost.foreground_estimate is None
    assert sum(row.eligibility.state == "eligible" for row in state["candidate_profiles"].candidates) >= 2
    assert original.unavailable == ("history",) and original.quality.score is None
    assert "private-secret-evidence-name" not in capsys.readouterr().out + response.text
    generate.assert_awaited_once()


def test_active_gateway_keeps_synthetic_history_and_quality_methods_separate(monkeypatch):
    configure(monkeypatch)
    models, pricing, prices, snapshot = fixtures()
    for name, candidate in models.items():
        monkeypatch.setitem(MODEL_REGISTRY, name, candidate)
    now = datetime.now(UTC)
    rows = tuple(row.model_copy(update={"observed_at": now - (AT - row.observed_at)}) for row in snapshot.records)
    original = next(row for row in rows if isinstance(row, QualityObservation) and row.identity.native_model == "fixture-b"
                    and row.mode == "unary")
    assert original.method is not None
    alternate = original.model_copy(update={"id": "quality-other-method",
                                             "method": original.method.model_copy(update={"method": "different-method"})})
    app = api_app.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        app.state.candidate_history = EvidenceBook(snapshot.model_copy(update={"records": (*rows, alternate)}))
        app.state.pricing_config, app.state.pricing_registry = pricing, prices
        provider = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", provider)
        response = client.post("/v1/completions", json={"prompt": "Hello"})
    assert response.status_code == 200 and response.json()["model_used"] == FOREGROUND
    provider.assert_awaited_once()
    profiles = {item.eligibility.alias: item for item in observed.records[0]["candidate_profiles"].candidates}
    assert profiles["a"].cost.status == profiles["a"].quality.status == "synthetic"
    assert profiles["a"].quality.score == .78 and profiles["a"].latency[0].median_ms == 900
    assert profiles["b"].quality.score is None and "incompatible_evaluation_methods" in profiles["b"].quality.limitations


def test_selected_model_capability_error_keeps_shadow_reasons(monkeypatch):
    configure(monkeypatch)
    app = api_app.create_app()
    observed = ObserveAnalysis(app)
    with TestClient(observed) as client:
        generate = AsyncMock()
        monkeypatch.setattr(app.state.providers["gemini"], "stream", generate)
        assert client.put("/v1/routing-config", json={"routing": dict.fromkeys(
            ("tier_1", "tier_2", "tier_3"), "gemini-3-flash",
        )}).status_code == 200
        response = client.post("/v1/completions", json={"prompt": "Hello", "stream": True})
    assert response.status_code == 400 and response.json()["error_code"] == "UNSUPPORTED_CAPABILITY"
    state = observed.records[-1]["candidate_profiles"]
    gemini = next(row.eligibility for row in state.candidates if row.eligibility.alias == "gemini-3-flash")
    assert any(item.capability.value == "streaming" for item in (*gemini.hard_reasons, *gemini.uncertainty)
               if item.capability is not None)
    generate.assert_not_called()


def test_json_and_sse_keep_strict_ledger_and_use_one_profile(monkeypatch, ledger, tmp_path):
    configure(monkeypatch)
    app = setup(monkeypatch, ledger, tmp_path)
    observed = ObserveAnalysis(app)
    profiles = Mock(wraps=routes.profile_candidates)
    analyzer = Mock(wraps=routes.analyze_request)
    monkeypatch.setattr(routes, "profile_candidates", profiles)
    monkeypatch.setattr(routes, "analyze_request", analyzer)
    generate = AsyncMock(return_value=foreground())
    stream = Mock()
    judge = AsyncMock(side_effect=[sdk_message("reference"), sdk_message("5")] * 2)

    async def chunks(request):
        stream(request)
        yield ProviderResponseChunk(delta="a", index=0)
        yield ProviderResponseChunk(delta="b", index=1)
        yield ProviderResponseChunk(provider="openai", model=FOREGROUND, reported_model=FOREGROUND,
                                    provider_response_id="b10-sse", index=1, terminal=True, outcome="completed",
                                    usage=foreground().usage)

    with TestClient(observed) as client:
        app.state.pricing_config = PRICING.model_copy(update={"executions": (
            *PRICING.executions, *app.state.pricing_config.executions,
        )})
        registry = app.state.pricing_registry
        app.state.pricing_registry = type(registry)(records=(
            *registry.records, config("anthropic", NATIVE, id="judge-price", effective_from=FIRST),
        ))
        monkeypatch.setattr(app.state.providers["openai"], "complete", generate)
        monkeypatch.setattr(app.state.providers["openai"], "stream", chunks)
        monkeypatch.setattr(app.state.providers["anthropic"], "_get_client",
                            lambda: SimpleNamespace(messages=SimpleNamespace(create=judge)))
        unary = client.post("/v1/completions", json={"prompt": "Hello"})
        streamed = client.post("/v1/completions", json={"prompt": "Hello", "stream": True})
    assert unary.status_code == streamed.status_code == 200
    assert profiles.call_count == analyzer.call_count == 2 and judge.await_count == 4
    generate.assert_awaited_once()
    stream.assert_called_once()
    events = sse(streamed.text)
    assert [kind for kind, _ in events] == ["delta", "delta", "final"]
    for packet, state in zip((unary.json(), events[-1][1]), observed.records, strict=True):
        assert "candidate_profiles" not in packet
        item = next(row for row in state["candidate_profiles"].candidates if row.eligibility.alias == FOREGROUND)
        assert item.cost.foreground_estimate is not None and item.quality.score is None
        pending = packet["financial"]["request_accounting"]
        assert pending["status"] == "pending_verification" and pending["counts"]["recorded"] == 1
        identity = UUID(pending["accounting_id"])
        assert [row.purpose for row in ledger.snapshot(identity)[1]] == ["original", "reference", "judge"]
        assert aggregate_request(ledger, identity).total == Decimal("0.006104")


@pytest.mark.asyncio
async def test_concurrent_request_profiles_are_distinct(monkeypatch):
    configure(monkeypatch)
    app = api_app.create_app()
    observed = ObserveAnalysis(app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observed), base_url="http://offline",
    ) as client:
        mock = AsyncMock(return_value=foreground())
        monkeypatch.setattr(app.state.providers["openai"], "complete", mock)
        responses = await asyncio.gather(*(
            client.post("/v1/completions", json={"prompt": text, "max_tokens": cap})
            for text, cap in (("private first phrase", 12), ("private other phrase", 23))
        ))
    assert all(response.status_code == 200 for response in responses)
    assert mock.await_count == 2
    copies = [state["candidate_profiles"] for state in observed.records]
    assert copies[0] is not copies[1] and {result.candidates[0].eligibility.requested_max_tokens for result in copies} == {12, 23}
    assert all("private" not in result.model_dump_json() for result in copies)
