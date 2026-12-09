from datetime import UTC, datetime
import json
from uuid import UUID

from fastapi.testclient import TestClient
import pytest

from llm_cost_router.cost.aggregation import aggregate_request
from llm_cost_router.evaluation.contracts import EvaluationInput
from llm_cost_router.evaluation.registry import LOCAL_EVALUATOR
from llm_cost_router.router.prediction_evidence import load_real_evidence
from scripts.evaluate_quality import run
from test_evaluation_contracts import case
from test_evaluation_dataset import read_corpus
from test_gateway_ledger import setup
from test_intelligent_gateway import configure, request
from test_streaming_gateway import sse


@pytest.mark.parametrize(("stream", "policy", "provider", "expected_calls"), [
    (False, "cost-first", "gemini", 3), (True, "cost-first", "openai", 3),
    (False, "quality-first", "anthropic", 1), (True, "quality-first", "anthropic", 1),
])
def test_explicit_evaluation_after_real_gateway_dispatch_keeps_legacy_workflow(
    monkeypatch, ledger, tmp_path, stream, policy, provider, expected_calls,
):
    app = setup(monkeypatch, ledger, tmp_path)
    observed = []
    with TestClient(app) as client:
        configure(app, "intelligent", policy)
        adapter = app.state.providers[provider]

        async def unary(*args):
            result = await original(*args)
            observed.append(result)
            return result

        async def streaming(*args):
            async for item in original(*args):
                observed.append(item)
                yield item

        original = adapter.stream if stream else adapter.complete
        monkeypatch.setattr(adapter, "stream" if stream else "complete", streaming if stream else unary)
        response, probe = request(client, {"system_instruction": None, "stream": stream})
        assert client.get("/v1/evaluations").status_code == 404
    assert response.status_code == 200
    events = sse(response.text) if stream else []
    envelope = events[-1][1] if stream else response.json()
    account = UUID(envelope["financial"]["request_accounting"]["accounting_id"])
    _, calls = ledger.snapshot(account)
    original_call = calls[0]
    record = case(names=("exact",), reference={"type": "text", "accepted": ["independent answer"]})
    receipt = {"identity": "authorized-integration-fixture", "at": datetime.now(UTC), "accounting_id": account,
               "attempt_id": original_call.id}
    if stream:
        answer = "".join(payload["delta"] for event, payload in events if event == "delta")
        entered = EvaluationInput.from_stream(record, answer, observed[-1], **receipt)
    else:
        entered = EvaluationInput.from_response(record, observed[0], **receipt)
    result = LOCAL_EVALUATOR.evaluate(entered)
    assert result.actual_model.provider == provider
    assert result.actual_model.native_model == original_call.evidence["reported_model"]
    assert result.request_id == response.headers["x-request-id"] and result.attempt_id == original_call.id
    assert result.metrics[0].passed is False and result.metrics[0].score == 0
    assert "evaluation" not in envelope and result.case_id not in response.text
    assert probe.calls == len(calls) == expected_calls
    assert [row.purpose for row in calls] == (["original", "reference", "judge"] if expected_calls == 3 else ["original"])
    assert aggregate_request(ledger, account).status == "complete"


def test_executed_dataset_labels_are_reproducible_and_rejected_as_real_history(tmp_path):
    corpus = read_corpus()
    outputs, summary, _ = run(corpus)
    again, repeated, _ = run(corpus)
    assert outputs == again and summary == repeated
    assert summary["expectations"] == {"agreed": 146}
    assert summary["aggregate"]["coverage"]["fully_evaluated"] < len(corpus.fixtures)
    path = tmp_path / "evaluation.json"
    sample = outputs[0]["result"]
    assert sample["actual_model"] is None and sample["provenance"] == "synthetic_fixture"
    assert "answer" not in sample and "request" not in sample
    path.write_text(json.dumps(sample), encoding="utf-8")
    with pytest.raises(ValueError):
        load_real_evidence(path)
