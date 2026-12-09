import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

from anthropic import APITimeoutError
from anthropic.types import Message
import httpx
import pytest

from llm_cost_router.cost.activation import PricingConfiguration
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.models.registry import get_model
from llm_cost_router.providers import AnthropicAdapter
from llm_cost_router.storage.db import get_connection, init_db
from llm_cost_router.storage.request_log import log_request
from llm_cost_router.verification.verifier import JUDGE_MODEL_ID, VerificationAccounting, verify_accounted_response
from test_pricing_activation import CONTEXT
from test_pricing_registry import record

pytestmark = pytest.mark.asyncio
NATIVE = get_model(JUDGE_MODEL_ID).provider_model_name
REGISTRY = PricingRegistry(records=(record(
    id="judge-price", provider="anthropic", native_model=NATIVE, effective_from=datetime(2025, 1, 1, tzinfo=UTC),
    rates={"standard_input": "2", "standard_output": "5"},
),))
PRICING = PricingConfiguration.model_validate({
    "executions": [{"provider": "anthropic", "native_model": NATIVE, "context": CONTEXT}],
})


def sdk_message(text, *, usage=True, model=NATIVE):
    result = Message.model_validate({
        "id": "sdk-message", "type": "message", "role": "assistant", "model": NATIVE,
        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    })
    return result.model_copy(update={"usage": result.usage if usage else None, "model": model})


def setup_workflow(ledger, sdk):
    parent = ledger.create_request("caller-id", "shared-trace")
    foreground = ledger.prepare_attempt(parent, purpose="original", provider="openai", requested_model="gpt-4o")
    ledger.mark_dispatched(foreground)
    ledger.finalize(foreground, AttemptEvidence(status="completed", received_response=True))
    legacy = log_request(prompt="private prompt", tier=1, model_id="gpt-4o", provider="openai")
    ledger.close_foreground(parent, legacy, expects_verification=True)
    job = VerificationAccounting(ledger, parent, foreground, "caller-id", "shared-trace", PRICING, REGISTRY, {
        "anthropic": AnthropicAdapter(client=SimpleNamespace(messages=SimpleNamespace(create=sdk))),
    })
    return legacy, job


@pytest.mark.parametrize(("scenario", "statuses", "state", "score"), [
    ("ok", ["completed", "completed"], "completed", 5.0),
    ("reference_error", ["timeout"], "failed", None),
    ("judge_error", ["completed", "timeout"], "failed", None),
    ("no_usage", ["completed", "completed"], "completed", 5.0),
    ("no_model", ["completed", "completed"], "completed", 5.0),
    ("no_score", ["completed", "completed"], "failed", None),
    ("low", ["completed", "completed"], "completed", 2.0),
])
async def test_normalized_reference_and_judge_attempts(ledger, scenario, statuses, state, score):
    init_db()
    ref = sdk_message("reference text", usage=scenario != "no_usage", model=None if scenario == "no_model" else NATIVE)
    judgment = sdk_message("no rating" if scenario == "no_score" else "2" if scenario == "low" else "5")
    timeout = APITimeoutError(httpx.Request("POST", "https://provider.invalid/messages"))
    sdk = AsyncMock(side_effect=[timeout if scenario == "reference_error" else ref,
                                 timeout if scenario == "judge_error" else judgment])
    legacy, job = setup_workflow(ledger, sdk)
    assert ledger.snapshot(job.accounting_id)[0].verification == "scheduled"
    assert sdk.await_count == 0
    await verify_accounted_response(legacy, "private prompt", "candidate", 1, job)
    header, attempts = ledger.snapshot(job.accounting_id)
    assert header.verification == state and header.legacy_row_id == legacy
    assert [call.purpose for call in attempts[1:]] == ["reference", "judge"][:len(statuses)]
    assert [call.status for call in attempts[1:]] == statuses
    assert sdk.await_count == len(statuses)
    assert len({call.id for call in attempts}) == len(attempts)
    assert attempts[1].predecessor_id == job.foreground_attempt_id
    if len(attempts) == 3:
        assert attempts[2].predecessor_id == attempts[1].id
    elif scenario == "reference_error":
        assert attempts[1].evidence["total"] is None
    assert "private prompt" not in str(attempts[1].evidence) and "reference text" not in str(attempts[1].evidence)
    if scenario in ("no_usage", "no_model"):
        assert attempts[1].evidence["total"] is None
        assert attempts[1].evidence["charge_status"] == ("missing_usage" if scenario == "no_usage" else "model_unresolved")
    if scenario == "no_usage":
        assert attempts[1].evidence["native_usage"] is None
    if scenario == "ok":
        assert attempts[1].evidence["price"]["id"] == "judge-price"
        assert attempts[1].evidence["provider_response_id"] == "sdk-message"
    with get_connection() as connection:
        row = connection.execute("SELECT quality_score, escalated FROM request_log WHERE id = ?", (legacy,)).fetchone()
        assert row == (score, int(scenario == "low"))


async def test_concurrent_verifiers_share_no_identity_and_duplicate_does_not_dispatch(ledger):
    init_db()
    sdk_one = AsyncMock(side_effect=[sdk_message("reference"), sdk_message("4")])
    sdk_two = AsyncMock(side_effect=[sdk_message("reference"), sdk_message("5")])
    one, job_one = setup_workflow(ledger, sdk_one)
    two, job_two = setup_workflow(ledger, sdk_two)
    await asyncio.gather(
        verify_accounted_response(one, "prompt", "candidate", 1, job_one),
        verify_accounted_response(one, "prompt", "candidate", 1, job_one),
        verify_accounted_response(two, "prompt", "candidate", 1, job_two),
    )
    assert sdk_one.await_count == sdk_two.await_count == 2
    assert len(ledger.snapshot(job_one.accounting_id)[1]) == len(ledger.snapshot(job_two.accounting_id)[1]) == 3
    assert {a.id for a in ledger.snapshot(job_one.accounting_id)[1]}.isdisjoint(
        {a.id for a in ledger.snapshot(job_two.accounting_id)[1]},
    )
    with get_connection() as connection:
        assert connection.execute("SELECT quality_score FROM request_log ORDER BY id").fetchall() == [(4.0,), (5.0,)]


async def test_cancelled_background_reference_leaves_failed_workflow_and_unknown_charge(ledger):
    init_db()
    invoked = asyncio.Event()

    async def sdk(**kwargs):
        invoked.set()
        await asyncio.Event().wait()

    key, job = setup_workflow(ledger, sdk)
    task = asyncio.create_task(verify_accounted_response(key, "p", "c", 1, job))
    await asyncio.wait_for(invoked.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    header, attempts = ledger.snapshot(job.accounting_id)
    assert header.verification == "failed" and len(attempts) == 2
    assert attempts[1].status == "cancelled" and attempts[1].evidence["total"] is None
