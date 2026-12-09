import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import OperationalError

from llm_cost_router.core.exceptions import LedgerUnavailableError, ProviderInvalidRequestError, ProviderTimeoutError
from llm_cost_router.cost.execution import prepare_accounted_attempt
from llm_cost_router.cost.ledger_evidence import AttemptEvidence
from llm_cost_router.cost.pricing import PricingRegistry
from llm_cost_router.providers.interface import ProviderResponse
from llm_cost_router.providers.usage import normalize_usage
from test_pricing_activation import CONTEXT, START
from test_pricing_registry import record

pytestmark = pytest.mark.asyncio

REGISTRY = PricingRegistry(records=(
    record(id="openai-version", rates={"standard_input": "1", "standard_output": "2"}),
    record(id="anthropic-version", provider="anthropic", native_model="sonnet",
           rates={"standard_input": "3", "standard_output": "4"}),
))


async def prepare(ledger, parent, purpose="original", predecessor=None, provider="openai", model="gpt-4o"):
    return await prepare_accounted_attempt(
        ledger, parent, purpose=purpose, provider=provider, requested_model=model,
        registry=REGISTRY, context=CONTEXT, started_at=START, predecessor=predecessor,
    )


def reply(provider="openai", model="gpt-4o"):
    counts = ({"prompt_tokens_details": {"cached_tokens": 0}} if provider == "openai"
              else {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0})
    return ProviderResponse(
        provider=provider, model=model, reported_model=model, content="private answer",
        usage=normalize_usage(provider, input_tokens=1000, output_tokens=500,
                              raw_usage={**counts, "secret": "raw credential"}),
        finish_reason="stop", metadata={"outcome": "completed", "id": "response-id", "authorization": "secret"},
    )


async def test_timeout_retry_and_different_price_fallback(ledger):
    parent = ledger.create_request("caller", "trace")
    original = await prepare(ledger, parent)
    timeout = AsyncMock(side_effect=ProviderTimeoutError("private error body"))
    with pytest.raises(ProviderTimeoutError):
        await original.complete(timeout)
    timeout.assert_awaited_once()
    retry = await prepare(ledger, parent, "retry", original.id)
    success = AsyncMock(return_value=reply())
    _, retry_result = await retry.complete(success)
    fallback = await prepare(ledger, parent, "fallback", retry.id, "anthropic", "sonnet")
    other = AsyncMock(return_value=reply("anthropic", "sonnet"))
    _, fallback_result = await fallback.complete(other)
    success.assert_awaited_once()
    other.assert_awaited_once()

    assert retry_result.actual.total == Decimal("0.002")
    assert fallback_result.actual.total == Decimal("0.005")
    _, attempts = ledger.snapshot(parent)
    assert [row.status for row in attempts] == ["timeout", "completed", "completed"]
    assert [row.predecessor_id for row in attempts] == [None, original.id, retry.id]
    assert [row.evidence["price"]["id"] for row in attempts[1:]] == ["openai-version", "anthropic-version"]
    assert attempts[0].evidence["total"] is None
    assert attempts[1].evidence["provider_response_id"] == "response-id"
    assert all(word not in str(attempts[1].evidence) for word in ["private answer", "authorization", "credential"])


async def test_failure_with_valid_usage_and_proven_local_rejection(ledger):
    parent = ledger.create_request("caller", "trace")
    original = await prepare(ledger, parent)
    failed = AsyncMock(side_effect=ProviderInvalidRequestError("rejected locally"))
    with pytest.raises(ProviderInvalidRequestError):
        await original.complete(failed)
    first = ledger.snapshot(parent)[1][0]
    assert first.status == "not_dispatched" and first.evidence["native_usage"] is None
    retry = await prepare(ledger, parent, "retry", original.id)
    await retry.dispatch()
    terminal = await retry.failure(ProviderTimeoutError("fixture timed out after observed usage"), observed=reply())
    assert terminal.evidence.status == "timeout" and terminal.evidence.total == Decimal("0.002")
    assert AttemptEvidence.model_validate(ledger.snapshot(parent)[1][1].evidence) == terminal.evidence


async def test_before_dispatch_database_failure_never_runs_provider(ledger, monkeypatch):
    parent = ledger.create_request("caller", "trace")
    attempt = await prepare(ledger, parent)

    def unavailable(*_args):
        raise OperationalError(None, None, RuntimeError("PRIVATE"))

    monkeypatch.setattr(ledger, "mark_dispatched", unavailable)
    invoke = AsyncMock()
    with pytest.raises(LedgerUnavailableError) as caught:
        await attempt.complete(invoke)
    invoke.assert_not_called()
    assert "PRIVATE" not in caught.value.client_detail
    assert ledger.snapshot(parent)[1][0].status == "prepared"


async def test_post_dispatch_write_failure_preserves_intent_without_retry(ledger, monkeypatch):
    parent = ledger.create_request("caller", "trace")
    attempt = await prepare(ledger, parent)

    def unavailable(*_args):
        raise OperationalError(None, None, RuntimeError("PRIVATE"))

    monkeypatch.setattr(ledger, "finalize", unavailable)
    invoke = AsyncMock(return_value=reply())
    _, result = await attempt.complete(invoke)
    invoke.assert_awaited_once()
    assert not result.persisted
    intent = ledger.snapshot(parent)[1][0]
    assert intent.status == "dispatched" and intent.evidence is None


async def test_cancellation_is_visible_and_preserves_original_cancellation(ledger):
    parent = ledger.create_request("caller", "trace")
    attempt = await prepare(ledger, parent)
    ready = asyncio.Event()

    async def call():
        ready.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(attempt.complete(call))
    await asyncio.wait_for(ready.wait(), timeout=4)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ledger.snapshot(parent)[1][0].status == "cancelled"
