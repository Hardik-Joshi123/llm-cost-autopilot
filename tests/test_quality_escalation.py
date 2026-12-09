from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.analysis import analyze_request
from llm_cost_router.evaluation.judge import deployment
from llm_cost_router.evaluation.thresholds import QualityDecision
from llm_cost_router.providers.interface import ProviderRequest
from llm_cost_router.verification.escalation import AnswerIdentity, plan_escalation
from llm_cost_router.verification.recovery_policy import RecoveryPolicy
from llm_cost_router.verification.replacement import select_response
from test_judge_evaluation import environment


def verdict(status):
    return QualityDecision(status=status, reason="controlled")


def build(*, published="undelivered", status="failed", policy=None, priced=True,
          explicit=None, used=0, current="completed", request=None):
    env = environment(pricing=priced)
    policy = policy or RecoveryPolicy(id="test-policy", candidates=("gpt-4o",))
    request = request or CompletionRequest(prompt="What is half of four?")
    constructed = ProviderRequest(model="gpt-4o-mini", prompt=request.prompt, messages=request.messages,
                                  system_instruction=request.system_instruction, max_tokens=request.max_tokens,
                                  temperature=request.temperature, stop_sequences=request.stop_sequences,
                                  request_id=uuid4().hex, trace_id=uuid4().hex)
    original = AnswerIdentity(attempt_id=uuid4(), alias="gpt-4o-mini",
                              requested=deployment(env.models["gpt-4o-mini"]), outcome=current)
    return plan_escalation(policy, env, request, constructed, original, verdict(status), accounting_id=uuid4(),
                           features=analyze_request(request).features, delivery=published, used_operations=used,
                           explicit_model=explicit)


@pytest.mark.parametrize(("status", "delivery", "outcome", "reason"), [
    ("passed", "undelivered", "completed", "quality_trigger_absent"),
    ("not_evaluated", "undelivered", "completed", "quality_trigger_absent"),
    ("not_applicable", "undelivered", "completed", "quality_trigger_absent"),
    ("indeterminate", "undelivered", "completed", "indeterminate_trigger_disabled"),
    ("failed", "json_sent", "completed", "original_delivery_started"),
    ("failed", "sse_partial", "completed", "original_delivery_started"),
    ("failed", "undelivered", "blocked", "original_generation_ineligible"),
])
def test_quality_and_delivery_states_do_not_create_attempts(status, delivery, outcome, reason):
    plan = build(published=delivery, current=outcome, status=status)
    assert plan.evidence.reason == reason and plan.request is None


def test_preserved_request_and_ordered_candidate_fallback_during_planning_only():
    policy = RecoveryPolicy(id="ordered", candidates=("gpt-4o-mini", "claude-sonnet-5", "gpt-4o"))
    body = CompletionRequest.model_validate({
        "messages": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "past"},
                     {"role": "user", "content": "latest"}],
        "system_instruction": "Test instruction", "temperature": 0, "max_tokens": 23, "stop_sequences": ["END"],
    })
    plan = build(request=body, policy=policy)
    assert plan.evidence.state == "planned" and plan.model.id == "gpt-4o"
    assert [row.alias for row in plan.evidence.candidates] == list(policy.candidates)
    assert "same_deployment" in plan.evidence.candidates[0].reasons
    assert "cross_provider_disabled" in plan.evidence.candidates[1].reasons
    assert any("temperature" in value or "capability" in value for value in plan.evidence.candidates[1].reasons)
    assert plan.request.messages == body.messages and plan.request.system_instruction == body.system_instruction
    assert plan.request.max_tokens == 23 and plan.request.temperature == 0 and plan.request.stop_sequences == ["END"]
    assert not plan.request.metadata and not plan.request.extra_params


def test_required_config_and_cost_ceiling_and_operation_limits():
    with pytest.raises(ValidationError):
        RecoveryPolicy(id="invalid", required=True)
    with pytest.raises(ValidationError):
        RecoveryPolicy(id="invalid", candidates=("gpt-4o", "gpt-4o"))
    assert build(explicit="gpt-4o-mini").evidence.reason == "explicit_model_cannot_be_substituted"
    assert build(used=2).evidence.reason == "recovery_operation_limit"
    quote = build(priced=False)
    assert quote.evidence.candidates[0].reasons == ("incremental_estimate_unknown",)
    allow = RecoveryPolicy(id="manual", candidates=("gpt-4o",), unknown_cost="allow", allow_indeterminate=True)
    assert build(priced=False, status="indeterminate", policy=allow).evidence.state == "planned"
    cap = allow.model_copy(update={"ceiling_usd": Decimal(0)})
    assert build(policy=cap).evidence.candidates[0].reasons == ("incremental_ceiling_exceeded",)
    context = allow.model_copy(update={"allow_context_unknown": False})
    assert "context_limit_unknown" in build(policy=context).evidence.candidates[0].reasons


@pytest.mark.parametrize(("original", "alternative", "reason", "chosen"), [
    ("passed", "passed", "original_quality_passed", "original_retained"),
    ("failed", "passed", "alternative_satisfies_compatible_requirements", "alternative_selected"),
    ("failed", "failed", "alternative_quality_unsatisfied", "withheld"),
    ("failed", "indeterminate", "alternative_quality_unsatisfied", "withheld"),
    ("indeterminate", "passed", "replacement_not_authorized", "withheld"),
    ("indeterminate", "failed", "alternative_quality_unsatisfied", "withheld"),
    ("indeterminate", "indeterminate", "alternative_quality_unsatisfied", "withheld"),
    ("not_evaluated", "passed", "replacement_not_authorized", "withheld"),
])
def test_replacement_matrix(original, alternative, reason, chosen):
    answer = build().evidence.original
    other = answer.model_copy(update={"attempt_id": uuid4()})
    policy = RecoveryPolicy(id="strict", required=True, stream="reject", failure="withhold")
    result = select_response(policy, answer, verdict(original), alternative=other,
                             alternative_quality=verdict(alternative), compatible=True)
    assert (result.reason, result.disposition) == (reason, chosen)
    delivered = select_response(policy, answer, verdict(original), alternative=other,
                                alternative_quality=verdict(alternative), compatible=True, delivery="sse_partial")
    assert delivered.disposition == "already_delivered" and delivered.selected == answer
