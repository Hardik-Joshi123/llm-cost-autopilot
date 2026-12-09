"""Data-only JSON, literal constraints and static Python evaluation."""

import ast
import re
import unicodedata
from typing import Any

from llm_cost_router.evaluation.contracts import Check, CodeReference, EvaluationInput, JSONReference, MetricResult, MetricSpec, Versioned
from llm_cost_router.evaluation.engine import Unmeasurable
from llm_cost_router.evaluation.parsing import InputLimit, json_kind, same_json, structured
from llm_cost_router.evaluation.text_metrics import binary, words

MAX_CODE = 10_000
MAX_AST_NODES = 512
_LIST = re.compile(r"^ {0,3}(?:[-*+]|\d{1,3}[.)])[ \t]+\S", re.MULTILINE)
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")


def _json_checks(reference: JSONReference, result: Any, expected: Any) -> tuple[Check, ...]:
    root_ok = json_kind(result) == reference.root
    checks = [Check(id="root_type", passed=root_ok)]
    if not root_ok:
        return tuple(checks)
    if isinstance(result, list):
        checks.append(Check(id="array_length", passed=len(result) == len(expected)))
        checks.append(Check(id="array_types", passed=all(json_kind(a) == json_kind(b) for a, b in zip(result, expected))))
    elif isinstance(result, dict):
        for index, item in enumerate(reference.fields):
            # Do not echo data keys in a public metric result.
            has_key = item.key in result
            if item.required:
                checks.append(Check(id=f"field-{index}-present", passed=has_key))
            if has_key:
                checks.append(Check(id=f"field-{index}-type", passed=json_kind(result[item.key]) == item.type))
        allowed_keys = {field.key for field in reference.fields} if reference.fields else set(expected)
        if not reference.allow_extra:
            checks.append(Check(id="additional_properties", passed=result.keys() <= allowed_keys))
    return tuple(checks)


def json_metric(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    expected = None
    if spec.id != "json_syntax":
        assert isinstance(reference, JSONReference)
        try:
            expected = structured(reference.expected)
        except ValueError:
            raise Unmeasurable("invalid_reference", "json_reference_invalid") from None
        if json_kind(expected) != reference.root:
            raise Unmeasurable("invalid_reference", "json_reference_root_invalid")
    try:
        actual = structured(request.answer)
    except InputLimit:
        raise Unmeasurable("limited", "json_input_limit") from None
    except ValueError as exc:
        return binary(spec, identity, (Check(id=str(exc), passed=False),))
    if spec.id == "json_syntax":
        return binary(spec, identity, (Check(id="raw_json_valid", passed=True),),
                      limitations=("structure_and_content_not_established",))
    assert isinstance(reference, JSONReference)
    if spec.id == "json_structure":
        return binary(spec, identity, _json_checks(reference, actual, expected), limitations=("content_not_established",))
    if reference.allow_extra and isinstance(actual, dict) and isinstance(expected, dict):
        actual = {key: value for key, value in actual.items() if key in expected}
    return binary(spec, identity, (Check(id="typed_reference_values", passed=same_json(actual, expected)),))


def constraints(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    checks = []
    if not request.case.rubric.constraints:
        raise Unmeasurable("invalid_reference", "constraints_missing")
    answer = unicodedata.normalize("NFC", request.answer)
    folded = answer.casefold()
    word_count = len(words(answer))
    headings = set()
    for line in folded.splitlines():
        if match := _HEADING.fullmatch(line):
            headings.add(match[1].strip())
        elif line.endswith(":"):
            headings.add(line[:-1].strip())
    for rule in request.case.rubric.constraints:
        if isinstance(rule.target, int):
            passed = {
                "min_words": word_count >= rule.target,
                "max_words": word_count <= rule.target,
                "list_count": len(_LIST.findall(answer)) == rule.target,
            }[rule.kind]
        else:
            wanted = unicodedata.normalize("NFC", rule.target).casefold()
            if rule.kind == "heading":
                passed = wanted in headings
            else:
                present = re.search(r"(?<!\w)" + re.escape(wanted) + r"(?!\w)", folded) is not None
                passed = present == (rule.kind == "required_term")
        checks.append(Check(id=rule.id, passed=passed))
    return binary(spec, identity, checks, limitations=("mechanical_compliance_only",))


def python_static(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    reference = request.case.reference
    assert isinstance(reference, CodeReference)
    text = request.answer
    if len(text) > MAX_CODE:
        raise Unmeasurable("limited", "python_source_limit")
    try:
        # AST construction does not import or execute any generated statement.
        parsed = ast.parse(text)
    except (SyntaxError, UnicodeError, ValueError):
        return binary(spec, identity, (Check(id="python_syntax", passed=False),),
                      limitations=("functional_correctness_unavailable",))
    except RecursionError:
        raise Unmeasurable("limited", "python_parser_depth") from None
    for count, _ in enumerate(ast.walk(parsed), 1):
        if count > MAX_AST_NODES:
            raise Unmeasurable("limited", "python_ast_node_limit")
    definitions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == reference.function]
    signature = False
    if len(definitions) == 1:
        args = definitions[0].args
        signature = (not args.posonlyargs and not args.kwonlyargs and args.vararg is None and args.kwarg is None
                     and not args.defaults and tuple(arg.arg for arg in args.args) == reference.parameters)
    return binary(spec, identity, (Check(id="python_syntax", passed=True), Check(id="function_signature", passed=signature)),
                  limitations=("functional_correctness_unavailable",))


def unsupported(request: EvaluationInput, spec: MetricSpec, identity: Versioned) -> MetricResult:
    raise Unmeasurable("unsupported", "functional_requires_safe_execution" if spec.id == "functional" else "semantic_unmeasured")
