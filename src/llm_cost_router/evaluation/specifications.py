"""Static metric selection metadata shared by validation and dispatch."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Specification:
    references: frozenset[str] | None
    semantics: str


RULES = MappingProxyType({
    "exact": Specification(frozenset({"text"}), "whole_answer_match"),
    "classification": Specification(frozenset({"text"}), "expected_label_match"),
    "numeric": Specification(frozenset({"number"}), "numeric_and_unit_correctness"),
    "extraction": Specification(frozenset({"items"}), "item_precision_recall_f1"),
    "token_f1": Specification(frozenset({"text"}), "lexical_multiset_overlap"),
    "rouge_l": Specification(frozenset({"text"}), "lexical_lcs_f1"),
    "json_syntax": Specification(None, "strict_raw_json_syntax"),
    "json_structure": Specification(frozenset({"json"}), "required_and_optional_field_structure"),
    "json_content": Specification(frozenset({"json"}), "strict_typed_reference_content"),
    "constraints": Specification(None, "literal_constraint_compliance"),
    "python_static": Specification(frozenset({"python"}), "static_syntax_and_signature"),
    "semantic": Specification(None, "semantic_correctness_unsupported"),
    "functional": Specification(None, "runtime_correctness_unsupported"),
})
