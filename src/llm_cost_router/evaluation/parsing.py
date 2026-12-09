"""Bounded data-only parsing shared by case validation and evaluation."""

from decimal import Decimal
from fractions import Fraction
import json
import re
from typing import Any

MAX_JSON_DEPTH = 16
MAX_JSON_CHARS = 16_384
MAX_JSON_NODES = 512
_DIGITS = r"(?:[0-9]{1,40}(?:\.[0-9]{0,40})?|\.[0-9]{1,40})"
_DEC = rf"[+-]?{_DIGITS}(?:[eE][+-]?[0-9]{{1,3}})?"
_NUMERIC = re.compile(rf"(?P<first>{_DEC})(?:/(?P<second>{_DEC}))?(?:[ \t]+(?P<unit>[^\s]+))?\Z")
_NUMBER_TOKEN = re.compile(rf"(?<![\w.]){_DEC}(?:/{_DEC})?(?![\w.])")
_JSON_QUOTED_OR_BRACKET = re.compile(r'"(?:[^"\\]|\\.)*"|["{}\[\]]', re.DOTALL)


class InputLimit(ValueError):
    """Configured parsing work bound exceeded."""


def _decimal(text: str) -> Decimal:
    if len(text) > 85:
        raise InputLimit("numeric_precision")
    value = Decimal(text)
    if not value.is_finite():
        raise ValueError("nonfinite")
    if abs(int(value.as_tuple().exponent)) > 100 or abs(value.adjusted()) > 100:
        raise InputLimit("numeric_exponent")
    return value


def numeric(text: str) -> tuple[Fraction, str | None]:
    if len(text) > 256:
        raise InputLimit("numeric_size")
    match = _NUMERIC.fullmatch(text.strip())
    if match is None:
        ambiguous = len(_NUMBER_TOKEN.findall(text)) > 1
        raise ValueError("numeric_ambiguous" if ambiguous else "numeric_format")
    first, second, unit = match.groups()
    if unit is not None and _NUMBER_TOKEN.fullmatch(unit):
        raise ValueError("numeric_ambiguous")
    result = Fraction(_decimal(first))
    if second is not None:
        divisor = Fraction(_decimal(second))
        if not divisor:
            raise ValueError("numeric_zero_denominator")
        result /= divisor
    return result, unit


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("json_duplicate_key")
        result[key] = value
    return result


def _constant(_: str) -> Any:
    raise ValueError("json_nonfinite")


def _json_depth(text: str) -> None:
    depth = 0
    for match in _JSON_QUOTED_OR_BRACKET.finditer(text):
        token = match.group()
        if token == '"':
            raise ValueError("json_malformed")
        if token in ("{", "["):
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise InputLimit("json_depth")
        elif token in ("}", "]"):
            depth -= 1
            if depth < 0:
                break


def structured(text: str) -> Any:
    if len(text) > MAX_JSON_CHARS:
        raise InputLimit("json_size")
    _json_depth(text)
    try:
        value = json.loads(text, object_pairs_hook=_unique, parse_float=_decimal, parse_int=_decimal, parse_constant=_constant)
    except json.JSONDecodeError:
        raise ValueError("json_malformed") from None
    remaining = [value]
    count = 0
    while remaining:
        item = remaining.pop()
        count += 1
        if count > MAX_JSON_NODES:
            raise InputLimit("json_nodes")
        if isinstance(item, list):
            remaining.extend(item)
        elif isinstance(item, dict):
            remaining.extend(item.values())
    return value


def json_kind(value: object) -> str:
    # bool is intentionally distinct from a JSON number.
    types = {dict: "object", list: "array", str: "string", Decimal: "number", bool: "boolean", type(None): "null"}
    return types[type(value)]


def same_json(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_json(item, right[key]) for key, item in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same_json(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)
