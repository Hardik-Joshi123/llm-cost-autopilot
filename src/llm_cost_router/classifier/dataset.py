"""Validated synthetic request corpus, grouped split and bounded overlap audit."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Annotated, Literal, Self, get_args
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_cost_router.api.schemas import CompletionRequest
from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.request_features import actionable_text

DATASET_VERSION = "b09-synthetic-v1"
SEED = 20261203
Complexity = Literal["low", "medium", "high"]
Language = Literal["en", "hi-latn", "hi", "es", "mixed"]
Tag = Literal["quoted", "context", "long_simple", "short_difficult", "synthesis", "override", "alternative", "ambiguous"]
Split = Literal["train", "validation", "test"]
PARTITIONS: tuple[Split, ...] = ("train", "validation", "test")
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_DATA_LIMIT = 4 * 1024 * 1024


class Example(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: Slug
    group: Slug
    request: CompletionRequest
    category: Category
    complexity: Complexity | None
    language: Language
    secondary: tuple[Category, ...] = ()
    tags: tuple[Tag, ...] = ()
    mixed: bool = False
    ambiguous: bool = False
    dataset_version: Literal["b09-synthetic-v1"] = DATASET_VERSION
    provenance: Literal["codex-synthetic-author-v1"]

    @model_validator(mode="after")
    def valid_annotation(self) -> Self:
        if (self.category == "unknown") != (self.complexity is None):
            raise ValueError("Unknown tasks require a missing complexity annotation.")
        if self.category == "unknown" and (not self.ambiguous or self.secondary):
            raise ValueError("An unknown task must be ambiguous and cannot have secondary labels.")
        if self.category in self.secondary or "unknown" in self.secondary or len(set(self.secondary)) != len(self.secondary):
            raise ValueError("Invalid secondary annotation.")
        if len(self.tags) != len(set(self.tags)) or self.mixed != bool(self.secondary and "alternative" not in self.tags):
            raise ValueError("Inconsistent mixed annotation or duplicate tags.")
        if "alternative" in self.tags and (not self.ambiguous or not self.secondary):
            raise ValueError("An alternative requires distinct candidates and ambiguity.")
        return self


class SplitManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset_version: Literal["b09-synthetic-v1"] = DATASET_VERSION
    dataset_sha256: Digest
    seed: int = SEED
    method: Literal["sorted-hash-category-groups-v1"] = "sorted-hash-category-groups-v1"
    groups: dict[Slug, Split]


def read_bounded(path: Path, limit: int = _DATA_LIMIT) -> bytes:
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Dataset or artifact size limit exceeded.")
    return data


def json_bytes(record: object) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def dataset_bytes(examples: Iterable[Example]) -> bytes:
    return "".join(item.model_dump_json(exclude_none=False) + "\n" for item in examples).encode("utf-8")


def load_dataset(path: Path) -> tuple[tuple[Example, ...], str]:
    data = read_bounded(path)
    lines = data.splitlines()
    if not lines or len(lines) > 4096:
        raise ValueError("Dataset must contain between 1 and 4096 examples.")
    return tuple(Example.model_validate_json(line) for line in lines), sha256(data).hexdigest()


def _normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def _content(request: CompletionRequest) -> str:
    parts = [request.system_instruction or ""]
    if request.messages:
        parts.extend(f"{m.role.value}:{m.content.strip()}" for m in request.messages)
    else:
        parts.append(f"user:{(request.prompt or '').strip()}")
    return _normalized("\n".join(parts))


def _shingles(content: str) -> set[str]:
    text = content[:4096]
    return {text[i:i + 4] for i in range(len(text) - 3)}


def _near_pairs(sources: Sequence[tuple[str, str]]) -> Iterable[tuple[str, str]]:
    # Jaccard prefix filter with a shared lexicographic token ordering. An audit
    # that exceeds its candidate budget fails closed rather than dropping pairs.
    postings: dict[str, list[int]] = defaultdict(list)
    observed: list[set[str]] = []
    candidate_checks = 0
    for index, (identity, content) in enumerate(sources):
        shingles = _shingles(content)
        ordered = sorted(shingles)
        if len(shingles) >= 12:
            required = (86 * len(shingles) + 99) // 100
            prefix = ordered[:len(shingles) - required + 1]
            candidates = {j for key in prefix for j in postings[key]}
            candidate_checks += len(candidates)
            if candidate_checks > 150_000:
                raise ValueError("Similarity candidate budget exceeded.")
            for j in sorted(candidates):
                older = observed[j]
                if 100 * min(len(older), len(shingles)) < 86 * max(len(older), len(shingles)):
                    continue
                common = len(older & shingles)
                if 100 * common >= 86 * (len(older) + len(shingles) - common):
                    yield sources[j][0], identity
            for key in prefix:
                postings[key].append(index)
        observed.append(shingles)


def audit(examples: Sequence[Example], protected: Sequence[CompletionRequest]) -> dict[str, int]:
    if len({item.id for item in examples}) != len(examples):
        raise ValueError("Duplicate sample IDs.")
    content_keys: dict[str, Example] = {}
    template_groups: dict[str, str] = {}
    group_by_id = {item.id: item.group for item in examples}
    contents: list[tuple[str, str]] = []
    protected_keys = {_content(item) for item in protected}
    protected_directives = {_normalized(actionable_text(item) or "") for item in protected}
    for row in examples:
        key = _content(row.request)
        directive = _normalized(actionable_text(row.request) or "")
        if key in protected_keys or (directive and directive in protected_directives):
            raise ValueError(f"Protected benchmark overlap for {row.id}.")
        if earlier := content_keys.get(key):
            code = "Conflicting labels" if (row.category, row.complexity, row.secondary, row.mixed, row.ambiguous) != (
                earlier.category, earlier.complexity, earlier.secondary, earlier.mixed, earlier.ambiguous,
            ) else "Duplicate request"
            raise ValueError(f"{code} for {row.id} and {earlier.id}.")
        content_keys[key] = row
        template = re.sub(r"\d+", "#", key)
        if template_groups.setdefault(template, row.group) != row.group:
            raise ValueError(f"Numeric variant in a different group for {row.id}.")
        contents.append((row.id, key))
    protected_entries = [(f"reference:{i}", key) for i, key in enumerate(sorted(protected_keys))]
    near = 0
    for left, right in _near_pairs([*protected_entries, *contents]):
        if right.startswith("reference:"):
            continue
        if left.startswith("reference:"):
            raise ValueError(f"Protected benchmark near-overlap for {right}.")
        if group_by_id[left] != group_by_id[right]:
            raise ValueError(f"Near-duplicate requests in different groups for {left} and {right}.")
        near += 1
    # Compare only the small, separately bounded protected directive cohort
    # against current turns, so conversational padding cannot hide its reuse.
    protected_sets = [_shingles(text) for text in protected_directives if text]
    for row in examples:
        shingles = _shingles(_normalized(actionable_text(row.request) or ""))
        if len(shingles) >= 12 and any(
            100 * len(shingles & reference) >= 86 * len(shingles | reference) for reference in protected_sets
        ):
            raise ValueError(f"Protected benchmark directive near-overlap for {row.id}.")
    return {"exact_duplicates": 0, "conflicts": 0, "within_group_near_pairs": near, "protected_matches": 0,
            "protected_requests": len(protected)}


def split_dataset(examples: Sequence[Example], dataset_sha256: str, seed: int = SEED) -> SplitManifest:
    groups: dict[str, Counter[Category]] = defaultdict(Counter)
    for row in examples:
        groups[row.group][row.category] += 1
    strata: dict[Category, list[str]] = defaultdict(list)
    for group, labels in groups.items():
        primary = min(labels, key=lambda label: (-labels[label], label))
        strata[primary].append(group)
    assignments: dict[str, Split] = {}
    for families in strata.values():
        order = sorted(families, key=lambda group: sha256(f"{seed}:{group}".encode()).digest())
        n_dev = max(1, round(len(order) / 5)) if len(order) >= 3 else 0
        for i, group in enumerate(order):
            assignments[group] = "test" if i < n_dev else "validation" if i < 2 * n_dev else "train"
    return SplitManifest(dataset_sha256=dataset_sha256, seed=seed, groups=assignments)


def partition(
    examples: Sequence[Example], split: SplitManifest, dataset_sha256: str,
) -> dict[Split, list[Example]]:
    if split.dataset_sha256 != dataset_sha256 or set(split.groups) != {row.group for row in examples}:
        raise ValueError("Split manifest does not match the dataset.")
    result: dict[Split, list[Example]] = {name: [] for name in PARTITIONS}
    for row in examples:
        result[split.groups[row.group]].append(row)
    if any(not rows for rows in result.values()):
        raise ValueError("Every split must contain independent examples.")
    return result


def distribution(rows: Sequence[Example]) -> dict:
    return {
        "examples": len(rows), "groups": len({row.group for row in rows}),
        "category": dict(Counter(row.category for row in rows)),
        "complexity": dict(Counter(row.complexity or "unlabelable" for row in rows)),
        "language": dict(Counter(row.language for row in rows)),
        "form": dict(Counter("messages" if row.request.messages else "prompt" for row in rows)),
        "mixed": sum(row.mixed for row in rows), "ambiguous": sum(row.ambiguous for row in rows),
        "tags": dict(Counter(tag for row in rows for tag in row.tags)),
    }


def coverage_flags(rows: Sequence[Example]) -> dict:
    categories = Counter(row.category for row in rows)
    by_language: dict[Language, Counter[Category]] = defaultdict(Counter)
    for row in rows:
        by_language[row.language][row.category] += 1
    return {
        "missing_categories": sorted(set(get_args(Category)) - categories.keys()),
        "category_imbalance_at_least_three_to_one": bool(categories and max(categories.values()) >= 3 * min(categories.values())),
        "concentrated_languages": sorted(language for language, counts in by_language.items()
                                         if counts.total() >= 3 and 5 * max(counts.values()) >= 4 * counts.total()),
    }


def parse_source(contents: str) -> tuple[Example, ...]:
    source_line = re.compile(r"^([lmh?])(?:\[([^\]]+)\])? (.+)$")
    roles = {"U": "user", "A": "assistant", "S": "system"}
    examples = []
    primary = ""
    for line in contents.splitlines():
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            primary = line[1:-1]
            continue
        if (match := source_line.fullmatch(line)) is None or not primary:
            raise ValueError("Invalid authored example record.")
        mark, meta, payload = match.groups()
        options = (meta or "").split(",")
        language = next((opt for opt in options if opt in ("en", "hi-latn", "hi", "es", "mixed")), "en")
        secondary = [opt.removeprefix("secondary=") for opt in options if opt.startswith("secondary=")]
        group = next((opt.removeprefix("group=") for opt in options if opt.startswith("group=")), None)
        tags = [opt for opt in options if opt and opt != language and not opt.startswith(("secondary=", "group="))]
        if payload.startswith("M:"):
            request: dict = {"messages": []}
            for segment in payload[2:].split(" || "):
                role, content = segment.split(">", 1)
                if role == "I":
                    request["system_instruction"] = content.replace(r"\n", "\n")
                else:
                    if role not in roles:
                        raise ValueError("Invalid authored conversation role.")
                    request["messages"].append({"role": roles[role], "content": content.replace(r"\n", "\n")})
        else:
            request = {"prompt": payload.replace(r"\n", "\n")}
        body = CompletionRequest.model_validate(request)
        identity = sha256(_content(body).encode()).hexdigest()[:20]
        examples.append(Example.model_validate({
            "id": f"sample-{identity}", "group": group or f"family-{identity}", "request": body,
            "category": primary, "complexity": {"l": "low", "m": "medium", "h": "high", "?": None}[mark],
            "language": language, "secondary": secondary, "tags": tags,
            "provenance": "codex-synthetic-author-v1", "mixed": bool(secondary and "alternative" not in tags),
            "ambiguous": primary == "unknown" or any(tag in tags for tag in ("ambiguous", "alternative")),
        }))
    return tuple(sorted(examples, key=lambda row: row.id))
