"""Trusted local supervised inference for the B08 request-intelligence contract."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from math import isclose, isfinite, log1p
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from typing import Annotated, Any, Literal, TYPE_CHECKING, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from llm_cost_router.classifier.categorization import Category
from llm_cost_router.classifier.dataset import Complexity, Digest, Slug, read_bounded
from llm_cost_router.classifier.request_features import RequestFeatures, Signal, actionable_directive

if TYPE_CHECKING:
    from llm_cost_router.api.schemas import CompletionRequest

Target = Literal["category", "complexity"]
Candidate = Literal["structured", "text", "combined"]
Status = Literal["disabled", "available", "abstained", "artifact_unavailable", "inference_unavailable"]
Abstention = Literal["no_actionable_text", "below_validation_threshold"]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
MODEL_ROOT = Path("data/classifier/models")
MODEL_FILE = "estimators.joblib"
PREPROCESSING = "b09-sparse-request-v1"
TARGETS: tuple[Target, ...] = ("category", "complexity")
LABELS = {"category": get_args(Category), "complexity": get_args(Complexity)}
_SIGNALS = get_args(Signal)
STRUCTURED_FIELDS = (
    "log_characters", "log_utf8_bytes", "log_estimated_input", "estimate_missing", "log_current_characters",
    "current_missing", "message_count", "user_messages", "assistant_messages", "system_messages",
    "separate_system_instruction", "prior_context", "prior_code", "context_reference", "code_fences",
    "directive_count", "alternatives", "stepwise", "constraints", "technical_depth", "detailed_output",
    "json_format", "table_format", "list_format", "intent_clipped",
    *(f"signal_{signal}" for signal in _SIGNALS),
)
_CATEGORY = TypeAdapter(Category)
_COMPLEXITY = TypeAdapter(Complexity)
_SLUG = TypeAdapter(Slug)


@dataclass(frozen=True)
class ModelInput:
    directive: str
    numeric: tuple[float, ...]


def model_input(request: "CompletionRequest", features: RequestFeatures) -> ModelInput:
    """Reuse B08's features without including its category or complexity decision."""
    f = features
    numbers = (
        log1p(f.characters), log1p(f.utf8_bytes), log1p(f.estimated_input_tokens or 0), f.estimated_input_tokens is None,
        log1p(f.current_characters or 0), f.current_characters is None, f.message_count, f.user_messages,
        f.assistant_messages, f.system_messages, f.separate_system_instruction, f.has_prior_context, f.prior_code,
        f.context_reference, f.code_fences, f.directive_count, f.alternatives, f.stepwise, f.interacting_constraints,
        f.technical_depth, f.detailed_output, "json" in f.output_formats, "table" in f.output_formats,
        "list" in f.output_formats, "intent_window" in f.limitations, *(signal in f.signals for signal in _SIGNALS),
    )
    directive = " ".join(actionable_directive(request)[:1536].split())
    return ModelInput(directive, tuple(map(float, numbers)))


def text_values(rows: list[ModelInput]) -> list[str]:
    return [row.directive for row in rows]


def numeric_values(rows: list[ModelInput]) -> list[tuple[float, ...]]:
    return [row.numeric for row in rows]


def runtime_versions() -> dict[str, str]:
    return {"python": f"{sys.version_info.major}.{sys.version_info.minor}",
            **{p: version(p) for p in ("scikit-learn", "numpy", "scipy", "joblib")}}


class TargetSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate: Candidate
    estimator: Literal["LogisticRegression"] = "LogisticRegression"
    threshold: Probability
    classes: tuple[str, ...]


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    artifact_version: Literal["request-intelligence-bundle-v1"] = "request-intelligence-bundle-v1"
    model_version: Slug
    dataset_version: Literal["b09-synthetic-v1"] = "b09-synthetic-v1"
    dataset_sha256: Digest
    split_sha256: Digest
    artifact_sha256: Digest
    artifact_bytes: Annotated[int, Field(gt=0, le=16_000_000)]
    feature_schema: Literal["request-features-v1"] = "request-features-v1"
    extraction: Literal["directive-prefix-v1"] = "directive-prefix-v1"
    taxonomy: Literal["text-task-v1"] = "text-task-v1"
    complexity_rubric: Literal["annotation-rubric-v1"] = "annotation-rubric-v1"
    preprocessing: Literal["b09-sparse-request-v1"] = PREPROCESSING
    numeric_order: tuple[str, ...]
    runtime: dict[str, str]
    training: dict[str, Any]
    trained_at: str
    evaluation: Literal["evaluation.json"] = "evaluation.json"
    targets: dict[Target, TargetSpec]


class Prediction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Status = "disabled"
    model_version: Slug | None = None
    feature_schema: Literal["request-features-v1"] = "request-features-v1"
    taxonomy: Literal["text-task-v1"] = "text-task-v1"
    category: Category | None = None
    complexity: Complexity | None = None
    category_probability: Probability | None = None
    complexity_probability: Probability | None = None
    category_abstention: Abstention | None = None
    complexity_abstention: Abstention | None = None
    category_disagrees: bool | None = None
    complexity_disagrees: bool | None = None
    uncertainty: bool = False
    heuristic_fallback: bool = False
    latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None

    def diagnostics(self) -> dict:
        return self.model_dump(mode="json", exclude={
            "category_probability", "complexity_probability", "taxonomy",
        }, exclude_none=True)


def ranked_predictions(pipeline, rows: list[ModelInput]) -> list[tuple[str, float]]:
    classes = tuple(map(str, pipeline.classes_))
    values = pipeline.predict_proba(rows)
    if values.shape != (len(rows), len(classes)) or not classes:
        raise ValueError("Unexpected probability output shape.")
    predictions: list[tuple[str, float]] = []
    for row in values:
        if any(not isfinite(v) or not 0 <= v <= 1 for v in row) or not isclose(sum(row), 1.0, abs_tol=1e-6):
            raise ValueError("Invalid estimator probabilities.")
        index = int(row.argmax())
        predictions.append((classes[index], float(row[index])))
    return predictions


def accepted(item: ModelInput, score: float, threshold: float) -> Abstention | None:
    if not any(char.isalnum() for char in item.directive):
        return "no_actionable_text"
    if score < threshold:
        return "below_validation_threshold"
    return None


@dataclass(frozen=True)
class SupervisedClassifier:
    manifest: ArtifactManifest
    estimators: Any

    def predict(
        self, request: "CompletionRequest", features: RequestFeatures, heuristic_category: Category, heuristic_complexity: str,
    ) -> Prediction:
        started = perf_counter_ns()
        item = model_input(request, features)
        if accepted(item, 1.0, 0.0) == "no_actionable_text":
            return Prediction(status="abstained", model_version=self.manifest.model_version, uncertainty=True,
                              heuristic_fallback=True, category_abstention="no_actionable_text",
                              complexity_abstention="no_actionable_text", latency_ms=(perf_counter_ns() - started) / 1e6)
        a, b = [ranked_predictions(self.estimators[target], [item])[0] for target in TARGETS]
        category = _CATEGORY.validate_python(a[0])
        complexity = _COMPLEXITY.validate_python(b[0])
        ca = accepted(item, a[1], self.manifest.targets["category"].threshold)
        cb = accepted(item, b[1], self.manifest.targets["complexity"].threshold)
        return Prediction(
            status="abstained" if ca and cb else "available", model_version=self.manifest.model_version,
            category=category if ca is None else None, complexity=complexity if cb is None else None,
            category_probability=a[1], complexity_probability=b[1], category_abstention=ca, complexity_abstention=cb,
            category_disagrees=category != heuristic_category if ca is None else None,
            complexity_disagrees=complexity != heuristic_complexity if cb is None else None,
            uncertainty=bool(ca or cb or category == "unknown"), heuristic_fallback=bool(ca or cb),
            latency_ms=(perf_counter_ns() - started) / 1e6,
        )


def load_trusted_bundle(root: Path, identity: str) -> SupervisedClassifier:
    """Only use a trusted operator-writable directory. Joblib is executable serialization."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", identity):
        raise ValueError("Invalid local model identity.")
    root = root.resolve()
    folder = (root / identity).resolve()
    if folder.parent != root:
        raise ValueError("Model directory escaped the trusted root.")
    manifest_path, model_path = ((folder / name).resolve() for name in ("manifest.json", MODEL_FILE))
    if any(path.parent != folder for path in (manifest_path, model_path)):
        raise ValueError("Model files escaped the trusted folder.")

    manifest = ArtifactManifest.model_validate_json(read_bounded(manifest_path, 128_000))
    if manifest.model_version != identity or manifest.numeric_order != STRUCTURED_FIELDS or manifest.runtime != runtime_versions():
        raise ValueError("Incompatible model identity, feature order or runtime.")
    if set(manifest.targets) != set(TARGETS) or any(
        manifest.targets[target].classes != tuple(sorted(LABELS[target])) for target in TARGETS
    ):
        raise ValueError("Incompatible target labels.")
    payload = read_bounded(model_path, manifest.artifact_bytes)
    if len(payload) != manifest.artifact_bytes or sha256(payload).hexdigest() != manifest.artifact_sha256:
        raise ValueError("Model bytes do not match the manifest.")

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    estimators = joblib.load(BytesIO(payload))
    if type(estimators) is not dict or set(estimators) != set(TARGETS):
        raise ValueError("Invalid estimator bundle.")
    for target, estimator in estimators.items():
        if not isinstance(estimator, Pipeline) or not isinstance(estimator.named_steps.get("classifier"), LogisticRegression):
            raise ValueError("Unexpected estimator type.")
        if tuple(map(str, estimator.classes_)) != manifest.targets[target].classes:
            raise ValueError("Estimator classes disagree with the manifest.")
    return SupervisedClassifier(manifest, estimators)


def load_shadow(root: Path, identity: str) -> SupervisedClassifier | None:
    """An unavailable artifact leaves the existing heuristic analysis usable."""
    try:
        return load_trusted_bundle(root, _SLUG.validate_python(identity))
    except Exception:
        # Installed dependencies and trusted local files can fail in several ways.
        # Startup never logs arbitrary deserialization exceptions or filesystem paths.
        return None
