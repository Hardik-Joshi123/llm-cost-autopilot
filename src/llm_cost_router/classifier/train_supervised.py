"""Training-only pipelines, validation selection and held-out evaluation."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from time import perf_counter_ns
from typing import Annotated
import warnings

import joblib
from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from llm_cost_router.classifier.analysis import analyze_request
from llm_cost_router.classifier.dataset import Example, SEED, Slug
from llm_cost_router.classifier.request_features import extract_features
from llm_cost_router.classifier.supervised import (
    LABELS, STRUCTURED_FIELDS, TARGETS, ArtifactManifest, Candidate, ModelInput, Target, accepted, model_input,
    numeric_values, ranked_predictions, runtime_versions, text_values,
)

CANDIDATES: tuple[Candidate, ...] = ("structured", "text", "combined")
ABSTAIN = "abstained"
ORDINAL = {"low": 0, "medium": 1, "high": 2}


class TrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model_version: Slug = "b09-v1"
    seed: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)] = SEED
    vocabulary: Annotated[int, Field(strict=True, ge=100, le=6000)] = 3000
    max_iter: Annotated[int, Field(strict=True, ge=10, le=2000)] = 1200
    tolerance: Annotated[float, Field(gt=0, le=0.01, allow_inf_nan=False)] = 0.001
    regularization_c: Annotated[float, Field(gt=0, le=10, allow_inf_nan=False)] = 2.0


def pipeline(candidate: Candidate, target: Target, config: TrainingConfig) -> Pipeline:
    structured = Pipeline([
        ("select", FunctionTransformer(numeric_values, validate=False)),
        ("scale", StandardScaler(with_mean=False)),
        ("sparse", FunctionTransformer(csr_matrix, validate=False)),
    ])
    text = Pipeline([
        ("select", FunctionTransformer(text_values, validate=False)),
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=config.vocabulary,
                                 min_df=1, sublinear_tf=True)),
    ])
    transformers = [("structured", structured), ("text", text)] if candidate == "combined" else [
        ("structured", structured) if candidate == "structured" else ("text", text),
    ]
    return Pipeline([
        ("features", FeatureUnion(transformers, n_jobs=1)),
        ("classifier", LogisticRegression(
            solver="lbfgs", C=config.regularization_c, max_iter=config.max_iter, tol=config.tolerance, random_state=config.seed,
            class_weight="balanced" if target == "complexity" else None,
        )),
    ])


def target_label(row: Example, target: Target) -> str | None:
    return row.category if target == "category" else row.complexity


def measures(target: Target, truth: Sequence[str | None], predicted: Sequence[str]) -> dict:
    pairs = [(actual, pred) for actual, pred in zip(truth, predicted, strict=True) if actual is not None]
    unlabelable = len(truth) - len(pairs)
    if not pairs:
        return {"eligible": 0, "unlabelable": unlabelable, "accuracy": None, "macro_f1": None, "coverage": None,
                "predictions_on_unlabelable": sum(pred != ABSTAIN for y, pred in zip(truth, predicted, strict=True) if y is None)}
    y, p = list(zip(*pairs, strict=True))
    labels = [label for label in LABELS[target] if label in y]
    precision, recall, f1, support = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    accepted_pairs = [(actual, pred) for actual, pred in pairs if pred in LABELS[target]]
    matrix_labels = [*LABELS[target], ABSTAIN]
    data = {
        "eligible": len(pairs), "unlabelable": unlabelable, "predictions": len(accepted_pairs),
        "abstentions": len(pairs) - len(accepted_pairs), "coverage": len(accepted_pairs) / len(pairs),
        "predictions_on_unlabelable": sum(pred in LABELS[target] for y, pred in zip(truth, predicted, strict=True) if y is None),
        "accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(recall.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "selective_accuracy": (sum(a == b for a, b in accepted_pairs) / len(accepted_pairs) if accepted_pairs else None),
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                              "support": int(support[i])} for i, label in enumerate(labels)},
        "matrix_labels": matrix_labels, "confusion_matrix": confusion_matrix(y, p, labels=matrix_labels).tolist(),
    }
    if target == "complexity":
        data["ordinal_mae"] = (sum(abs(ORDINAL[a] - ORDINAL[b]) for a, b in accepted_pairs) / len(accepted_pairs)
                               if accepted_pairs else None)
        data["low_to_high"] = accepted_pairs.count(("low", "high"))
        data["high_to_low"] = accepted_pairs.count(("high", "low"))
    return data


def decisions(rows: list[ModelInput], ranked: list[tuple[str, float]], threshold: float) -> list[str]:
    return [label if accepted(row, score, threshold) is None else ABSTAIN
            for row, (label, score) in zip(rows, ranked, strict=True)]


def _threshold(target: Target, rows: list[ModelInput], ranked: list[tuple[str, float]], y: list[str | None]) -> tuple[float, list[dict]]:
    thresholds = (0.12, 0.20, 0.30, 0.40, 0.55) if target == "category" else (0.35, 0.45, 0.55, 0.65, 0.75)
    results = []
    for threshold in thresholds:
        result = measures(target, y, decisions(rows, ranked, threshold))
        results.append({"threshold": threshold, **{k: result[k] for k in ("coverage", "selective_accuracy", "macro_f1")}})
    candidates = [item for item in results if item["coverage"] >= 0.60]
    if candidates:
        chosen = max(candidates, key=lambda item: (item["selective_accuracy"], item["coverage"], -item["threshold"]))
    else:
        chosen = results[0]
    return chosen["threshold"], results


def _prepared(rows: Sequence[Example]) -> list[ModelInput]:
    return [model_input(row.request, extract_features(row.request)) for row in rows]


_SLICES: dict[str, Callable[[Example], bool]] = {
    "english": lambda row: row.language == "en", "multilingual_or_mixed": lambda row: row.language != "en",
    "devanagari_hindi": lambda row: row.language == "hi", "romanized_hindi": lambda row: row.language == "hi-latn",
    "spanish": lambda row: row.language == "es", "mixed_language": lambda row: row.language == "mixed",
    "prompt_only": lambda row: row.request.prompt is not None, "structured_conversations": lambda row: bool(row.request.messages),
    "context_followups": lambda row: "context" in row.tags, "long_simple": lambda row: "long_simple" in row.tags,
    "short_difficult": lambda row: "short_difficult" in row.tags, "mixed_tasks": lambda row: row.mixed,
    "alternative_tasks": lambda row: "alternative" in row.tags, "quoted_commands": lambda row: "quoted" in row.tags,
    "ambiguous_or_unknown": lambda row: row.ambiguous or row.category == "unknown",
    "override_text": lambda row: "override" in row.tags,
}


def _slice_metrics(target: Target, examples: Sequence[Example], truth: list[str | None], predictions: dict[str, list[str]]) -> dict:
    results = {}
    for name, condition in _SLICES.items():
        indexes = [i for i, row in enumerate(examples) if condition(row)]
        result = {"support": len(indexes)}
        for method, output in predictions.items():
            summary = measures(target, [truth[i] for i in indexes], [output[i] for i in indexes])
            result[method] = {key: summary[key] for key in ("eligible", "accuracy", "macro_f1", "coverage")}
        results[name] = result
    return results


def train(
    partitions: dict, config: TrainingConfig,
) -> tuple[dict[Target, Pipeline], dict]:
    """Fit strictly on train, freeze model and threshold using validation, then open test."""
    started = perf_counter_ns()
    train_rows, validation, held = (partitions[phase] for phase in ("train", "validation", "test"))
    inputs = _prepared(train_rows)
    valid_inputs = _prepared(validation)
    final: dict[Target, Pipeline] = {}
    selectors = {}
    references = {}
    results: dict = {"train": len(train_rows), "validation": len(validation), "test": len(held), "targets": {}}

    with threadpool_limits(limits=1):
        for target in TARGETS:
            labels = [target_label(row, target) for row in train_rows]
            fit_rows, fit_labels = zip(*[(row, label) for row, label in zip(inputs, labels, strict=True) if label is not None])
            if set(fit_labels) != set(LABELS[target]):
                raise ValueError("Training partition lacks a supported target class.")
            validation_labels = [target_label(row, target) for row in validation]
            trials = []
            candidates = {}
            for name in CANDIDATES:
                estimator = pipeline(name, target, config)
                at = perf_counter_ns()
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always", ConvergenceWarning)
                    estimator.fit(list(fit_rows), list(fit_labels))
                if any(issubclass(warning.category, ConvergenceWarning) for warning in captured):
                    raise RuntimeError(f"The {target}/{name} candidate did not converge within {config.max_iter} iterations.")
                fit_seconds = (perf_counter_ns() - at) / 1e9
                ranked = ranked_predictions(estimator, valid_inputs)
                scores = measures(target, validation_labels, decisions(valid_inputs, ranked, 0.0))
                trials.append({
                    "name": name, "fit_seconds": fit_seconds, "macro_f1": scores["macro_f1"],
                    "balanced_accuracy": scores["balanced_accuracy"], "accuracy": scores["accuracy"],
                })
                candidates[name] = (estimator, ranked)
            # Stable order favors the earlier, simpler candidate for equal metrics.
            selected = max(trials, key=lambda row: (row["macro_f1"], row["balanced_accuracy"]))
            model, ranked = candidates[selected["name"]]
            threshold, threshold_trials = _threshold(target, valid_inputs, ranked, validation_labels)
            final[target] = model
            selectors[target] = threshold
            references[target] = DummyClassifier(strategy="most_frequent").fit([[0]] * len(fit_labels), list(fit_labels))
            results["targets"][target] = {
                "selected": selected["name"], "threshold": threshold, "validation_candidates": trials,
                "validation_thresholds": threshold_trials,
            }

        # Only now derive features and predictions from the held-out rows.
        held_heuristics = [analyze_request(row.request) for row in held]
        held_inputs = [model_input(row.request, result.features) for row, result in zip(held, held_heuristics, strict=True)]
        for target in TARGETS:
            y = [target_label(row, target) for row in held]
            ranked = ranked_predictions(final[target], held_inputs)
            predictions = {
                "selected_raw": decisions(held_inputs, ranked, 0),
                "selected": decisions(held_inputs, ranked, selectors[target]),
                "dummy": list(map(str, references[target].predict([[0]] * len(held)))),
                "b08_heuristic": [
                    item.task.primary if target == "category" else item.complexity.level if item.complexity.level != "unknown" else ABSTAIN
                    for item in held_heuristics
                ],
            }
            results["targets"][target].update({
                "held_out": {method: measures(target, y, values) for method, values in predictions.items()},
                "slices": _slice_metrics(target, held, y, predictions),
            })
    results["training_and_evaluation_seconds"] = (perf_counter_ns() - started) / 1e9
    return final, results


def make_bundle(
    estimators: dict[Target, Pipeline], results: dict, config: TrainingConfig,
    dataset_digest: str, split_digest: str,
) -> tuple[ArtifactManifest, bytes]:
    handle = BytesIO()
    joblib.dump(estimators, handle, compress=3)
    data = handle.getvalue()
    manifest = ArtifactManifest.model_validate({
        "model_version": config.model_version, "dataset_sha256": dataset_digest, "split_sha256": split_digest,
        "artifact_sha256": sha256(data).hexdigest(), "artifact_bytes": len(data),
        "numeric_order": STRUCTURED_FIELDS, "runtime": runtime_versions(), "training": config.model_dump(),
        "trained_at": datetime.now(UTC).isoformat(),
        "targets": {target: {"candidate": results["targets"][target]["selected"],
                             "threshold": results["targets"][target]["threshold"],
                             "classes": list(map(str, estimators[target].classes_))}
                    for target in TARGETS},
    })
    return manifest, data


