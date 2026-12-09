"""In-process request analysis for the gateway and future classifiers."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from llm_cost_router.classifier.categorization import TaskCategory, categorize
from llm_cost_router.classifier.complexity import DEFAULT_POLICY, ComplexityPolicy, ComplexityResult, analyze_complexity
from llm_cost_router.classifier.request_features import RequestFeatures, extract_features
from llm_cost_router.classifier.supervised import Prediction
from llm_cost_router.observability.telemetry import observed

if TYPE_CHECKING:
    from llm_cost_router.api.schemas import CompletionRequest


class RequestAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    features: RequestFeatures
    task: TaskCategory
    complexity: ComplexityResult
    supervised: Prediction = Prediction()

    def diagnostics(self) -> dict[str, str | bool]:
        """Low-cardinality projection for the gateway's existing routing event."""
        return {
            "analysis_status": "limited" if self.features.limitations else "available",
            "feature_schema": self.features.schema_version,
            "taxonomy": self.task.taxonomy_version,
            "task": self.task.primary,
            "ambiguous": self.task.ambiguous,
            "complexity_policy": self.complexity.policy.version,
            "complexity": self.complexity.level,
            "uncertain": bool(self.complexity.uncertainty),
        }


@observed("routing.analysis")
def analyze_request(request: "CompletionRequest", *, policy: ComplexityPolicy = DEFAULT_POLICY) -> RequestAnalysis:
    features = extract_features(request)
    task = categorize(features)
    return RequestAnalysis(features=features, task=task, complexity=analyze_complexity(features, task, policy))
