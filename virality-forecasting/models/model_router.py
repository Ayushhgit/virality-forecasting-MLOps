"""
Model router for ensemble predictions.

Design Decisions:
- Routes inputs to appropriate model based on features
- Supports model ensembling with weighted averaging
- Handles model versioning and A/B testing
- Provides unified prediction interface
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from models.uncertainty.mc_dropout import UncertaintyEstimate

logger = logging.getLogger(__name__)


class ModelType(str, Enum):
    """Types of models supported."""
    LIGHTGBM = "lightgbm"
    TEMPORAL_TRANSFORMER = "temporal_transformer"
    GNN = "gnn"
    ENSEMBLE = "ensemble"


@dataclass
class ModelConfig:
    """Configuration for a model in the router."""
    name: str
    model_type: ModelType
    weight: float = 1.0
    path: Optional[str] = None
    enabled: bool = True
    metadata: dict = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """Decision from the router about which model(s) to use."""
    models: List[str]
    weights: List[float]
    reason: str


@dataclass
class PredictionResult:
    """Result from model prediction."""
    prediction: np.ndarray
    uncertainty: Optional[UncertaintyEstimate] = None
    model_used: str = ""
    latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


class ModelRouter:
    """
    Routes predictions to appropriate models based on input characteristics.

    Supports:
    - Single model predictions
    - Ensemble predictions with weighted averaging
    - Dynamic model selection based on features
    - A/B testing of model versions
    """

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._configs: Dict[str, ModelConfig] = {}
        self._routing_rules: List[Callable] = []
        self._default_model: Optional[str] = None

    def register_model(
        self,
        name: str,
        model: Any,
        config: ModelConfig,
    ) -> None:
        """
        Register a model with the router.

        Args:
            name: Unique model name
            model: Model instance
            config: Model configuration
        """
        self._models[name] = model
        self._configs[name] = config

        if self._default_model is None:
            self._default_model = name

        logger.info(f"Registered model: {name} (type: {config.model_type})")

    def unregister_model(self, name: str) -> None:
        """Remove a model from the router."""
        self._models.pop(name, None)
        self._configs.pop(name, None)

        if self._default_model == name:
            self._default_model = next(iter(self._models), None)

    def set_default_model(self, name: str) -> None:
        """Set the default model for predictions."""
        if name not in self._models:
            raise ValueError(f"Model '{name}' not registered")
        self._default_model = name

    def add_routing_rule(
        self,
        rule: Callable[[np.ndarray, dict], Optional[RoutingDecision]],
    ) -> None:
        """
        Add a routing rule.

        Rule is a function that takes (features, metadata) and returns
        a RoutingDecision or None to continue to next rule.
        """
        self._routing_rules.append(rule)

    def _route(
        self,
        features: np.ndarray,
        metadata: Optional[dict] = None,
    ) -> RoutingDecision:
        """Determine which model(s) to use for prediction."""
        metadata = metadata or {}

        # Try routing rules in order
        for rule in self._routing_rules:
            decision = rule(features, metadata)
            if decision is not None:
                return decision

        # Default: use all enabled models with configured weights
        enabled_models = [
            name for name, config in self._configs.items()
            if config.enabled
        ]

        if not enabled_models:
            raise RuntimeError("No enabled models available")

        weights = [self._configs[name].weight for name in enabled_models]
        total = sum(weights)
        weights = [w / total for w in weights]

        return RoutingDecision(
            models=enabled_models,
            weights=weights,
            reason="default_ensemble",
        )

    def predict(
        self,
        features: np.ndarray,
        metadata: Optional[dict] = None,
        return_uncertainty: bool = True,
    ) -> PredictionResult:
        """
        Generate prediction using routed model(s).

        Args:
            features: Input features
            metadata: Optional metadata for routing
            return_uncertainty: Whether to compute uncertainty

        Returns:
            PredictionResult with prediction and metadata
        """
        import time

        start_time = time.time()

        # Route to model(s)
        decision = self._route(features, metadata)

        if len(decision.models) == 1:
            # Single model prediction
            result = self._predict_single(
                decision.models[0],
                features,
                return_uncertainty,
            )
            result.metadata["routing_reason"] = decision.reason
        else:
            # Ensemble prediction
            result = self._predict_ensemble(
                decision.models,
                decision.weights,
                features,
                return_uncertainty,
            )
            result.metadata["routing_reason"] = decision.reason
            result.metadata["ensemble_models"] = decision.models
            result.metadata["ensemble_weights"] = decision.weights

        result.latency_ms = (time.time() - start_time) * 1000
        return result

    def _predict_single(
        self,
        model_name: str,
        features: np.ndarray,
        return_uncertainty: bool,
    ) -> PredictionResult:
        """Generate prediction from a single model."""
        model = self._models[model_name]
        config = self._configs[model_name]

        try:
            if return_uncertainty and hasattr(model, "predict_with_uncertainty"):
                pred, epistemic, aleatoric = model.predict_with_uncertainty(features)
                uncertainty = UncertaintyEstimate(
                    mean=pred,
                    std=epistemic,
                    epistemic=epistemic,
                    aleatoric=aleatoric,
                    lower_ci=pred - 1.96 * epistemic,
                    upper_ci=pred + 1.96 * epistemic,
                )
                return PredictionResult(
                    prediction=pred,
                    uncertainty=uncertainty,
                    model_used=model_name,
                )
            else:
                pred = model.predict(features)
                return PredictionResult(
                    prediction=pred,
                    model_used=model_name,
                )

        except Exception as e:
            logger.error(f"Prediction failed for model {model_name}: {e}")
            raise

    def _predict_ensemble(
        self,
        model_names: List[str],
        weights: List[float],
        features: np.ndarray,
        return_uncertainty: bool,
    ) -> PredictionResult:
        """Generate weighted ensemble prediction."""
        predictions = []
        uncertainties = []

        for name, weight in zip(model_names, weights):
            result = self._predict_single(name, features, return_uncertainty)
            predictions.append(result.prediction * weight)

            if result.uncertainty is not None:
                uncertainties.append((result.uncertainty, weight))

        # Weighted average of predictions
        ensemble_pred = np.sum(predictions, axis=0)

        # Combine uncertainties
        ensemble_uncertainty = None
        if uncertainties:
            # Weighted average of means (already in ensemble_pred)
            # Combine variances with weights
            weighted_var = 0.0
            weighted_epistemic = 0.0
            weighted_aleatoric = 0.0

            for unc, weight in uncertainties:
                weighted_var += weight * (unc.std ** 2 + unc.mean ** 2)
                weighted_epistemic += weight * unc.epistemic ** 2
                weighted_aleatoric += weight * unc.aleatoric ** 2

            # Variance of weighted average (use max with small epsilon to avoid negative values)
            variance = np.maximum(weighted_var - ensemble_pred ** 2, 1e-8)
            total_std = np.sqrt(variance)
            epistemic = np.sqrt(np.maximum(weighted_epistemic, 1e-8))
            aleatoric = np.sqrt(np.maximum(weighted_aleatoric, 1e-8))

            ensemble_uncertainty = UncertaintyEstimate(
                mean=ensemble_pred,
                std=total_std,
                epistemic=epistemic,
                aleatoric=aleatoric,
                lower_ci=ensemble_pred - 1.96 * total_std,
                upper_ci=ensemble_pred + 1.96 * total_std,
            )

        return PredictionResult(
            prediction=ensemble_pred,
            uncertainty=ensemble_uncertainty,
            model_used="ensemble",
        )

    def get_model(self, name: str) -> Any:
        """Get a registered model by name."""
        return self._models.get(name)

    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self._models.keys())

    def get_model_config(self, name: str) -> Optional[ModelConfig]:
        """Get configuration for a model."""
        return self._configs.get(name)

    def update_weights(self, weights: Dict[str, float]) -> None:
        """Update model weights for ensembling."""
        for name, weight in weights.items():
            if name in self._configs:
                self._configs[name].weight = weight

    def enable_model(self, name: str) -> None:
        """Enable a model for predictions."""
        if name in self._configs:
            self._configs[name].enabled = True

    def disable_model(self, name: str) -> None:
        """Disable a model from predictions."""
        if name in self._configs:
            self._configs[name].enabled = False


# Predefined routing rules

def high_engagement_rule(
    features: np.ndarray,
    metadata: dict,
) -> Optional[RoutingDecision]:
    """Route high-engagement content to GNN model."""
    if metadata.get("engagement_velocity", 0) > 100:
        return RoutingDecision(
            models=["gnn"],
            weights=[1.0],
            reason="high_engagement_content",
        )
    return None


def temporal_pattern_rule(
    features: np.ndarray,
    metadata: dict,
) -> Optional[RoutingDecision]:
    """Route content with clear temporal patterns to temporal model."""
    if metadata.get("has_temporal_features", False):
        return RoutingDecision(
            models=["temporal_transformer"],
            weights=[1.0],
            reason="temporal_pattern_detected",
        )
    return None


def cold_start_rule(
    features: np.ndarray,
    metadata: dict,
) -> Optional[RoutingDecision]:
    """Route cold-start content to baseline model."""
    if metadata.get("content_age_minutes", float("inf")) < 5:
        return RoutingDecision(
            models=["lightgbm"],
            weights=[1.0],
            reason="cold_start_content",
        )
    return None
