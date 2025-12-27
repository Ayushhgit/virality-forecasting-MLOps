"""Tests for model router."""
import pytest
import numpy as np

import sys
sys.path.insert(0, "/home/user/Virality/virality-forecasting")

from models.model_router import (
    ModelRouter,
    ModelConfig,
    ModelType,
    RoutingDecision,
    high_engagement_rule,
    cold_start_rule,
)


class MockModel:
    """Mock model for testing."""

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.array([0.5])

    def predict_with_uncertainty(self, features: np.ndarray):
        pred = np.array([0.5])
        epistemic = np.array([0.1])
        aleatoric = np.array([0.1])
        return pred, epistemic, aleatoric


class TestModelRouter:
    """Tests for ModelRouter."""

    def test_register_model(self):
        """Test model registration."""
        router = ModelRouter()
        model = MockModel()
        config = ModelConfig(name="test", model_type=ModelType.LIGHTGBM)

        router.register_model("test", model, config)

        assert "test" in router.list_models()
        assert router.get_model("test") == model

    def test_unregister_model(self):
        """Test model unregistration."""
        router = ModelRouter()
        model = MockModel()
        config = ModelConfig(name="test", model_type=ModelType.LIGHTGBM)

        router.register_model("test", model, config)
        router.unregister_model("test")

        assert "test" not in router.list_models()

    def test_predict_single_model(self):
        """Test prediction with single model."""
        router = ModelRouter()
        model = MockModel()
        config = ModelConfig(name="test", model_type=ModelType.LIGHTGBM)

        router.register_model("test", model, config)

        features = np.array([[1.0, 2.0, 3.0]])
        result = router.predict(features)

        assert result.prediction is not None
        assert result.model_used == "test"

    def test_predict_with_uncertainty(self):
        """Test prediction with uncertainty estimation."""
        router = ModelRouter()
        model = MockModel()
        config = ModelConfig(name="test", model_type=ModelType.LIGHTGBM)

        router.register_model("test", model, config)

        features = np.array([[1.0, 2.0, 3.0]])
        result = router.predict(features, return_uncertainty=True)

        assert result.uncertainty is not None
        assert result.uncertainty.epistemic is not None
        assert result.uncertainty.aleatoric is not None

    def test_enable_disable_model(self):
        """Test enabling and disabling models."""
        router = ModelRouter()
        model = MockModel()
        config = ModelConfig(name="test", model_type=ModelType.LIGHTGBM)

        router.register_model("test", model, config)
        assert router.get_model_config("test").enabled is True

        router.disable_model("test")
        assert router.get_model_config("test").enabled is False

        router.enable_model("test")
        assert router.get_model_config("test").enabled is True


class TestRoutingRules:
    """Tests for routing rules."""

    def test_high_engagement_rule_triggers(self):
        """Test high engagement rule triggers for high velocity."""
        features = np.array([[1.0]])
        metadata = {"engagement_velocity": 150}

        decision = high_engagement_rule(features, metadata)

        assert decision is not None
        assert "gnn" in decision.models

    def test_high_engagement_rule_no_trigger(self):
        """Test high engagement rule doesn't trigger for low velocity."""
        features = np.array([[1.0]])
        metadata = {"engagement_velocity": 50}

        decision = high_engagement_rule(features, metadata)

        assert decision is None

    def test_cold_start_rule_triggers(self):
        """Test cold start rule triggers for new content."""
        features = np.array([[1.0]])
        metadata = {"content_age_minutes": 2}

        decision = cold_start_rule(features, metadata)

        assert decision is not None
        assert "lightgbm" in decision.models

    def test_cold_start_rule_no_trigger(self):
        """Test cold start rule doesn't trigger for old content."""
        features = np.array([[1.0]])
        metadata = {"content_age_minutes": 30}

        decision = cold_start_rule(features, metadata)

        assert decision is None
