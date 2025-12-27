"""
MC Dropout for uncertainty estimation.

Design Decisions:
- Uses dropout at inference time for epistemic uncertainty
- Supports both neural network and ensemble approaches
- Provides calibrated confidence intervals
- Efficient batched sampling
"""

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


@dataclass
class UncertaintyEstimate:
    """Container for uncertainty estimates."""
    mean: np.ndarray
    std: np.ndarray
    epistemic: np.ndarray  # Model uncertainty (reducible with more data)
    aleatoric: np.ndarray  # Data uncertainty (irreducible)

    lower_ci: np.ndarray  # Lower confidence interval
    upper_ci: np.ndarray  # Upper confidence interval
    confidence_level: float = 0.95

    @property
    def total_uncertainty(self) -> np.ndarray:
        """Total uncertainty combining epistemic and aleatoric."""
        return np.sqrt(self.epistemic ** 2 + self.aleatoric ** 2)

    def is_confident(self, threshold: float = 0.5) -> np.ndarray:
        """Check if predictions are confident (low uncertainty)."""
        return self.total_uncertainty < threshold

    def prediction_quality(self) -> np.ndarray:
        """Quality score: inverse of relative uncertainty."""
        relative_unc = self.total_uncertainty / (np.abs(self.mean) + 1e-6)
        return 1.0 / (1.0 + relative_unc)


class MCDropoutWrapper:
    """
    Wrapper for applying MC Dropout to any PyTorch model.

    Enables uncertainty estimation by performing multiple
    stochastic forward passes with dropout enabled.
    """

    def __init__(
        self,
        model: nn.Module,
        num_samples: int = 30,
        dropout_rate: Optional[float] = None,
    ):
        """
        Initialize MC Dropout wrapper.

        Args:
            model: PyTorch model with dropout layers
            num_samples: Number of stochastic forward passes
            dropout_rate: Optional override for dropout rate
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch required for MCDropoutWrapper")

        self.model = model
        self.num_samples = num_samples
        self.dropout_rate = dropout_rate

        # Optionally modify dropout rates
        if dropout_rate is not None:
            self._set_dropout_rate(dropout_rate)

    def _set_dropout_rate(self, rate: float) -> None:
        """Set dropout rate for all dropout layers."""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = rate

    def _enable_dropout(self) -> None:
        """Enable dropout during inference."""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        **forward_kwargs,
    ) -> UncertaintyEstimate:
        """
        Generate predictions with uncertainty estimates.

        Args:
            x: Input tensor
            **forward_kwargs: Additional arguments for model forward

        Returns:
            UncertaintyEstimate with predictions and uncertainties
        """
        self.model.eval()
        self._enable_dropout()

        predictions = []
        aleatoric_samples = []

        with torch.no_grad():
            for _ in range(self.num_samples):
                output = self.model(x, **forward_kwargs)

                # Handle models that output (prediction, uncertainty)
                if isinstance(output, tuple):
                    pred, aleatoric = output
                    predictions.append(pred.cpu().numpy())
                    aleatoric_samples.append(aleatoric.cpu().numpy())
                else:
                    predictions.append(output.cpu().numpy())

        predictions = np.stack(predictions, axis=0)

        # Compute statistics
        mean = predictions.mean(axis=0)
        std = predictions.std(axis=0)

        # Epistemic uncertainty from prediction variance
        epistemic = std

        # Aleatoric uncertainty from model output (if available)
        if aleatoric_samples:
            aleatoric = np.stack(aleatoric_samples, axis=0).mean(axis=0)
        else:
            aleatoric = np.zeros_like(epistemic)

        # Confidence intervals (assuming Gaussian)
        from scipy import stats
        z = stats.norm.ppf(0.975)  # 95% CI
        total_std = np.sqrt(epistemic ** 2 + aleatoric ** 2)
        lower_ci = mean - z * total_std
        upper_ci = mean + z * total_std

        self.model.eval()  # Restore eval mode

        return UncertaintyEstimate(
            mean=mean.squeeze(),
            std=std.squeeze(),
            epistemic=epistemic.squeeze(),
            aleatoric=aleatoric.squeeze(),
            lower_ci=lower_ci.squeeze(),
            upper_ci=upper_ci.squeeze(),
        )

    def predict(self, x: torch.Tensor, **forward_kwargs) -> np.ndarray:
        """Standard prediction without uncertainty."""
        self.model.eval()
        with torch.no_grad():
            output = self.model(x, **forward_kwargs)
            if isinstance(output, tuple):
                output = output[0]
        return output.cpu().numpy()


class EnsembleUncertainty:
    """
    Uncertainty estimation using model ensembles.

    Trains multiple models with different random seeds
    and uses disagreement as uncertainty measure.
    """

    def __init__(
        self,
        model_factory: Callable[[], nn.Module],
        num_models: int = 5,
    ):
        """
        Initialize ensemble.

        Args:
            model_factory: Function that creates a new model instance
            num_models: Number of models in ensemble
        """
        self.model_factory = model_factory
        self.num_models = num_models
        self.models: list[nn.Module] = []

    def fit(
        self,
        train_fn: Callable[[nn.Module], None],
    ) -> None:
        """
        Train all ensemble members.

        Args:
            train_fn: Function that trains a model
        """
        self.models = []
        for i in range(self.num_models):
            logger.info(f"Training ensemble member {i + 1}/{self.num_models}")
            model = self.model_factory()
            train_fn(model)
            self.models.append(model)

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        **forward_kwargs,
    ) -> UncertaintyEstimate:
        """
        Generate predictions with uncertainty from ensemble disagreement.
        """
        if not self.models:
            raise RuntimeError("Ensemble not trained. Call fit() first.")

        predictions = []

        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x, **forward_kwargs)
                if isinstance(output, tuple):
                    output = output[0]
                predictions.append(output.cpu().numpy())

        predictions = np.stack(predictions, axis=0)

        mean = predictions.mean(axis=0)
        std = predictions.std(axis=0)

        from scipy import stats
        z = stats.norm.ppf(0.975)

        return UncertaintyEstimate(
            mean=mean.squeeze(),
            std=std.squeeze(),
            epistemic=std.squeeze(),
            aleatoric=np.zeros_like(std.squeeze()),
            lower_ci=(mean - z * std).squeeze(),
            upper_ci=(mean + z * std).squeeze(),
        )


class DropoutScheduler:
    """
    Dynamic dropout rate scheduler for uncertainty calibration.

    Adjusts dropout rate based on observed calibration metrics.
    """

    def __init__(
        self,
        initial_rate: float = 0.1,
        min_rate: float = 0.01,
        max_rate: float = 0.5,
        adjustment_factor: float = 0.1,
    ):
        self.rate = initial_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.adjustment = adjustment_factor

        self._coverage_history: list[float] = []

    def update(self, observed_coverage: float, target_coverage: float = 0.95) -> float:
        """
        Update dropout rate based on observed coverage.

        Args:
            observed_coverage: Fraction of true values within confidence intervals
            target_coverage: Target coverage (e.g., 0.95 for 95% CI)

        Returns:
            Updated dropout rate
        """
        self._coverage_history.append(observed_coverage)

        # Adjust dropout rate
        if observed_coverage < target_coverage:
            # Under-confident: increase dropout
            self.rate = min(self.rate * (1 + self.adjustment), self.max_rate)
        else:
            # Over-confident: decrease dropout
            self.rate = max(self.rate * (1 - self.adjustment), self.min_rate)

        return self.rate

    @property
    def current_rate(self) -> float:
        return self.rate
