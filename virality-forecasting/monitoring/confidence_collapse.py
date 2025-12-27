"""
Confidence collapse detection for uncertainty monitoring.

Detects when model uncertainty estimates become unreliable.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceStatus:
    """Status of model confidence."""
    is_healthy: bool
    avg_uncertainty: float
    uncertainty_variance: float
    entropy: float
    collapse_detected: bool
    overconfidence_detected: bool
    message: str


class ConfidenceMonitor:
    """
    Monitors model confidence/uncertainty for anomalies.

    Detects:
    - Confidence collapse (all predictions near 0.5)
    - Overconfidence (uncertainties too low)
    - Uncertainty explosion (uncertainties too high)
    """

    def __init__(
        self,
        collapse_threshold: float = 0.1,
        min_variance: float = 0.01,
        max_uncertainty_ratio: float = 2.0,
        window_size: int = 100,
    ):
        self.collapse_threshold = collapse_threshold
        self.min_variance = min_variance
        self.max_uncertainty_ratio = max_uncertainty_ratio
        self.window_size = window_size

        self._uncertainties: List[float] = []
        self._predictions: List[float] = []
        self._baseline_uncertainty: Optional[float] = None

    def add_observation(
        self,
        prediction: float,
        uncertainty: float,
    ) -> None:
        """Add a prediction and uncertainty observation."""
        self._predictions.append(prediction)
        self._uncertainties.append(uncertainty)

        # Keep window
        if len(self._predictions) > self.window_size * 2:
            self._predictions = self._predictions[-self.window_size:]
            self._uncertainties = self._uncertainties[-self.window_size:]

    def set_baseline(self) -> None:
        """Set baseline uncertainty from current observations."""
        if len(self._uncertainties) >= self.window_size:
            self._baseline_uncertainty = np.mean(self._uncertainties[-self.window_size:])

    def check_status(self) -> ConfidenceStatus:
        """Check current confidence status."""
        if len(self._uncertainties) < 10:
            return ConfidenceStatus(
                is_healthy=True,
                avg_uncertainty=0.0,
                uncertainty_variance=0.0,
                entropy=0.0,
                collapse_detected=False,
                overconfidence_detected=False,
                message="Insufficient data",
            )

        recent_unc = np.array(self._uncertainties[-self.window_size:])
        recent_pred = np.array(self._predictions[-self.window_size:])

        avg_unc = np.mean(recent_unc)
        var_unc = np.var(recent_unc)

        # Compute entropy of predictions
        pred_hist, _ = np.histogram(recent_pred, bins=10, density=True)
        pred_hist = pred_hist + 1e-8
        pred_hist = pred_hist / pred_hist.sum()
        entropy = -np.sum(pred_hist * np.log(pred_hist))

        # Check for collapse
        collapse_detected = var_unc < self.min_variance and avg_unc < self.collapse_threshold

        # Check for overconfidence
        overconfidence = False
        if self._baseline_uncertainty:
            if avg_unc < self._baseline_uncertainty * 0.3:
                overconfidence = True

        # Check for uncertainty explosion
        explosion = False
        if self._baseline_uncertainty:
            if avg_unc > self._baseline_uncertainty * self.max_uncertainty_ratio:
                explosion = True

        is_healthy = not (collapse_detected or overconfidence or explosion)

        if collapse_detected:
            message = f"Confidence collapse: variance={var_unc:.4f}"
        elif overconfidence:
            message = f"Overconfidence: avg_unc={avg_unc:.4f} vs baseline={self._baseline_uncertainty:.4f}"
        elif explosion:
            message = f"Uncertainty explosion: avg_unc={avg_unc:.4f}"
        else:
            message = "Healthy"

        return ConfidenceStatus(
            is_healthy=is_healthy,
            avg_uncertainty=avg_unc,
            uncertainty_variance=var_unc,
            entropy=entropy,
            collapse_detected=collapse_detected,
            overconfidence_detected=overconfidence,
            message=message,
        )


class CalibrationMonitor:
    """Monitors prediction calibration over time."""

    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self._predictions: List[float] = []
        self._uncertainties: List[float] = []
        self._actuals: List[float] = []

    def add_observation(
        self,
        prediction: float,
        uncertainty: float,
        actual: Optional[float] = None,
    ) -> None:
        """Add observation."""
        self._predictions.append(prediction)
        self._uncertainties.append(uncertainty)
        self._actuals.append(actual)

        if len(self._predictions) > self.window_size:
            self._predictions.pop(0)
            self._uncertainties.pop(0)
            self._actuals.pop(0)

    def check_calibration(self) -> dict:
        """Check calibration status."""
        # Filter to samples with actuals
        valid = [(p, u, a) for p, u, a in zip(
            self._predictions, self._uncertainties, self._actuals
        ) if a is not None]

        if len(valid) < 50:
            return {"status": "insufficient_data", "coverage_95": None}

        predictions = np.array([v[0] for v in valid])
        uncertainties = np.array([v[1] for v in valid])
        actuals = np.array([v[2] for v in valid])

        # Check 95% coverage
        residuals = np.abs(predictions - actuals)
        z_scores = residuals / (uncertainties + 1e-8)
        coverage_95 = np.mean(z_scores <= 1.96)

        is_calibrated = 0.90 <= coverage_95 <= 1.0

        return {
            "status": "calibrated" if is_calibrated else "miscalibrated",
            "coverage_95": coverage_95,
            "expected_coverage": 0.95,
            "gap": coverage_95 - 0.95,
        }
