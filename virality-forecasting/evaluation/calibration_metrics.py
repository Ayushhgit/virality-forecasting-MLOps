"""
Calibration metrics for uncertainty evaluation.

Measures how well predicted uncertainties match actual error distributions.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CalibrationResult:
    """Calibration evaluation results."""
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    brier_score: float
    coverage_90: float
    coverage_95: float
    average_interval_width: float
    sharpness: float  # Average uncertainty magnitude


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> CalibrationResult:
    """
    Compute calibration metrics for regression with uncertainty.

    Args:
        y_true: True values
        y_pred: Predicted values
        y_std: Predicted standard deviations
        n_bins: Number of bins for ECE computation

    Returns:
        CalibrationResult with all metrics
    """
    residuals = np.abs(y_true - y_pred)

    if y_std is None:
        y_std = np.ones_like(y_pred) * residuals.std()

    # Standardized residuals
    z_scores = residuals / (y_std + 1e-8)

    # Coverage at different confidence levels
    from scipy import stats

    z_90 = stats.norm.ppf(0.95)
    z_95 = stats.norm.ppf(0.975)

    coverage_90 = np.mean(z_scores <= z_90)
    coverage_95 = np.mean(z_scores <= z_95)

    # Expected Calibration Error
    expected_levels = np.linspace(0.1, 0.99, n_bins)
    calibration_errors = []

    for level in expected_levels:
        z_critical = stats.norm.ppf(0.5 + level / 2)
        observed_coverage = np.mean(z_scores <= z_critical)
        calibration_errors.append(abs(observed_coverage - level))

    ece = np.mean(calibration_errors)
    mce = np.max(calibration_errors)

    # Brier-like score for regression
    brier = np.mean((residuals / (y_std + 1e-8)) ** 2)

    # Interval width
    interval_width = 2 * 1.96 * np.mean(y_std)

    # Sharpness (lower is better)
    sharpness = np.mean(y_std)

    return CalibrationResult(
        ece=ece,
        mce=mce,
        brier_score=brier,
        coverage_90=coverage_90,
        coverage_95=coverage_95,
        average_interval_width=interval_width,
        sharpness=sharpness,
    )


def reliability_diagram_data(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """Generate data for reliability diagram."""
    from scipy import stats

    expected = np.linspace(0.1, 0.99, n_bins)
    observed = []

    residuals = np.abs(y_true - y_pred)
    z_scores = residuals / (y_std + 1e-8)

    for level in expected:
        z_critical = stats.norm.ppf(0.5 + level / 2)
        obs = np.mean(z_scores <= z_critical)
        observed.append(obs)

    return {
        "expected_coverage": expected,
        "observed_coverage": np.array(observed),
        "gap": np.array(observed) - expected,
    }
