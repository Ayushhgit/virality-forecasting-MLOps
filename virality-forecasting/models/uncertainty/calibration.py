"""
Calibration methods for uncertainty quantification.

Design Decisions:
- Temperature scaling for neural network calibration
- Isotonic regression for non-parametric calibration
- Comprehensive calibration metrics
- Post-hoc calibration without retraining
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from scipy.optimize import minimize_scalar
    from scipy.interpolate import interp1d
    from sklearn.isotonic import IsotonicRegression
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = logging.getLogger(__name__)


@dataclass
class CalibrationMetrics:
    """Container for calibration metrics."""
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    brier_score: float
    reliability_diagram: dict  # For plotting

    # Regression-specific
    coverage_90: Optional[float] = None  # % of true values in 90% CI
    coverage_95: Optional[float] = None  # % of true values in 95% CI
    interval_width: Optional[float] = None  # Average CI width

    def is_well_calibrated(self, ece_threshold: float = 0.05) -> bool:
        """Check if model is well-calibrated."""
        return self.ece < ece_threshold

    def __str__(self) -> str:
        lines = [
            f"Calibration Metrics:",
            f"  ECE: {self.ece:.4f}",
            f"  MCE: {self.mce:.4f}",
            f"  Brier Score: {self.brier_score:.4f}",
        ]
        if self.coverage_95 is not None:
            lines.append(f"  95% Coverage: {self.coverage_95:.1%}")
        return "\n".join(lines)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray] = None,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """
    Compute calibration metrics for predictions.

    Args:
        y_true: True values
        y_pred: Predicted values (or probabilities for classification)
        y_std: Predicted standard deviations (for regression)
        n_bins: Number of bins for reliability diagram

    Returns:
        CalibrationMetrics
    """
    # Determine if classification or regression
    is_classification = len(np.unique(y_true)) == 2 and y_pred.max() <= 1

    if is_classification:
        return _compute_classification_calibration(y_true, y_pred, n_bins)
    else:
        return _compute_regression_calibration(y_true, y_pred, y_std, n_bins)


def _compute_classification_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int,
) -> CalibrationMetrics:
    """Compute calibration for classification."""
    # Ensure y_prob is for positive class
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]

    # Bin predictions by confidence
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])

    ece = 0.0
    mce = 0.0
    reliability = {"bins": [], "accuracy": [], "confidence": [], "count": []}

    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() == 0:
            continue

        bin_accuracy = y_true[mask].mean()
        bin_confidence = y_prob[mask].mean()
        bin_count = mask.sum()

        calibration_error = abs(bin_accuracy - bin_confidence)
        ece += calibration_error * bin_count / len(y_true)
        mce = max(mce, calibration_error)

        reliability["bins"].append((bin_edges[i] + bin_edges[i + 1]) / 2)
        reliability["accuracy"].append(bin_accuracy)
        reliability["confidence"].append(bin_confidence)
        reliability["count"].append(bin_count)

    # Brier score
    brier = np.mean((y_prob - y_true) ** 2)

    return CalibrationMetrics(
        ece=ece,
        mce=mce,
        brier_score=brier,
        reliability_diagram=reliability,
    )


def _compute_regression_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray],
    n_bins: int,
) -> CalibrationMetrics:
    """Compute calibration for regression with uncertainty."""
    # Compute residuals
    residuals = y_true - y_pred

    # Without uncertainty, use residual-based metrics
    if y_std is None:
        mse = np.mean(residuals ** 2)
        return CalibrationMetrics(
            ece=0.0,
            mce=0.0,
            brier_score=mse,
            reliability_diagram={},
        )

    # Standardized residuals
    z_scores = residuals / (y_std + 1e-6)

    # Expected coverage at different levels
    from scipy import stats

    coverages = {}
    for level in [0.5, 0.9, 0.95, 0.99]:
        z_critical = stats.norm.ppf(0.5 + level / 2)
        coverage = np.mean(np.abs(z_scores) <= z_critical)
        coverages[level] = coverage

    # ECE for regression: deviation from expected coverage
    expected_coverages = [0.5, 0.9, 0.95, 0.99]
    ece = np.mean([abs(coverages[l] - l) for l in expected_coverages])

    # MCE
    mce = max(abs(coverages[l] - l) for l in expected_coverages)

    # Brier-like score for regression
    brier = np.mean(residuals ** 2 / (y_std ** 2 + 1e-6))

    # Reliability diagram for regression
    reliability = {
        "expected_coverage": expected_coverages,
        "observed_coverage": [coverages[l] for l in expected_coverages],
    }

    return CalibrationMetrics(
        ece=ece,
        mce=mce,
        brier_score=brier,
        reliability_diagram=reliability,
        coverage_90=coverages[0.9],
        coverage_95=coverages[0.95],
        interval_width=np.mean(2 * 1.96 * y_std),  # 95% CI width
    )


class TemperatureScaling:
    """
    Temperature scaling for neural network calibration.

    Learns a single temperature parameter to scale logits,
    improving calibration without affecting accuracy.
    """

    def __init__(self):
        self.temperature: float = 1.0
        self._fitted = False

    def fit(
        self,
        logits: np.ndarray,
        y_true: np.ndarray,
    ) -> float:
        """
        Find optimal temperature using validation set.

        Args:
            logits: Uncalibrated logits
            y_true: True labels

        Returns:
            Optimal temperature
        """
        if not HAS_SCIPY:
            raise ImportError("scipy required for TemperatureScaling")

        def nll_loss(T):
            """Negative log likelihood with temperature."""
            scaled_logits = logits / T
            probs = self._softmax(scaled_logits)

            # For binary classification
            if probs.ndim == 1:
                probs = np.column_stack([1 - probs, probs])

            # Cross-entropy
            eps = 1e-10
            log_probs = np.log(probs + eps)
            nll = -np.mean(log_probs[np.arange(len(y_true)), y_true.astype(int)])
            return nll

        # Optimize temperature
        result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
        self.temperature = result.x
        self._fitted = True

        logger.info(f"Temperature scaling: T = {self.temperature:.4f}")
        return self.temperature

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to logits."""
        if not self._fitted:
            logger.warning("TemperatureScaling not fitted, using T=1")
        return self._softmax(logits / self.temperature)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / exp_x.sum(axis=-1, keepdims=True)


class IsotonicCalibration:
    """
    Isotonic regression for non-parametric calibration.

    More flexible than temperature scaling, can correct
    complex miscalibration patterns.
    """

    def __init__(self):
        self._calibrator: Optional[IsotonicRegression] = None
        self._fitted = False

    def fit(
        self,
        y_prob: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        """
        Fit isotonic regression calibrator.

        Args:
            y_prob: Uncalibrated probabilities
            y_true: True labels (0/1)
        """
        if not HAS_SCIPY:
            raise ImportError("scipy required for IsotonicCalibration")

        self._calibrator = IsotonicRegression(out_of_bounds="clip")
        self._calibrator.fit(y_prob.ravel(), y_true.ravel())
        self._fitted = True

        logger.info("Isotonic calibration fitted")

    def calibrate(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration."""
        if not self._fitted:
            raise RuntimeError("IsotonicCalibration not fitted. Call fit() first.")
        return self._calibrator.transform(y_prob.ravel())


class RegressionCalibrator:
    """
    Calibrator for regression uncertainty estimates.

    Learns to scale predicted standard deviations to achieve
    proper coverage.
    """

    def __init__(self, target_coverage: float = 0.95):
        self.target_coverage = target_coverage
        self.scale_factor: float = 1.0
        self._fitted = False

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_std: np.ndarray,
    ) -> float:
        """
        Find optimal scale factor for predicted uncertainties.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_std: Predicted standard deviations

        Returns:
            Optimal scale factor
        """
        from scipy import stats

        z_critical = stats.norm.ppf(0.5 + self.target_coverage / 2)
        residuals = np.abs(y_true - y_pred)

        # Find scale such that target_coverage of residuals are within scaled CI
        def coverage_error(scale):
            ci_width = z_critical * y_std * scale
            coverage = np.mean(residuals <= ci_width)
            return (coverage - self.target_coverage) ** 2

        result = minimize_scalar(coverage_error, bounds=(0.1, 10.0), method="bounded")
        self.scale_factor = result.x
        self._fitted = True

        # Verify calibration
        ci_width = z_critical * y_std * self.scale_factor
        actual_coverage = np.mean(residuals <= ci_width)
        logger.info(
            f"Regression calibration: scale={self.scale_factor:.4f}, "
            f"coverage={actual_coverage:.1%}"
        )

        return self.scale_factor

    def calibrate(self, y_std: np.ndarray) -> np.ndarray:
        """Apply calibration to predicted uncertainties."""
        if not self._fitted:
            logger.warning("RegressionCalibrator not fitted, using scale=1")
        return y_std * self.scale_factor


def create_reliability_diagram_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Create data for reliability diagram plotting.

    Returns dict with keys:
    - bins: Bin centers
    - accuracy: Mean accuracy per bin
    - confidence: Mean confidence per bin
    - counts: Number of samples per bin
    - gaps: Calibration gaps per bin
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])

    bins = []
    accuracy = []
    confidence = []
    counts = []
    gaps = []

    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() == 0:
            bins.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            accuracy.append(0)
            confidence.append(0)
            counts.append(0)
            gaps.append(0)
        else:
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            bins.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            accuracy.append(acc)
            confidence.append(conf)
            counts.append(mask.sum())
            gaps.append(conf - acc)

    return {
        "bins": np.array(bins),
        "accuracy": np.array(accuracy),
        "confidence": np.array(confidence),
        "counts": np.array(counts),
        "gaps": np.array(gaps),
    }
