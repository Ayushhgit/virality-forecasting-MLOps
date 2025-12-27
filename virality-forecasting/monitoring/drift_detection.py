"""
Drift detection for production model monitoring.

Detects distribution shifts in features and predictions
that may indicate model degradation.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Result of drift detection."""
    feature_name: str
    psi: float  # Population Stability Index
    kl_divergence: float
    is_drifted: bool
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float


@dataclass
class DriftReport:
    """Complete drift detection report."""
    timestamp: datetime
    overall_drift_detected: bool
    drifted_features: List[str]
    results: List[DriftResult]
    psi_threshold: float
    kl_threshold: float


class DriftDetector:
    """
    Detects distribution drift in features and predictions.

    Uses:
    - Population Stability Index (PSI)
    - KL Divergence
    - Statistical tests
    """

    def __init__(
        self,
        reference_window_days: int = 7,
        detection_window_hours: int = 6,
        psi_threshold: float = 0.2,
        kl_threshold: float = 0.1,
        n_bins: int = 10,
    ):
        self.reference_days = reference_window_days
        self.detection_hours = detection_window_hours
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.n_bins = n_bins

        # Store reference distributions
        self._reference: Dict[str, np.ndarray] = {}
        self._reference_stats: Dict[str, Dict] = {}
        self._reference_updated: Optional[datetime] = None

    def set_reference(
        self,
        features: Dict[str, np.ndarray],
        timestamp: Optional[datetime] = None,
    ) -> None:
        """Set reference distributions for drift detection."""
        self._reference = {}
        self._reference_stats = {}

        for name, values in features.items():
            self._reference[name] = values
            self._reference_stats[name] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values),
                "histogram": np.histogram(values, bins=self.n_bins)[0],
            }

        self._reference_updated = timestamp or datetime.now(timezone.utc)
        logger.info(f"Set reference distributions for {len(features)} features")

    def detect_drift(
        self,
        current_features: Dict[str, np.ndarray],
    ) -> DriftReport:
        """
        Detect drift in current features vs reference.

        Args:
            current_features: Current feature values

        Returns:
            DriftReport with drift status for each feature
        """
        if not self._reference:
            raise RuntimeError("Reference distributions not set. Call set_reference first.")

        results = []
        drifted_features = []

        for name, current_values in current_features.items():
            if name not in self._reference:
                continue

            reference_values = self._reference[name]

            # Compute PSI
            psi = self._compute_psi(reference_values, current_values)

            # Compute KL divergence
            kl = self._compute_kl_divergence(reference_values, current_values)

            # Check if drifted
            is_drifted = psi > self.psi_threshold or kl > self.kl_threshold

            ref_stats = self._reference_stats[name]

            result = DriftResult(
                feature_name=name,
                psi=psi,
                kl_divergence=kl,
                is_drifted=is_drifted,
                reference_mean=ref_stats["mean"],
                current_mean=np.mean(current_values),
                reference_std=ref_stats["std"],
                current_std=np.std(current_values),
            )
            results.append(result)

            if is_drifted:
                drifted_features.append(name)
                logger.warning(f"Drift detected in {name}: PSI={psi:.4f}, KL={kl:.4f}")

        return DriftReport(
            timestamp=datetime.now(timezone.utc),
            overall_drift_detected=len(drifted_features) > 0,
            drifted_features=drifted_features,
            results=results,
            psi_threshold=self.psi_threshold,
            kl_threshold=self.kl_threshold,
        )

    def _compute_psi(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Compute Population Stability Index."""
        # Create bins from reference
        bins = np.histogram_bin_edges(reference, bins=self.n_bins)

        ref_hist, _ = np.histogram(reference, bins=bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bins, density=True)

        # Add small epsilon to avoid log(0)
        eps = 1e-8
        ref_hist = ref_hist + eps
        cur_hist = cur_hist + eps

        # Normalize
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()

        # PSI formula
        psi = np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist))

        return psi

    def _compute_kl_divergence(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Compute KL divergence."""
        bins = np.histogram_bin_edges(reference, bins=self.n_bins)

        ref_hist, _ = np.histogram(reference, bins=bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bins, density=True)

        eps = 1e-8
        ref_hist = (ref_hist + eps) / (ref_hist + eps).sum()
        cur_hist = (cur_hist + eps) / (cur_hist + eps).sum()

        kl = np.sum(ref_hist * np.log(ref_hist / cur_hist))

        return kl


class PredictionDriftMonitor:
    """Monitors drift in model predictions over time."""

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self._predictions: List[float] = []
        self._timestamps: List[datetime] = []
        self._baseline_mean: Optional[float] = None
        self._baseline_std: Optional[float] = None

    def add_prediction(self, prediction: float, timestamp: datetime) -> None:
        """Add a prediction to the monitor."""
        self._predictions.append(prediction)
        self._timestamps.append(timestamp)

        # Keep only recent predictions
        if len(self._predictions) > self.window_size * 2:
            self._predictions = self._predictions[-self.window_size:]
            self._timestamps = self._timestamps[-self.window_size:]

    def set_baseline(self) -> None:
        """Set current distribution as baseline."""
        if len(self._predictions) >= self.window_size:
            self._baseline_mean = np.mean(self._predictions[-self.window_size:])
            self._baseline_std = np.std(self._predictions[-self.window_size:])

    def check_drift(self) -> Optional[float]:
        """Check for drift in predictions. Returns z-score of current mean."""
        if self._baseline_mean is None or len(self._predictions) < 100:
            return None

        current_mean = np.mean(self._predictions[-100:])
        z_score = (current_mean - self._baseline_mean) / (self._baseline_std + 1e-8)

        return z_score
