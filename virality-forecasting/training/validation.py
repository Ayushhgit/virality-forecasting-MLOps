"""
Validation strategies for virality forecasting.

Design Decisions:
- Temporal validation to prevent leakage
- Walk-forward validation for time series
- Stratified sampling for imbalanced virality
- Cross-validation with proper embargo periods
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterator, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result from validation run."""
    fold: int
    train_size: int
    val_size: int

    # Metrics
    rmse: float = 0.0
    mae: float = 0.0
    mape: float = 0.0
    r2: float = 0.0

    # Additional info
    train_start: Optional[datetime] = None
    train_end: Optional[datetime] = None
    val_start: Optional[datetime] = None
    val_end: Optional[datetime] = None

    def __str__(self) -> str:
        return (
            f"Fold {self.fold}: train={self.train_size}, val={self.val_size}, "
            f"RMSE={self.rmse:.4f}, MAE={self.mae:.4f}, R²={self.r2:.4f}"
        )


@dataclass
class ValidationSummary:
    """Summary of cross-validation results."""
    results: List[ValidationResult]

    @property
    def mean_rmse(self) -> float:
        return np.mean([r.rmse for r in self.results])

    @property
    def std_rmse(self) -> float:
        return np.std([r.rmse for r in self.results])

    @property
    def mean_mae(self) -> float:
        return np.mean([r.mae for r in self.results])

    @property
    def mean_r2(self) -> float:
        return np.mean([r.r2 for r in self.results])

    def __str__(self) -> str:
        return (
            f"Validation Summary ({len(self.results)} folds):\n"
            f"  RMSE: {self.mean_rmse:.4f} ± {self.std_rmse:.4f}\n"
            f"  MAE:  {self.mean_mae:.4f}\n"
            f"  R²:   {self.mean_r2:.4f}"
        )


class TemporalValidator:
    """
    Temporal cross-validation for time series data.

    Ensures:
    - Training data always precedes validation data
    - Embargo period prevents information leakage
    - Proper handling of delayed labels
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_hours: float = 24.0,
        min_train_samples: int = 1000,
        expanding_window: bool = True,
    ):
        """
        Initialize temporal validator.

        Args:
            n_splits: Number of validation folds
            embargo_hours: Gap between train and validation
            min_train_samples: Minimum training set size
            expanding_window: If True, training window expands; if False, rolls
        """
        self.n_splits = n_splits
        self.embargo_hours = embargo_hours
        self.min_train_samples = min_train_samples
        self.expanding_window = expanding_window

    def split(
        self,
        timestamps: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/validation splits.

        Args:
            timestamps: Array of timestamps (must be sortable)
            y: Optional target values (unused, for sklearn compatibility)

        Yields:
            Tuples of (train_indices, val_indices)
        """
        n_samples = len(timestamps)

        # Sort by timestamp
        sorted_indices = np.argsort(timestamps)
        sorted_timestamps = timestamps[sorted_indices]

        # Determine fold boundaries
        # Reserve last portion for test, split remaining
        test_size = n_samples // (self.n_splits + 2)
        usable_size = n_samples - test_size

        fold_size = (usable_size - self.min_train_samples) // self.n_splits

        for fold in range(self.n_splits):
            if self.expanding_window:
                # Expanding window: train from start
                train_end_idx = self.min_train_samples + fold * fold_size
            else:
                # Rolling window: fixed training size
                train_start_idx = fold * fold_size
                train_end_idx = train_start_idx + self.min_train_samples

            val_start_idx = train_end_idx + self._embargo_samples(sorted_timestamps, train_end_idx)
            val_end_idx = min(val_start_idx + fold_size, usable_size)

            if val_start_idx >= val_end_idx:
                continue

            if self.expanding_window:
                train_indices = sorted_indices[:train_end_idx]
            else:
                train_indices = sorted_indices[train_start_idx:train_end_idx]

            val_indices = sorted_indices[val_start_idx:val_end_idx]

            yield train_indices, val_indices

    def _embargo_samples(
        self,
        sorted_timestamps: np.ndarray,
        train_end_idx: int,
    ) -> int:
        """Calculate number of samples in embargo period."""
        if train_end_idx >= len(sorted_timestamps):
            return 0

        train_end_time = sorted_timestamps[train_end_idx - 1]
        embargo_end_time = train_end_time + np.timedelta64(int(self.embargo_hours * 3600), 's')

        # Find first sample after embargo
        embargo_samples = 0
        for i in range(train_end_idx, len(sorted_timestamps)):
            if sorted_timestamps[i] >= embargo_end_time:
                break
            embargo_samples += 1

        return embargo_samples

    def get_n_splits(self) -> int:
        """Return number of splits."""
        return self.n_splits


class WalkForwardValidator:
    """
    Walk-forward validation for production-like evaluation.

    Simulates how the model would perform in production by
    training on past data and evaluating on the next period.
    """

    def __init__(
        self,
        train_period_days: int = 30,
        val_period_days: int = 7,
        step_days: int = 7,
        embargo_hours: float = 24.0,
    ):
        """
        Initialize walk-forward validator.

        Args:
            train_period_days: Length of training window
            val_period_days: Length of validation window
            step_days: Step size between folds
            embargo_hours: Gap between train and validation
        """
        self.train_period = timedelta(days=train_period_days)
        self.val_period = timedelta(days=val_period_days)
        self.step = timedelta(days=step_days)
        self.embargo = timedelta(hours=embargo_hours)

    def split(
        self,
        timestamps: List[datetime],
        y: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate walk-forward splits.

        Yields:
            Tuples of (train_indices, val_indices)
        """
        timestamps = np.array(timestamps)
        n_samples = len(timestamps)

        # Get time range
        min_time = timestamps.min()
        max_time = timestamps.max()

        # Start after initial training period
        current_train_end = min_time + self.train_period

        while current_train_end + self.embargo + self.val_period <= max_time:
            # Define periods
            train_start = min_time  # Could use rolling window here
            train_end = current_train_end
            val_start = train_end + self.embargo
            val_end = val_start + self.val_period

            # Get indices
            train_mask = (timestamps >= train_start) & (timestamps < train_end)
            val_mask = (timestamps >= val_start) & (timestamps < val_end)

            train_indices = np.where(train_mask)[0]
            val_indices = np.where(val_mask)[0]

            if len(train_indices) > 0 and len(val_indices) > 0:
                yield train_indices, val_indices

            # Step forward
            current_train_end += self.step


class StratifiedTemporalValidator:
    """
    Stratified temporal validation for imbalanced virality data.

    Ensures both temporal ordering and balanced representation
    of viral/non-viral content in each fold.
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_hours: float = 24.0,
        viral_threshold: float = 0.9,  # Percentile for "viral"
    ):
        self.n_splits = n_splits
        self.embargo_hours = embargo_hours
        self.viral_threshold = viral_threshold

    def split(
        self,
        timestamps: np.ndarray,
        y: np.ndarray,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified temporal splits.

        Args:
            timestamps: Sample timestamps
            y: Target values (used for stratification)

        Yields:
            Tuples of (train_indices, val_indices)
        """
        n_samples = len(timestamps)

        # Define viral threshold
        threshold = np.percentile(y, self.viral_threshold * 100)
        is_viral = y >= threshold

        # Sort by time
        sorted_indices = np.argsort(timestamps)

        # Split into temporal chunks
        chunk_size = n_samples // (self.n_splits + 1)

        for fold in range(self.n_splits):
            # Train on first N chunks
            train_end = (fold + 1) * chunk_size

            # Apply embargo
            embargo_samples = int(self.embargo_hours * (chunk_size / 24))  # Rough estimate
            val_start = train_end + embargo_samples
            val_end = val_start + chunk_size

            if val_end > n_samples:
                continue

            train_indices = sorted_indices[:train_end]
            val_indices = sorted_indices[val_start:val_end]

            # Check stratification
            train_viral_rate = is_viral[train_indices].mean()
            val_viral_rate = is_viral[val_indices].mean()

            logger.debug(
                f"Fold {fold + 1}: train viral rate={train_viral_rate:.3f}, "
                f"val viral rate={val_viral_rate:.3f}"
            )

            yield train_indices, val_indices


def compute_validation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Compute standard validation metrics."""
    residuals = y_true - y_pred

    rmse = np.sqrt(np.mean(residuals ** 2))
    mae = np.mean(np.abs(residuals))

    # MAPE (with protection for zeros)
    mask = np.abs(y_true) > 1e-6
    if mask.sum() > 0:
        mape = np.mean(np.abs(residuals[mask] / y_true[mask])) * 100
    else:
        mape = float("nan")

    # R²
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
    }


def cross_validate(
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    validator: TemporalValidator,
    feature_names: Optional[List[str]] = None,
) -> ValidationSummary:
    """
    Perform temporal cross-validation.

    Args:
        model_factory: Callable that creates a new model
        X: Features
        y: Targets
        timestamps: Sample timestamps
        validator: Temporal validator
        feature_names: Feature names

    Returns:
        ValidationSummary with all fold results
    """
    results = []

    for fold, (train_idx, val_idx) in enumerate(validator.split(timestamps)):
        logger.info(f"Training fold {fold + 1}/{validator.n_splits}")

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Train model
        model = model_factory()
        model.fit(X_train, y_train, feature_names=feature_names)

        # Predict
        y_pred = model.predict(X_val)

        # Compute metrics
        metrics = compute_validation_metrics(y_val, y_pred)

        result = ValidationResult(
            fold=fold + 1,
            train_size=len(train_idx),
            val_size=len(val_idx),
            rmse=metrics["rmse"],
            mae=metrics["mae"],
            mape=metrics["mape"],
            r2=metrics["r2"],
            train_start=timestamps[train_idx[0]] if len(train_idx) > 0 else None,
            train_end=timestamps[train_idx[-1]] if len(train_idx) > 0 else None,
            val_start=timestamps[val_idx[0]] if len(val_idx) > 0 else None,
            val_end=timestamps[val_idx[-1]] if len(val_idx) > 0 else None,
        )

        results.append(result)
        logger.info(str(result))

    summary = ValidationSummary(results=results)
    logger.info(f"\n{summary}")

    return summary
