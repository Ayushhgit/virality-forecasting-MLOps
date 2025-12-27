"""
Early window evaluation for virality prediction.

Design Decisions:
- Evaluates predictions made at different time windows
- Measures how early we can reliably predict virality
- Handles the cold-start problem for new content
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    """Result for a single evaluation window."""
    prediction_window_minutes: int
    target_window_hours: int

    # Core metrics
    rmse: float = 0.0
    mae: float = 0.0
    r2: float = 0.0

    # Classification at viral threshold
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    auc_roc: float = 0.0

    # Sample counts
    n_samples: int = 0
    n_viral: int = 0


@dataclass
class EarlyWindowReport:
    """Complete early window evaluation report."""
    results: List[WindowResult]
    viral_threshold_percentile: float

    def best_window(self, metric: str = "f1") -> WindowResult:
        """Get the window with best performance."""
        return max(self.results, key=lambda r: getattr(r, metric, 0))

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame([r.__dict__ for r in self.results])


class EarlyWindowEvaluator:
    """
    Evaluates how early we can reliably predict virality.

    Key questions:
    - At 5 minutes, can we predict 24-hour engagement?
    - How does prediction accuracy improve over time?
    - What's the optimal prediction window?
    """

    def __init__(
        self,
        prediction_windows_minutes: List[int] = None,
        target_windows_hours: List[int] = None,
        viral_threshold_percentile: float = 90.0,
    ):
        """
        Initialize evaluator.

        Args:
            prediction_windows_minutes: When predictions are made (after post time)
            target_windows_hours: When final engagement is measured
            viral_threshold_percentile: Percentile above which content is "viral"
        """
        self.prediction_windows = prediction_windows_minutes or [5, 15, 30, 60]
        self.target_windows = target_windows_hours or [1, 6, 24, 72]
        self.viral_percentile = viral_threshold_percentile

    def evaluate(
        self,
        predictions: Dict[Tuple[int, int], np.ndarray],
        actuals: Dict[int, np.ndarray],
        timestamps: np.ndarray,
    ) -> EarlyWindowReport:
        """
        Evaluate predictions across all windows.

        Args:
            predictions: Dict of (pred_window, target_window) -> predictions
            actuals: Dict of target_window -> actual engagement
            timestamps: Content creation timestamps

        Returns:
            EarlyWindowReport with all results
        """
        results = []

        for pred_window in self.prediction_windows:
            for target_window in self.target_windows:
                key = (pred_window, target_window)

                if key not in predictions or target_window not in actuals:
                    continue

                preds = predictions[key]
                actual = actuals[target_window]

                result = self._evaluate_window(
                    preds, actual, pred_window, target_window
                )
                results.append(result)

        return EarlyWindowReport(
            results=results,
            viral_threshold_percentile=self.viral_percentile,
        )

    def _evaluate_window(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        pred_window: int,
        target_window: int,
    ) -> WindowResult:
        """Evaluate a single prediction/target window combination."""
        # Regression metrics
        residuals = predictions - actuals
        rmse = np.sqrt(np.mean(residuals ** 2))
        mae = np.mean(np.abs(residuals))

        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((actuals - actuals.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        # Classification metrics (viral vs non-viral)
        viral_threshold = np.percentile(actuals, self.viral_percentile)
        actual_viral = actuals >= viral_threshold
        pred_viral = predictions >= viral_threshold

        n_viral = actual_viral.sum()

        # Precision, recall, F1
        tp = np.sum(pred_viral & actual_viral)
        fp = np.sum(pred_viral & ~actual_viral)
        fn = np.sum(~pred_viral & actual_viral)

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # AUC-ROC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(actual_viral, predictions)
        except Exception:
            auc = 0.5

        return WindowResult(
            prediction_window_minutes=pred_window,
            target_window_hours=target_window,
            rmse=rmse,
            mae=mae,
            r2=r2,
            precision=precision,
            recall=recall,
            f1=f1,
            auc_roc=auc,
            n_samples=len(actuals),
            n_viral=n_viral,
        )

    def compute_early_lift(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        top_k_percent: float = 10.0,
    ) -> float:
        """
        Compute lift for early predictions.

        Measures how much better predictions are vs random
        at identifying top content early.
        """
        k = int(len(predictions) * top_k_percent / 100)

        # Get top-k by prediction
        pred_top_idx = np.argsort(predictions)[-k:]

        # Actual performance of predicted top-k
        actual_of_predicted_top = actuals[pred_top_idx].mean()

        # Random baseline (overall mean)
        random_baseline = actuals.mean()

        lift = actual_of_predicted_top / (random_baseline + 1e-8)
        return lift
