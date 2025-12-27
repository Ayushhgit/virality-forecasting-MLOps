"""
Delayed label evaluation for production virality prediction.

Handles the reality that true engagement labels arrive with delay.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PendingPrediction:
    """A prediction waiting for its label."""
    content_id: str
    prediction: float
    uncertainty: float
    predicted_at: datetime
    target_window_hours: int
    label_expected_at: datetime
    label: Optional[float] = None
    labeled_at: Optional[datetime] = None


@dataclass
class DelayedEvalResult:
    """Results from delayed label evaluation."""
    window_hours: int
    predictions_made: int
    labels_received: int
    pending: int

    # Metrics (only for labeled predictions)
    rmse: Optional[float] = None
    mae: Optional[float] = None
    correlation: Optional[float] = None

    # Timing stats
    avg_label_delay_hours: Optional[float] = None
    max_label_delay_hours: Optional[float] = None


class DelayedLabelEvaluator:
    """
    Evaluates predictions as labels become available.

    Handles:
    - Tracking pending predictions
    - Matching incoming labels
    - Progressive evaluation as labels arrive
    """

    def __init__(
        self,
        target_windows_hours: List[int] = None,
        max_pending_age_hours: float = 168.0,
    ):
        self.target_windows = target_windows_hours or [1, 6, 24, 72]
        self.max_pending_age = max_pending_age_hours

        # Pending predictions by content_id
        self._pending: Dict[str, List[PendingPrediction]] = {}

        # Completed predictions (for evaluation)
        self._completed: List[PendingPrediction] = []

    def register_prediction(
        self,
        content_id: str,
        prediction: float,
        uncertainty: float,
        predicted_at: datetime,
        target_window_hours: int,
    ) -> None:
        """Register a new prediction awaiting its label."""
        label_expected = predicted_at + timedelta(hours=target_window_hours)

        pending = PendingPrediction(
            content_id=content_id,
            prediction=prediction,
            uncertainty=uncertainty,
            predicted_at=predicted_at,
            target_window_hours=target_window_hours,
            label_expected_at=label_expected,
        )

        if content_id not in self._pending:
            self._pending[content_id] = []
        self._pending[content_id].append(pending)

    def receive_label(
        self,
        content_id: str,
        label: float,
        observed_at: datetime,
    ) -> int:
        """
        Receive a label for content.

        Returns number of predictions matched.
        """
        if content_id not in self._pending:
            return 0

        matched = 0
        remaining = []

        for pred in self._pending[content_id]:
            # Check if this label is for this prediction's window
            hours_since_prediction = (observed_at - pred.predicted_at).total_seconds() / 3600

            if abs(hours_since_prediction - pred.target_window_hours) < 1.0:
                pred.label = label
                pred.labeled_at = observed_at
                self._completed.append(pred)
                matched += 1
            else:
                remaining.append(pred)

        if remaining:
            self._pending[content_id] = remaining
        else:
            del self._pending[content_id]

        return matched

    def evaluate(
        self,
        window_hours: Optional[int] = None,
    ) -> DelayedEvalResult:
        """
        Evaluate predictions for a specific window.

        Args:
            window_hours: Target window to evaluate (all if None)
        """
        if window_hours:
            completed = [p for p in self._completed if p.target_window_hours == window_hours]
            pending_count = sum(
                1 for preds in self._pending.values()
                for p in preds
                if p.target_window_hours == window_hours
            )
        else:
            completed = self._completed
            pending_count = sum(len(preds) for preds in self._pending.values())

        if not completed:
            return DelayedEvalResult(
                window_hours=window_hours or 0,
                predictions_made=len(completed) + pending_count,
                labels_received=0,
                pending=pending_count,
            )

        predictions = np.array([p.prediction for p in completed])
        labels = np.array([p.label for p in completed])

        residuals = predictions - labels
        rmse = np.sqrt(np.mean(residuals ** 2))
        mae = np.mean(np.abs(residuals))

        if len(predictions) > 1:
            correlation = np.corrcoef(predictions, labels)[0, 1]
        else:
            correlation = None

        # Timing stats
        delays = [
            (p.labeled_at - p.label_expected_at).total_seconds() / 3600
            for p in completed
            if p.labeled_at
        ]

        avg_delay = np.mean(delays) if delays else None
        max_delay = np.max(delays) if delays else None

        return DelayedEvalResult(
            window_hours=window_hours or 0,
            predictions_made=len(completed) + pending_count,
            labels_received=len(completed),
            pending=pending_count,
            rmse=rmse,
            mae=mae,
            correlation=correlation,
            avg_label_delay_hours=avg_delay,
            max_label_delay_hours=max_delay,
        )

    def prune_old_pending(self) -> int:
        """Remove old pending predictions that will never get labels."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.max_pending_age)
        removed = 0

        for content_id in list(self._pending.keys()):
            original = len(self._pending[content_id])
            self._pending[content_id] = [
                p for p in self._pending[content_id]
                if p.predicted_at >= cutoff
            ]
            removed += original - len(self._pending[content_id])

            if not self._pending[content_id]:
                del self._pending[content_id]

        return removed

    @property
    def pending_count(self) -> int:
        return sum(len(preds) for preds in self._pending.values())

    @property
    def completed_count(self) -> int:
        return len(self._completed)
