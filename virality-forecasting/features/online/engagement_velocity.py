"""
Engagement velocity features for virality prediction.

Design Decisions:
- Uses exponential moving average for smooth velocity estimates
- Multiple time windows capture different temporal dynamics
- Decay-weighted to emphasize recent engagement
- Handles sparse engagement with interpolation
"""

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np


@dataclass
class EngagementWindow:
    """Sliding window for engagement tracking."""
    window_minutes: int
    events: list[tuple[datetime, float]] = field(default_factory=list)

    def add_event(self, timestamp: datetime, weight: float = 1.0) -> None:
        """Add engagement event to window."""
        self.events.append((timestamp, weight))
        self._prune_old_events(timestamp)

    def _prune_old_events(self, current_time: datetime) -> None:
        """Remove events outside window."""
        cutoff = current_time - timedelta(minutes=self.window_minutes)
        self.events = [(t, w) for t, w in self.events if t >= cutoff]

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def weighted_sum(self) -> float:
        return sum(w for _, w in self.events)


@dataclass
class VelocityFeatures:
    """Container for computed velocity features."""
    content_id: str
    timestamp: datetime

    # Raw counts per window
    count_5m: int = 0
    count_15m: int = 0
    count_1h: int = 0
    count_6h: int = 0
    count_24h: int = 0

    # Weighted counts (by engagement type)
    weighted_5m: float = 0.0
    weighted_15m: float = 0.0
    weighted_1h: float = 0.0
    weighted_6h: float = 0.0
    weighted_24h: float = 0.0

    # Velocity (engagements per minute)
    velocity_5m: float = 0.0
    velocity_15m: float = 0.0
    velocity_1h: float = 0.0
    velocity_6h: float = 0.0
    velocity_24h: float = 0.0

    # Acceleration (change in velocity)
    acceleration_5m_vs_15m: float = 0.0
    acceleration_15m_vs_1h: float = 0.0
    acceleration_1h_vs_6h: float = 0.0

    # Decay-weighted velocity (recent events count more)
    decay_weighted_velocity: float = 0.0

    # Burst detection
    is_bursting: bool = False
    burst_magnitude: float = 0.0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for model input."""
        return np.array([
            self.count_5m, self.count_15m, self.count_1h,
            self.count_6h, self.count_24h,
            self.weighted_5m, self.weighted_15m, self.weighted_1h,
            self.weighted_6h, self.weighted_24h,
            self.velocity_5m, self.velocity_15m, self.velocity_1h,
            self.velocity_6h, self.velocity_24h,
            self.acceleration_5m_vs_15m, self.acceleration_15m_vs_1h,
            self.acceleration_1h_vs_6h,
            self.decay_weighted_velocity,
            float(self.is_bursting), self.burst_magnitude,
        ], dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        """Return feature names for interpretability."""
        return [
            "count_5m", "count_15m", "count_1h", "count_6h", "count_24h",
            "weighted_5m", "weighted_15m", "weighted_1h",
            "weighted_6h", "weighted_24h",
            "velocity_5m", "velocity_15m", "velocity_1h",
            "velocity_6h", "velocity_24h",
            "acceleration_5m_vs_15m", "acceleration_15m_vs_1h",
            "acceleration_1h_vs_6h",
            "decay_weighted_velocity",
            "is_bursting", "burst_magnitude",
        ]


class EngagementVelocityComputer:
    """
    Computes engagement velocity features from event streams.

    Maintains sliding windows per content item and computes
    velocity, acceleration, and burst detection features.
    """

    WINDOW_MINUTES = [5, 15, 60, 360, 1440]  # 5m, 15m, 1h, 6h, 24h

    def __init__(
        self,
        decay_half_life_minutes: float = 30.0,
        burst_threshold_sigma: float = 3.0,
        min_samples_for_stats: int = 5,
    ):
        """
        Initialize velocity computer.

        Args:
            decay_half_life_minutes: Half-life for exponential decay weighting
            burst_threshold_sigma: Standard deviations above mean for burst detection
            min_samples_for_stats: Minimum samples needed for statistical features
        """
        self.decay_half_life = decay_half_life_minutes
        self.burst_threshold_sigma = burst_threshold_sigma
        self.min_samples = min_samples_for_stats

        # Per-content tracking: content_id -> window_minutes -> EngagementWindow
        self._windows: dict[str, dict[int, EngagementWindow]] = defaultdict(
            lambda: {m: EngagementWindow(m) for m in self.WINDOW_MINUTES}
        )

        # Historical velocity stats for burst detection
        self._velocity_history: dict[str, list[float]] = defaultdict(list)

    def add_engagement(
        self,
        content_id: str,
        timestamp: datetime,
        weight: float = 1.0,
    ) -> None:
        """
        Record an engagement event.

        Args:
            content_id: ID of the content receiving engagement
            timestamp: When the engagement occurred
            weight: Engagement weight (e.g., shares > likes)
        """
        windows = self._windows[content_id]
        for window in windows.values():
            window.add_event(timestamp, weight)

    def compute_features(
        self,
        content_id: str,
        current_time: Optional[datetime] = None,
    ) -> VelocityFeatures:
        """
        Compute velocity features for a content item.

        Args:
            content_id: Content to compute features for
            current_time: Reference time (defaults to now)

        Returns:
            VelocityFeatures with all computed metrics
        """
        current_time = current_time or datetime.now(timezone.utc)
        windows = self._windows[content_id]

        # Prune old events
        for window in windows.values():
            window._prune_old_events(current_time)

        features = VelocityFeatures(
            content_id=content_id,
            timestamp=current_time,
        )

        # Compute per-window features
        window_data = {}
        for minutes in self.WINDOW_MINUTES:
            window = windows[minutes]
            count = window.count
            weighted = window.weighted_sum
            velocity = weighted / minutes if minutes > 0 else 0

            window_data[minutes] = {
                "count": count,
                "weighted": weighted,
                "velocity": velocity,
            }

        # Assign to features
        features.count_5m = window_data[5]["count"]
        features.count_15m = window_data[15]["count"]
        features.count_1h = window_data[60]["count"]
        features.count_6h = window_data[360]["count"]
        features.count_24h = window_data[1440]["count"]

        features.weighted_5m = window_data[5]["weighted"]
        features.weighted_15m = window_data[15]["weighted"]
        features.weighted_1h = window_data[60]["weighted"]
        features.weighted_6h = window_data[360]["weighted"]
        features.weighted_24h = window_data[1440]["weighted"]

        features.velocity_5m = window_data[5]["velocity"]
        features.velocity_15m = window_data[15]["velocity"]
        features.velocity_1h = window_data[60]["velocity"]
        features.velocity_6h = window_data[360]["velocity"]
        features.velocity_24h = window_data[1440]["velocity"]

        # Compute acceleration (velocity change between windows)
        features.acceleration_5m_vs_15m = self._compute_acceleration(
            window_data[5]["velocity"],
            window_data[15]["velocity"],
        )
        features.acceleration_15m_vs_1h = self._compute_acceleration(
            window_data[15]["velocity"],
            window_data[60]["velocity"],
        )
        features.acceleration_1h_vs_6h = self._compute_acceleration(
            window_data[60]["velocity"],
            window_data[360]["velocity"],
        )

        # Compute decay-weighted velocity
        features.decay_weighted_velocity = self._compute_decay_weighted_velocity(
            windows[60],  # Use 1h window
            current_time,
        )

        # Burst detection
        is_burst, magnitude = self._detect_burst(content_id, features.velocity_5m)
        features.is_bursting = is_burst
        features.burst_magnitude = magnitude

        # Track velocity history for future burst detection
        self._velocity_history[content_id].append(features.velocity_5m)
        if len(self._velocity_history[content_id]) > 100:
            self._velocity_history[content_id] = self._velocity_history[content_id][-100:]

        return features

    def _compute_acceleration(
        self,
        recent_velocity: float,
        older_velocity: float,
    ) -> float:
        """
        Compute velocity acceleration.

        Positive = speeding up, Negative = slowing down
        """
        if older_velocity < 1e-6:
            return recent_velocity * 10 if recent_velocity > 0 else 0

        return (recent_velocity - older_velocity) / older_velocity

    def _compute_decay_weighted_velocity(
        self,
        window: EngagementWindow,
        current_time: datetime,
    ) -> float:
        """
        Compute velocity with exponential time decay.

        Recent events contribute more than older events.
        """
        if not window.events:
            return 0.0

        decay_rate = math.log(2) / self.decay_half_life
        weighted_sum = 0.0

        for event_time, weight in window.events:
            age_minutes = (current_time - event_time).total_seconds() / 60
            decay_factor = math.exp(-decay_rate * age_minutes)
            weighted_sum += weight * decay_factor

        # Normalize by window duration
        return weighted_sum / window.window_minutes

    def _detect_burst(
        self,
        content_id: str,
        current_velocity: float,
    ) -> tuple[bool, float]:
        """
        Detect if content is experiencing a burst of engagement.

        Uses z-score relative to historical velocity.
        """
        history = self._velocity_history.get(content_id, [])

        if len(history) < self.min_samples:
            return False, 0.0

        mean_velocity = np.mean(history)
        std_velocity = np.std(history)

        if std_velocity < 1e-6:
            return current_velocity > mean_velocity * 2, current_velocity - mean_velocity

        z_score = (current_velocity - mean_velocity) / std_velocity
        is_burst = z_score > self.burst_threshold_sigma

        return is_burst, z_score

    def get_content_ids(self) -> list[str]:
        """Return all tracked content IDs."""
        return list(self._windows.keys())

    def clear_content(self, content_id: str) -> None:
        """Remove tracking for a content item."""
        self._windows.pop(content_id, None)
        self._velocity_history.pop(content_id, None)

    def clear_old_content(self, max_age_hours: float = 72) -> int:
        """
        Remove content that hasn't had recent engagement.

        Returns number of items cleared.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
        to_remove = []

        for content_id, windows in self._windows.items():
            # Check if any window has recent events
            has_recent = False
            for window in windows.values():
                if window.events and window.events[-1][0] >= cutoff:
                    has_recent = True
                    break

            if not has_recent:
                to_remove.append(content_id)

        for content_id in to_remove:
            self.clear_content(content_id)

        return len(to_remove)
