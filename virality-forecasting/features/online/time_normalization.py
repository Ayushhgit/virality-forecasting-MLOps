"""
Time-based feature normalization for virality prediction.

Design Decisions:
- Normalizes engagement by time-of-day and day-of-week patterns
- Uses historical baselines to account for traffic variations
- Handles timezone differences and global content
- Captures content age effects on engagement
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np


@dataclass
class TimeFeatures:
    """Container for time-based features."""
    timestamp: datetime

    # Cyclical time encodings (sin/cos for smooth periodicity)
    hour_sin: float = 0.0
    hour_cos: float = 0.0
    day_of_week_sin: float = 0.0
    day_of_week_cos: float = 0.0
    day_of_month_sin: float = 0.0
    day_of_month_cos: float = 0.0
    month_sin: float = 0.0
    month_cos: float = 0.0

    # Boolean time features
    is_weekend: bool = False
    is_business_hours: bool = False  # 9-17 in dominant timezone
    is_prime_time: bool = False      # 18-22 evening hours

    # Content age features
    content_age_minutes: float = 0.0
    content_age_hours: float = 0.0
    content_age_days: float = 0.0
    log_content_age: float = 0.0

    # Age decay factors
    linear_decay: float = 1.0
    exponential_decay: float = 1.0
    power_decay: float = 1.0

    # Normalized engagement (by expected traffic)
    traffic_multiplier: float = 1.0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for model input."""
        return np.array([
            self.hour_sin, self.hour_cos,
            self.day_of_week_sin, self.day_of_week_cos,
            self.day_of_month_sin, self.day_of_month_cos,
            self.month_sin, self.month_cos,
            float(self.is_weekend), float(self.is_business_hours),
            float(self.is_prime_time),
            self.content_age_minutes, self.content_age_hours,
            self.content_age_days, self.log_content_age,
            self.linear_decay, self.exponential_decay, self.power_decay,
            self.traffic_multiplier,
        ], dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        """Return feature names for interpretability."""
        return [
            "hour_sin", "hour_cos",
            "day_of_week_sin", "day_of_week_cos",
            "day_of_month_sin", "day_of_month_cos",
            "month_sin", "month_cos",
            "is_weekend", "is_business_hours", "is_prime_time",
            "content_age_minutes", "content_age_hours",
            "content_age_days", "log_content_age",
            "linear_decay", "exponential_decay", "power_decay",
            "traffic_multiplier",
        ]


class TimeNormalizer:
    """
    Computes time-based features and normalization factors.

    Handles:
    - Cyclical encoding of time features
    - Content age and decay modeling
    - Traffic pattern normalization
    """

    # Default traffic patterns (relative to average)
    # Index: hour of day (0-23)
    DEFAULT_HOURLY_TRAFFIC = [
        0.3, 0.2, 0.15, 0.1, 0.1, 0.15,  # 0-5: late night
        0.3, 0.5, 0.8, 1.0, 1.1, 1.2,    # 6-11: morning
        1.1, 1.0, 1.0, 1.1, 1.2, 1.3,    # 12-17: afternoon
        1.4, 1.5, 1.5, 1.3, 1.0, 0.6,    # 18-23: evening
    ]

    # Day of week multipliers (0=Monday)
    DEFAULT_DAILY_TRAFFIC = [0.9, 0.95, 1.0, 1.0, 1.1, 1.2, 1.1]

    def __init__(
        self,
        decay_half_life_hours: float = 24.0,
        power_decay_exponent: float = 0.5,
        custom_hourly_traffic: Optional[list[float]] = None,
        custom_daily_traffic: Optional[list[float]] = None,
    ):
        """
        Initialize time normalizer.

        Args:
            decay_half_life_hours: Half-life for exponential decay
            power_decay_exponent: Exponent for power-law decay
            custom_hourly_traffic: Custom hourly traffic pattern
            custom_daily_traffic: Custom daily traffic pattern
        """
        self.decay_half_life = decay_half_life_hours
        self.power_exponent = power_decay_exponent
        self.hourly_traffic = custom_hourly_traffic or self.DEFAULT_HOURLY_TRAFFIC
        self.daily_traffic = custom_daily_traffic or self.DEFAULT_DAILY_TRAFFIC

        # Precompute decay rate
        self._decay_rate = math.log(2) / self.decay_half_life

    def compute_features(
        self,
        current_time: datetime,
        content_created_time: Optional[datetime] = None,
    ) -> TimeFeatures:
        """
        Compute time-based features.

        Args:
            current_time: Current timestamp
            content_created_time: When the content was created

        Returns:
            TimeFeatures with all computed time features
        """
        features = TimeFeatures(timestamp=current_time)

        # Cyclical encodings
        hour = current_time.hour + current_time.minute / 60
        features.hour_sin = math.sin(2 * math.pi * hour / 24)
        features.hour_cos = math.cos(2 * math.pi * hour / 24)

        day_of_week = current_time.weekday()
        features.day_of_week_sin = math.sin(2 * math.pi * day_of_week / 7)
        features.day_of_week_cos = math.cos(2 * math.pi * day_of_week / 7)

        day_of_month = current_time.day
        features.day_of_month_sin = math.sin(2 * math.pi * day_of_month / 31)
        features.day_of_month_cos = math.cos(2 * math.pi * day_of_month / 31)

        month = current_time.month
        features.month_sin = math.sin(2 * math.pi * month / 12)
        features.month_cos = math.cos(2 * math.pi * month / 12)

        # Boolean features
        features.is_weekend = day_of_week >= 5
        features.is_business_hours = 9 <= current_time.hour < 17
        features.is_prime_time = 18 <= current_time.hour < 22

        # Content age features
        if content_created_time:
            age = current_time - content_created_time
            age_minutes = age.total_seconds() / 60
            age_hours = age_minutes / 60
            age_days = age_hours / 24

            features.content_age_minutes = age_minutes
            features.content_age_hours = age_hours
            features.content_age_days = age_days
            features.log_content_age = math.log1p(age_hours)

            # Decay factors
            features.linear_decay = max(0, 1 - age_hours / (self.decay_half_life * 4))
            features.exponential_decay = math.exp(-self._decay_rate * age_hours)
            features.power_decay = 1 / (1 + age_hours) ** self.power_exponent

        # Traffic multiplier
        features.traffic_multiplier = self._compute_traffic_multiplier(current_time)

        return features

    def _compute_traffic_multiplier(self, timestamp: datetime) -> float:
        """
        Compute expected traffic multiplier for timestamp.

        Returns value > 1 for high-traffic times, < 1 for low-traffic.
        """
        hour_factor = self.hourly_traffic[timestamp.hour]
        day_factor = self.daily_traffic[timestamp.weekday()]

        return hour_factor * day_factor

    def normalize_engagement(
        self,
        raw_engagement: float,
        timestamp: datetime,
        content_age_hours: float,
    ) -> float:
        """
        Normalize engagement by expected traffic and content age.

        Allows fair comparison of engagement across different times.

        Args:
            raw_engagement: Raw engagement count
            timestamp: When the engagement was measured
            content_age_hours: Age of content in hours

        Returns:
            Normalized engagement value
        """
        traffic_mult = self._compute_traffic_multiplier(timestamp)

        # Age normalization: older content naturally has more engagement
        age_factor = math.log1p(content_age_hours)
        age_factor = max(age_factor, 1.0)

        # Normalize: divide by expected factors
        normalized = raw_engagement / (traffic_mult * age_factor)

        return normalized

    def compute_expected_engagement(
        self,
        base_rate: float,
        timestamp: datetime,
        content_age_hours: float,
        decay_type: str = "exponential",
    ) -> float:
        """
        Compute expected engagement given base rate and time factors.

        Args:
            base_rate: Base engagement rate (per hour at peak time, age=0)
            timestamp: Current timestamp
            content_age_hours: Age of content
            decay_type: Type of decay (linear, exponential, power)

        Returns:
            Expected engagement count
        """
        traffic_mult = self._compute_traffic_multiplier(timestamp)

        if decay_type == "linear":
            decay = max(0, 1 - content_age_hours / (self.decay_half_life * 4))
        elif decay_type == "exponential":
            decay = math.exp(-self._decay_rate * content_age_hours)
        elif decay_type == "power":
            decay = 1 / (1 + content_age_hours) ** self.power_exponent
        else:
            raise ValueError(f"Unknown decay type: {decay_type}")

        return base_rate * traffic_mult * decay

    def get_peak_hours(self, top_n: int = 5) -> list[int]:
        """Get the top N highest-traffic hours."""
        indexed = list(enumerate(self.hourly_traffic))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return [hour for hour, _ in indexed[:top_n]]

    def get_peak_days(self, top_n: int = 3) -> list[int]:
        """Get the top N highest-traffic days (0=Monday)."""
        indexed = list(enumerate(self.daily_traffic))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return [day for day, _ in indexed[:top_n]]


class ContentAgeTracker:
    """
    Tracks content age and computes age-based features.

    Useful for batch feature computation where content creation
    times need to be looked up.
    """

    def __init__(self):
        self._creation_times: dict[str, datetime] = {}

    def register_content(self, content_id: str, created_at: datetime) -> None:
        """Register content creation time."""
        self._creation_times[content_id] = created_at

    def get_age(
        self,
        content_id: str,
        reference_time: Optional[datetime] = None,
    ) -> Optional[timedelta]:
        """Get content age as timedelta."""
        created_at = self._creation_times.get(content_id)
        if created_at is None:
            return None

        reference_time = reference_time or datetime.now(timezone.utc)
        return reference_time - created_at

    def get_age_hours(
        self,
        content_id: str,
        reference_time: Optional[datetime] = None,
    ) -> Optional[float]:
        """Get content age in hours."""
        age = self.get_age(content_id, reference_time)
        if age is None:
            return None
        return age.total_seconds() / 3600

    def prune_old(self, max_age_days: float = 7) -> int:
        """Remove content older than max_age_days."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        old_ids = [
            cid for cid, created in self._creation_times.items()
            if created < cutoff
        ]
        for cid in old_ids:
            del self._creation_times[cid]
        return len(old_ids)
