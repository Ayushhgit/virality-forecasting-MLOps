"""
Historical baseline computation for virality prediction.

Design Decisions:
- Computes percentile baselines for relative comparisons
- Stratified by platform, subreddit/topic, time-of-day
- Uses temporal splits to prevent leakage
- Efficient computation using approximate quantiles
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BaselineStats:
    """Statistical baselines for a cohort."""
    cohort_key: str
    sample_count: int
    computed_at: datetime

    # Central tendency
    mean: float = 0.0
    median: float = 0.0

    # Percentiles
    p25: float = 0.0
    p50: float = 0.0
    p75: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0

    # Spread
    std: float = 0.0
    iqr: float = 0.0  # Interquartile range
    min_val: float = 0.0
    max_val: float = 0.0

    # Distribution shape
    skewness: float = 0.0
    kurtosis: float = 0.0

    def percentile_rank(self, value: float) -> float:
        """
        Estimate percentile rank of a value.

        Uses linear interpolation between known percentiles.
        """
        percentiles = [
            (0, self.min_val),
            (25, self.p25),
            (50, self.p50),
            (75, self.p75),
            (90, self.p90),
            (95, self.p95),
            (99, self.p99),
            (100, self.max_val),
        ]

        for i in range(len(percentiles) - 1):
            p1, v1 = percentiles[i]
            p2, v2 = percentiles[i + 1]

            if v1 <= value <= v2:
                if v2 == v1:
                    return (p1 + p2) / 2
                ratio = (value - v1) / (v2 - v1)
                return p1 + ratio * (p2 - p1)

        # Value outside observed range
        if value < self.min_val:
            return 0.0
        return 100.0

    def z_score(self, value: float) -> float:
        """Compute z-score relative to baseline."""
        if self.std < 1e-6:
            return 0.0
        return (value - self.mean) / self.std


@dataclass
class HistoricalFeatures:
    """Container for historical comparison features."""
    content_id: str

    # Relative to overall baseline
    overall_percentile: float = 50.0
    overall_z_score: float = 0.0

    # Relative to platform baseline
    platform_percentile: float = 50.0
    platform_z_score: float = 0.0

    # Relative to topic/subreddit baseline
    topic_percentile: float = 50.0
    topic_z_score: float = 0.0

    # Relative to time-of-day baseline
    time_percentile: float = 50.0
    time_z_score: float = 0.0

    # Author relative performance
    author_percentile: float = 50.0  # vs author's own history
    author_above_avg: bool = False

    # Combined score
    composite_percentile: float = 50.0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for model input."""
        return np.array([
            self.overall_percentile, self.overall_z_score,
            self.platform_percentile, self.platform_z_score,
            self.topic_percentile, self.topic_z_score,
            self.time_percentile, self.time_z_score,
            self.author_percentile, float(self.author_above_avg),
            self.composite_percentile,
        ], dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        """Return feature names for interpretability."""
        return [
            "overall_percentile", "overall_z_score",
            "platform_percentile", "platform_z_score",
            "topic_percentile", "topic_z_score",
            "time_percentile", "time_z_score",
            "author_percentile", "author_above_avg",
            "composite_percentile",
        ]


class HistoricalBaselineComputer:
    """
    Computes and maintains historical baselines for engagement metrics.

    Baselines are stratified by:
    - Platform (Reddit, Twitter, etc.)
    - Topic/Subreddit
    - Time of day (bucketed)
    - Author
    """

    def __init__(
        self,
        lookback_days: int = 90,
        min_samples: int = 30,
        time_buckets: int = 6,  # 4-hour buckets
    ):
        """
        Initialize baseline computer.

        Args:
            lookback_days: How many days of history to use
            min_samples: Minimum samples needed for reliable baseline
            time_buckets: Number of time-of-day buckets (24 / n hours each)
        """
        self.lookback_days = lookback_days
        self.min_samples = min_samples
        self.time_buckets = time_buckets
        self.hours_per_bucket = 24 // time_buckets

        # Baselines by stratification
        self._overall_baseline: Optional[BaselineStats] = None
        self._platform_baselines: dict[str, BaselineStats] = {}
        self._topic_baselines: dict[str, BaselineStats] = {}
        self._time_baselines: dict[int, BaselineStats] = {}
        self._author_baselines: dict[str, BaselineStats] = {}

        # Raw data storage (for recomputation)
        self._data: list[dict] = []

    def add_observation(
        self,
        content_id: str,
        engagement: float,
        platform: str,
        topic: Optional[str],
        author_id: str,
        timestamp: datetime,
    ) -> None:
        """
        Add a historical observation.

        Args:
            content_id: Unique content identifier
            engagement: Engagement metric value
            platform: Platform name
            topic: Topic/subreddit (optional)
            author_id: Author identifier
            timestamp: When the content was posted
        """
        self._data.append({
            "content_id": content_id,
            "engagement": engagement,
            "platform": platform,
            "topic": topic,
            "author_id": author_id,
            "timestamp": timestamp,
            "time_bucket": timestamp.hour // self.hours_per_bucket,
        })

    def compute_baselines(self, reference_date: Optional[datetime] = None) -> None:
        """
        Compute all baselines from stored data.

        Args:
            reference_date: Compute baselines as of this date (for backtesting)
        """
        reference_date = reference_date or datetime.now(timezone.utc)
        cutoff = reference_date - timedelta(days=self.lookback_days)

        # Filter to lookback window
        valid_data = [d for d in self._data if d["timestamp"] >= cutoff and d["timestamp"] < reference_date]

        if len(valid_data) < self.min_samples:
            logger.warning(f"Insufficient data for baselines: {len(valid_data)} samples")
            return

        # Overall baseline
        all_engagements = [d["engagement"] for d in valid_data]
        self._overall_baseline = self._compute_stats("overall", all_engagements, reference_date)

        # Platform baselines
        by_platform = defaultdict(list)
        for d in valid_data:
            by_platform[d["platform"]].append(d["engagement"])

        self._platform_baselines = {}
        for platform, engagements in by_platform.items():
            if len(engagements) >= self.min_samples:
                self._platform_baselines[platform] = self._compute_stats(
                    f"platform:{platform}", engagements, reference_date
                )

        # Topic baselines
        by_topic = defaultdict(list)
        for d in valid_data:
            if d["topic"]:
                by_topic[d["topic"]].append(d["engagement"])

        self._topic_baselines = {}
        for topic, engagements in by_topic.items():
            if len(engagements) >= self.min_samples:
                self._topic_baselines[topic] = self._compute_stats(
                    f"topic:{topic}", engagements, reference_date
                )

        # Time baselines
        by_time = defaultdict(list)
        for d in valid_data:
            by_time[d["time_bucket"]].append(d["engagement"])

        self._time_baselines = {}
        for bucket, engagements in by_time.items():
            if len(engagements) >= self.min_samples:
                self._time_baselines[bucket] = self._compute_stats(
                    f"time:{bucket}", engagements, reference_date
                )

        # Author baselines
        by_author = defaultdict(list)
        for d in valid_data:
            by_author[d["author_id"]].append(d["engagement"])

        self._author_baselines = {}
        for author, engagements in by_author.items():
            # Lower threshold for author baselines (personal history)
            if len(engagements) >= 5:
                self._author_baselines[author] = self._compute_stats(
                    f"author:{author}", engagements, reference_date
                )

        logger.info(
            f"Computed baselines: overall={len(valid_data)}, "
            f"platforms={len(self._platform_baselines)}, "
            f"topics={len(self._topic_baselines)}, "
            f"authors={len(self._author_baselines)}"
        )

    def _compute_stats(
        self,
        cohort_key: str,
        values: list[float],
        reference_date: datetime,
    ) -> BaselineStats:
        """Compute statistics for a cohort."""
        arr = np.array(values)

        # Handle edge case
        if len(arr) == 0:
            return BaselineStats(
                cohort_key=cohort_key,
                sample_count=0,
                computed_at=reference_date,
            )

        percentiles = np.percentile(arr, [25, 50, 75, 90, 95, 99])

        # Compute skewness and kurtosis safely
        if len(arr) > 2 and np.std(arr) > 1e-6:
            from scipy import stats
            skewness = float(stats.skew(arr))
            kurtosis = float(stats.kurtosis(arr))
        else:
            skewness = 0.0
            kurtosis = 0.0

        return BaselineStats(
            cohort_key=cohort_key,
            sample_count=len(arr),
            computed_at=reference_date,
            mean=float(np.mean(arr)),
            median=float(np.median(arr)),
            p25=float(percentiles[0]),
            p50=float(percentiles[1]),
            p75=float(percentiles[2]),
            p90=float(percentiles[3]),
            p95=float(percentiles[4]),
            p99=float(percentiles[5]),
            std=float(np.std(arr)),
            iqr=float(percentiles[2] - percentiles[0]),
            min_val=float(np.min(arr)),
            max_val=float(np.max(arr)),
            skewness=skewness,
            kurtosis=kurtosis,
        )

    def compute_features(
        self,
        content_id: str,
        engagement: float,
        platform: str,
        topic: Optional[str],
        author_id: str,
        timestamp: datetime,
    ) -> HistoricalFeatures:
        """
        Compute historical comparison features for content.

        Args:
            content_id: Content identifier
            engagement: Current engagement value
            platform: Platform name
            topic: Topic/subreddit
            author_id: Author identifier
            timestamp: Content timestamp

        Returns:
            HistoricalFeatures with comparison metrics
        """
        features = HistoricalFeatures(content_id=content_id)

        # Overall baseline
        if self._overall_baseline:
            features.overall_percentile = self._overall_baseline.percentile_rank(engagement)
            features.overall_z_score = self._overall_baseline.z_score(engagement)

        # Platform baseline
        if platform in self._platform_baselines:
            baseline = self._platform_baselines[platform]
            features.platform_percentile = baseline.percentile_rank(engagement)
            features.platform_z_score = baseline.z_score(engagement)

        # Topic baseline
        if topic and topic in self._topic_baselines:
            baseline = self._topic_baselines[topic]
            features.topic_percentile = baseline.percentile_rank(engagement)
            features.topic_z_score = baseline.z_score(engagement)

        # Time baseline
        time_bucket = timestamp.hour // self.hours_per_bucket
        if time_bucket in self._time_baselines:
            baseline = self._time_baselines[time_bucket]
            features.time_percentile = baseline.percentile_rank(engagement)
            features.time_z_score = baseline.z_score(engagement)

        # Author baseline
        if author_id in self._author_baselines:
            baseline = self._author_baselines[author_id]
            features.author_percentile = baseline.percentile_rank(engagement)
            features.author_above_avg = engagement > baseline.mean

        # Composite: weighted average of percentiles
        percentiles = [
            features.overall_percentile,
            features.platform_percentile,
            features.topic_percentile,
        ]
        weights = [0.3, 0.4, 0.3]
        features.composite_percentile = sum(p * w for p, w in zip(percentiles, weights))

        return features

    def get_baseline(self, stratification: str, key: Optional[str] = None) -> Optional[BaselineStats]:
        """
        Get a specific baseline.

        Args:
            stratification: One of 'overall', 'platform', 'topic', 'time', 'author'
            key: Key for non-overall stratifications

        Returns:
            BaselineStats or None if not available
        """
        if stratification == "overall":
            return self._overall_baseline
        elif stratification == "platform":
            return self._platform_baselines.get(key)
        elif stratification == "topic":
            return self._topic_baselines.get(key)
        elif stratification == "time":
            return self._time_baselines.get(int(key) if key else 0)
        elif stratification == "author":
            return self._author_baselines.get(key)
        return None

    def prune_old_data(self, reference_date: Optional[datetime] = None) -> int:
        """Remove data older than lookback window."""
        reference_date = reference_date or datetime.now(timezone.utc)
        cutoff = reference_date - timedelta(days=self.lookback_days)

        original_size = len(self._data)
        self._data = [d for d in self._data if d["timestamp"] >= cutoff]

        removed = original_size - len(self._data)
        if removed > 0:
            logger.info(f"Pruned {removed} old observations")

        return removed
