"""
Unified feature store for virality prediction.

Design Decisions:
- Abstracts storage backend (Redis, in-memory, etc.)
- Provides consistent interface for online and offline features
- Handles feature versioning and TTL
- Supports point-in-time retrieval for training
"""

import json
import logging
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# Feature groups with their feature names (module-level for easy import)
FEATURE_GROUPS = {
    "velocity": [
        "count_5m", "count_15m", "count_1h", "count_6h", "count_24h",
        "weighted_5m", "weighted_15m", "weighted_1h", "weighted_6h", "weighted_24h",
        "velocity_5m", "velocity_15m", "velocity_1h", "velocity_6h", "velocity_24h",
        "acceleration_5m_vs_15m", "acceleration_15m_vs_1h", "acceleration_1h_vs_6h",
        "decay_weighted_velocity", "is_bursting", "burst_magnitude",
    ],
    "sentiment": [
        "current_positive", "current_negative", "current_neutral",
        "current_compound", "mean_compound", "std_compound",
        "mean_polarity", "positive_ratio", "negative_ratio",
        "neutral_ratio", "sentiment_volatility", "polarity_volatility",
        "sentiment_range", "sentiment_trend", "volatility_trend",
        "controversy_score", "num_samples",
    ],
    "time": [
        "hour_sin", "hour_cos",
        "day_of_week_sin", "day_of_week_cos",
        "day_of_month_sin", "day_of_month_cos",
        "month_sin", "month_cos",
        "is_weekend", "is_business_hours", "is_prime_time",
        "content_age_minutes", "content_age_hours",
        "content_age_days", "log_content_age",
        "linear_decay", "exponential_decay", "power_decay",
        "traffic_multiplier",
    ],
    "historical": [
        "overall_percentile", "overall_z_score",
        "platform_percentile", "platform_z_score",
        "topic_percentile", "topic_z_score",
        "time_percentile", "time_z_score",
        "author_percentile", "author_above_avg",
        "composite_percentile",
    ],
    "author": [
        "follower_count", "following_count", "account_age_days",
        "historical_viral_rate", "avg_engagement_rate", "verified",
    ],
    "content": [
        "text_length", "has_media", "media_type_image", "media_type_video",
        "media_type_gif", "num_hashtags", "num_mentions",
    ],
    "graph": [
        "influence_score", "pagerank", "in_degree", "out_degree",
        "clustering_coefficient", "betweenness_centrality",
    ],
}


@dataclass
class FeatureVector:
    """Container for a set of features."""
    content_id: str
    timestamp: datetime
    features: dict[str, float]
    version: str = "v1"

    def to_array(self, feature_order: list[str]) -> np.ndarray:
        """Convert to numpy array with specified feature ordering."""
        return np.array([self.features.get(name, 0.0) for name in feature_order], dtype=np.float32)

    @classmethod
    def from_array(
        cls,
        content_id: str,
        array: np.ndarray,
        feature_names: list[str],
        timestamp: Optional[datetime] = None,
    ) -> "FeatureVector":
        """Create from numpy array with feature names."""
        features = {name: float(val) for name, val in zip(feature_names, array)}
        return cls(
            content_id=content_id,
            timestamp=timestamp or datetime.now(timezone.utc),
            features=features,
        )

    def merge(self, other: "FeatureVector") -> "FeatureVector":
        """Merge features from another vector (other overwrites on conflict)."""
        merged_features = {**self.features, **other.features}
        return FeatureVector(
            content_id=self.content_id,
            timestamp=max(self.timestamp, other.timestamp),
            features=merged_features,
        )


class FeatureStoreBackend(ABC):
    """Abstract backend for feature storage."""

    @abstractmethod
    def get(self, key: str) -> Optional[dict]:
        """Get feature dict by key."""
        pass

    @abstractmethod
    def set(self, key: str, value: dict, ttl_seconds: Optional[int] = None) -> None:
        """Set feature dict with optional TTL."""
        pass

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete a key."""
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        pass


class InMemoryBackend(FeatureStoreBackend):
    """In-memory feature store backend for testing/development."""

    def __init__(self):
        self._store: dict[str, tuple[dict, Optional[datetime]]] = {}

    def get(self, key: str) -> Optional[dict]:
        if key not in self._store:
            return None

        value, expires_at = self._store[key]

        if expires_at and datetime.now(timezone.utc) > expires_at:
            del self._store[key]
            return None

        return value

    def set(self, key: str, value: dict, ttl_seconds: Optional[int] = None) -> None:
        expires_at = None
        if ttl_seconds:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        self._store[key] = (value, expires_at)

    def delete(self, key: str) -> bool:
        if key in self._store:
            del self._store[key]
            return True
        return False

    def exists(self, key: str) -> bool:
        return self.get(key) is not None

    def clear(self) -> None:
        """Clear all stored features."""
        self._store.clear()

    def size(self) -> int:
        """Return number of stored keys."""
        return len(self._store)


class RedisBackend(FeatureStoreBackend):
    """Redis-based feature store backend for production."""

    def __init__(self, redis_url: str = "redis://localhost:6379", prefix: str = "virality"):
        self.redis_url = redis_url
        self.prefix = prefix
        self._client = None

    def _get_client(self):
        """Lazy initialization of Redis client."""
        if self._client is None:
            try:
                import redis
                self._client = redis.from_url(self.redis_url)
            except ImportError:
                raise ImportError("redis package required for RedisBackend")
        return self._client

    def _make_key(self, key: str) -> str:
        """Add prefix to key."""
        return f"{self.prefix}:{key}"

    def get(self, key: str) -> Optional[dict]:
        client = self._get_client()
        data = client.get(self._make_key(key))
        if data is None:
            return None
        return json.loads(data)

    def set(self, key: str, value: dict, ttl_seconds: Optional[int] = None) -> None:
        client = self._get_client()
        serialized = json.dumps(value)
        if ttl_seconds:
            client.setex(self._make_key(key), ttl_seconds, serialized)
        else:
            client.set(self._make_key(key), serialized)

    def delete(self, key: str) -> bool:
        client = self._get_client()
        return client.delete(self._make_key(key)) > 0

    def exists(self, key: str) -> bool:
        client = self._get_client()
        return client.exists(self._make_key(key)) > 0


class FeatureStore:
    """
    Unified feature store for virality prediction system.

    Provides:
    - Storage and retrieval of feature vectors
    - Feature versioning
    - Point-in-time feature retrieval
    - Batch operations
    """

    # Reference module-level FEATURE_GROUPS
    FEATURE_GROUPS = FEATURE_GROUPS

    def __init__(
        self,
        backend: Optional[FeatureStoreBackend] = None,
        ttl_hours: int = 168,  # 7 days
        version: str = "v1",
    ):
        """
        Initialize feature store.

        Args:
            backend: Storage backend (defaults to in-memory)
            ttl_hours: Default TTL for features
            version: Feature version for schema evolution
        """
        self.backend = backend or InMemoryBackend()
        self.ttl_seconds = ttl_hours * 3600
        self.version = version

    def _make_key(self, content_id: str, group: Optional[str] = None) -> str:
        """Generate storage key."""
        if group:
            return f"features:{self.version}:{content_id}:{group}"
        return f"features:{self.version}:{content_id}"

    def store_features(
        self,
        content_id: str,
        features: dict[str, float],
        group: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        """
        Store features for a content item.

        Args:
            content_id: Content identifier
            features: Feature name -> value mapping
            group: Optional feature group name
            timestamp: When features were computed
            ttl_seconds: Custom TTL (uses default if not provided)
        """
        timestamp = timestamp or datetime.now(timezone.utc)

        data = {
            "content_id": content_id,
            "features": features,
            "timestamp": timestamp.isoformat(),
            "version": self.version,
        }

        key = self._make_key(content_id, group)
        self.backend.set(key, data, ttl_seconds or self.ttl_seconds)

    def get_features(
        self,
        content_id: str,
        groups: Optional[list[str]] = None,
    ) -> Optional[FeatureVector]:
        """
        Retrieve features for a content item.

        Args:
            content_id: Content identifier
            groups: Feature groups to retrieve (all if None)

        Returns:
            FeatureVector or None if not found
        """
        all_features = {}
        latest_timestamp = None

        if groups is None:
            # Try to get combined features first
            data = self.backend.get(self._make_key(content_id))
            if data:
                all_features = data["features"]
                latest_timestamp = datetime.fromisoformat(data["timestamp"])
            else:
                groups = list(self.FEATURE_GROUPS.keys())

        if groups:
            for group in groups:
                data = self.backend.get(self._make_key(content_id, group))
                if data:
                    all_features.update(data["features"])
                    ts = datetime.fromisoformat(data["timestamp"])
                    if latest_timestamp is None or ts > latest_timestamp:
                        latest_timestamp = ts

        if not all_features:
            return None

        return FeatureVector(
            content_id=content_id,
            timestamp=latest_timestamp or datetime.now(timezone.utc),
            features=all_features,
            version=self.version,
        )

    def get_features_batch(
        self,
        content_ids: list[str],
        groups: Optional[list[str]] = None,
    ) -> dict[str, Optional[FeatureVector]]:
        """
        Retrieve features for multiple content items.

        Args:
            content_ids: List of content identifiers
            groups: Feature groups to retrieve

        Returns:
            Dict mapping content_id to FeatureVector (or None)
        """
        return {cid: self.get_features(cid, groups) for cid in content_ids}

    def store_feature_vector(
        self,
        vector: FeatureVector,
        group: Optional[str] = None,
    ) -> None:
        """Store a complete feature vector."""
        self.store_features(
            content_id=vector.content_id,
            features=vector.features,
            group=group,
            timestamp=vector.timestamp,
        )

    def delete_features(self, content_id: str, group: Optional[str] = None) -> bool:
        """Delete features for a content item."""
        return self.backend.delete(self._make_key(content_id, group))

    def exists(self, content_id: str, group: Optional[str] = None) -> bool:
        """Check if features exist for content."""
        return self.backend.exists(self._make_key(content_id, group))

    def get_all_feature_names(self) -> list[str]:
        """Get all feature names across all groups."""
        all_names = []
        for group_features in self.FEATURE_GROUPS.values():
            all_names.extend(group_features)
        return all_names

    def get_feature_names(self, groups: list[str]) -> list[str]:
        """Get feature names for specified groups."""
        names = []
        for group in groups:
            if group in self.FEATURE_GROUPS:
                names.extend(self.FEATURE_GROUPS[group])
        return names

    def validate_features(
        self,
        vector: FeatureVector,
        required_groups: Optional[list[str]] = None,
    ) -> tuple[bool, list[str]]:
        """
        Validate that a feature vector has all required features.

        Returns:
            Tuple of (is_valid, list of missing features)
        """
        required_features = set()
        if required_groups:
            for group in required_groups:
                required_features.update(self.FEATURE_GROUPS.get(group, []))
        else:
            required_features = set(self.get_all_feature_names())

        present_features = set(vector.features.keys())
        missing = required_features - present_features

        return len(missing) == 0, list(missing)


class PointInTimeFeatureStore(FeatureStore):
    """
    Feature store with point-in-time retrieval for training.

    Maintains historical feature versions to prevent leakage
    during training data generation.
    """

    def __init__(
        self,
        backend: Optional[FeatureStoreBackend] = None,
        ttl_hours: int = 168,
        version: str = "v1",
        max_history_per_content: int = 100,
    ):
        super().__init__(backend, ttl_hours, version)
        self.max_history = max_history_per_content
        self._history: dict[str, list[tuple[datetime, dict]]] = {}

    def store_features(
        self,
        content_id: str,
        features: dict[str, float],
        group: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        """Store features with historical tracking."""
        super().store_features(content_id, features, group, timestamp, ttl_seconds)

        # Track history
        timestamp = timestamp or datetime.now(timezone.utc)
        if content_id not in self._history:
            self._history[content_id] = []

        self._history[content_id].append((timestamp, features.copy()))

        # Prune old history
        if len(self._history[content_id]) > self.max_history:
            self._history[content_id] = self._history[content_id][-self.max_history:]

    def get_features_at_time(
        self,
        content_id: str,
        as_of: datetime,
    ) -> Optional[FeatureVector]:
        """
        Get features as they were at a specific point in time.

        Used for training data generation to prevent leakage.

        Args:
            content_id: Content identifier
            as_of: Get features as of this timestamp

        Returns:
            FeatureVector with features available at that time
        """
        if content_id not in self._history:
            return None

        # Find most recent features before as_of
        valid_entries = [
            (ts, feat) for ts, feat in self._history[content_id]
            if ts <= as_of
        ]

        if not valid_entries:
            return None

        # Sort and get most recent
        valid_entries.sort(key=lambda x: x[0])
        timestamp, features = valid_entries[-1]

        return FeatureVector(
            content_id=content_id,
            timestamp=timestamp,
            features=features,
            version=self.version,
        )
