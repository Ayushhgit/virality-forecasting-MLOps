"""
Canonical event schemas for the virality forecasting system.

Design Decisions:
- Immutable dataclasses for thread safety and hashability
- Strict typing with validation at construction time
- Platform-agnostic base schema with platform-specific extensions
- Separate content events from engagement events for proper temporal ordering
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
import hashlib
import uuid


class Platform(str, Enum):
    """Supported social media platforms."""
    REDDIT = "reddit"
    TWITTER = "twitter"
    SYNTHETIC = "synthetic"


class EventType(str, Enum):
    """Types of events in the system."""
    CONTENT_CREATED = "content_created"
    ENGAGEMENT = "engagement"
    CONTENT_UPDATED = "content_updated"
    USER_ACTION = "user_action"


class EngagementType(str, Enum):
    """Types of engagement actions."""
    LIKE = "like"
    SHARE = "share"
    COMMENT = "comment"
    RETWEET = "retweet"
    UPVOTE = "upvote"
    DOWNVOTE = "downvote"
    SAVE = "save"
    CLICK = "click"


@dataclass(frozen=True)
class UserProfile:
    """
    Anonymized user profile for influence scoring.

    Note: We intentionally avoid storing PII. User IDs are hashed
    and profile data is limited to behavioral signals.
    """
    user_id_hash: str
    platform: Platform
    account_age_days: int
    follower_count: int
    following_count: int
    historical_viral_rate: float  # % of posts that went viral
    avg_engagement_rate: float
    verified: bool = False

    @classmethod
    def from_raw_id(cls, raw_user_id: str, platform: Platform, **kwargs) -> "UserProfile":
        """Create profile with hashed user ID for privacy."""
        user_id_hash = hashlib.sha256(
            f"{platform.value}:{raw_user_id}".encode()
        ).hexdigest()[:16]
        return cls(user_id_hash=user_id_hash, platform=platform, **kwargs)


@dataclass(frozen=True)
class ContentEvent:
    """
    Represents a piece of content posted to a social platform.

    This is the primary entity we're predicting virality for.
    Immutable after creation to ensure consistency in feature computation.
    """
    event_id: str
    content_id: str
    platform: Platform
    event_type: EventType
    timestamp: datetime

    # Content features
    text: str
    text_length: int
    has_media: bool
    media_type: Optional[str]  # image, video, gif, link

    # Author information (anonymized)
    author: UserProfile

    # Platform-specific metadata
    subreddit: Optional[str] = None  # Reddit
    hashtags: tuple[str, ...] = field(default_factory=tuple)  # Twitter
    mentions: tuple[str, ...] = field(default_factory=tuple)

    # Initial engagement (at time of collection)
    initial_score: int = 0
    initial_comments: int = 0

    # Processing metadata
    ingestion_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self):
        """Validate event data after initialization."""
        if not self.content_id:
            raise ValueError("content_id cannot be empty")
        if not self.text and not self.has_media:
            raise ValueError("Content must have either text or media")
        if self.text_length < 0:
            raise ValueError("text_length cannot be negative")

    @classmethod
    def create(
        cls,
        content_id: str,
        platform: Platform,
        text: str,
        author: UserProfile,
        **kwargs
    ) -> "ContentEvent":
        """Factory method with auto-generated event ID and computed fields."""
        return cls(
            event_id=str(uuid.uuid4()),
            content_id=content_id,
            platform=platform,
            event_type=EventType.CONTENT_CREATED,
            timestamp=kwargs.pop("timestamp", datetime.now(timezone.utc)),
            text=text,
            text_length=len(text),
            has_media=kwargs.get("media_type") is not None,
            author=author,
            **kwargs
        )

    def content_hash(self) -> str:
        """Generate deterministic hash for deduplication."""
        content = f"{self.platform.value}:{self.content_id}:{self.text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()


@dataclass(frozen=True)
class EngagementEvent:
    """
    Represents an engagement action on content.

    These events arrive as a time series and are used to compute
    engagement velocity and other temporal features.
    """
    event_id: str
    content_id: str
    platform: Platform
    event_type: EventType
    timestamp: datetime

    # Engagement details
    engagement_type: EngagementType
    actor_id_hash: str  # Who performed the action

    # For weighted engagement
    weight: float = 1.0  # Some engagements worth more (shares > likes)

    # Cascade information
    parent_engagement_id: Optional[str] = None  # For reply chains
    depth: int = 0  # Depth in cascade tree

    # Processing metadata
    ingestion_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def create(
        cls,
        content_id: str,
        platform: Platform,
        engagement_type: EngagementType,
        actor_id: str,
        **kwargs
    ) -> "EngagementEvent":
        """Factory method with auto-generated fields."""
        actor_hash = hashlib.sha256(
            f"{platform.value}:{actor_id}".encode()
        ).hexdigest()[:16]

        # Weight different engagement types
        weights = {
            EngagementType.SHARE: 3.0,
            EngagementType.RETWEET: 3.0,
            EngagementType.COMMENT: 2.0,
            EngagementType.SAVE: 1.5,
            EngagementType.LIKE: 1.0,
            EngagementType.UPVOTE: 1.0,
            EngagementType.DOWNVOTE: -0.5,
            EngagementType.CLICK: 0.5,
        }

        return cls(
            event_id=str(uuid.uuid4()),
            content_id=content_id,
            platform=platform,
            event_type=EventType.ENGAGEMENT,
            timestamp=kwargs.pop("timestamp", datetime.now(timezone.utc)),
            engagement_type=engagement_type,
            actor_id_hash=actor_hash,
            weight=weights.get(engagement_type, 1.0),
            **kwargs
        )


@dataclass
class EventBatch:
    """
    Batch of events for efficient processing.

    Used for micro-batching in stream processing to balance
    latency vs throughput.
    """
    batch_id: str
    events: list[ContentEvent | EngagementEvent]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def size(self) -> int:
        return len(self.events)

    @property
    def content_events(self) -> list[ContentEvent]:
        return [e for e in self.events if isinstance(e, ContentEvent)]

    @property
    def engagement_events(self) -> list[EngagementEvent]:
        return [e for e in self.events if isinstance(e, EngagementEvent)]

    def partition_by_content(self) -> dict[str, list]:
        """Group events by content_id for parallel processing."""
        partitions: dict[str, list] = {}
        for event in self.events:
            content_id = event.content_id
            if content_id not in partitions:
                partitions[content_id] = []
            partitions[content_id].append(event)
        return partitions
