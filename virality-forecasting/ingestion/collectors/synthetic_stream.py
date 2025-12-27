"""
Synthetic data stream generator for testing and development.

Design Decisions:
- Generates realistic engagement patterns with viral cascades
- Supports reproducible generation via seed control
- Models temporal patterns (daily/weekly cycles, bursts)
- Useful for integration testing and load testing
"""

import random
import math
from datetime import datetime, timedelta, timezone
from typing import Generator, Optional
import uuid

from ingestion.schemas.event_schema import (
    ContentEvent,
    EngagementEvent,
    EngagementType,
    Platform,
    UserProfile,
)


class SyntheticStreamGenerator:
    """
    Generates synthetic social media events for testing.

    Models realistic patterns including:
    - Power-law follower distributions
    - Time-of-day engagement patterns
    - Viral cascade dynamics
    - Platform-specific behavior differences
    """

    # Content templates for variety
    CONTENT_TEMPLATES = [
        "Just discovered {topic}. {reaction}",
        "Hot take: {topic} is {adjective}",
        "Breaking: {topic} {event}",
        "{topic} thread 🧵: {reaction}",
        "Can we talk about {topic}? {reaction}",
        "New research on {topic}: {reaction}",
        "Unpopular opinion: {topic} {event}",
    ]

    TOPICS = [
        "AI", "crypto", "climate", "politics", "sports",
        "tech", "music", "movies", "science", "health",
        "finance", "startups", "gaming", "food", "travel",
    ]

    REACTIONS = [
        "This changes everything.",
        "Mind blown.",
        "Called it.",
        "Not surprised tbh.",
        "This is huge.",
        "Finally!",
        "Thoughts?",
        "We need to talk about this.",
    ]

    ADJECTIVES = [
        "overrated", "underrated", "the future", "dead",
        "revolutionary", "concerning", "exciting", "inevitable",
    ]

    EVENTS = [
        "is trending", "just happened", "changes everything",
        "confirms what we knew", "is breaking the internet",
    ]

    def __init__(
        self,
        events_per_second: float = 10.0,
        viral_ratio: float = 0.02,
        seed: Optional[int] = None,
    ):
        """
        Initialize synthetic stream generator.

        Args:
            events_per_second: Base rate of content events
            viral_ratio: Fraction of posts that go viral (0-1)
            seed: Random seed for reproducibility
        """
        self.events_per_second = events_per_second
        self.viral_ratio = viral_ratio

        self._rng = random.Random(seed)
        self._user_pool = self._generate_user_pool(1000)
        self._content_counter = 0

    def _generate_user_pool(self, size: int) -> list[UserProfile]:
        """Generate pool of synthetic users with realistic distributions."""
        users = []

        for i in range(size):
            # Power-law follower distribution
            follower_rank = self._rng.random()
            followers = int(10 ** (1 + 5 * (1 - follower_rank ** 0.5)))

            # Correlated following count
            following = min(
                int(followers * self._rng.uniform(0.1, 2.0)),
                10000
            )

            # Historical viral rate correlates with followers
            base_viral_rate = 0.001
            viral_boost = min(followers / 100000, 0.1)
            viral_rate = base_viral_rate + viral_boost + self._rng.uniform(0, 0.02)

            users.append(UserProfile(
                user_id_hash=f"synth_user_{i:04d}",
                platform=Platform.SYNTHETIC,
                account_age_days=self._rng.randint(30, 3650),
                follower_count=followers,
                following_count=following,
                historical_viral_rate=min(viral_rate, 0.15),
                avg_engagement_rate=self._rng.uniform(0.01, 0.15),
                verified=followers > 50000 and self._rng.random() > 0.7,
            ))

        return users

    def _generate_text(self) -> str:
        """Generate synthetic post text."""
        template = self._rng.choice(self.CONTENT_TEMPLATES)
        return template.format(
            topic=self._rng.choice(self.TOPICS),
            reaction=self._rng.choice(self.REACTIONS),
            adjective=self._rng.choice(self.ADJECTIVES),
            event=self._rng.choice(self.EVENTS),
        )

    def _time_of_day_factor(self, hour: int) -> float:
        """
        Model engagement variation by time of day.

        Returns multiplier for engagement probability.
        Peak hours: 9-11 AM, 7-10 PM
        Low hours: 2-6 AM
        """
        # Two peaks: morning (10) and evening (20)
        morning_peak = math.exp(-((hour - 10) ** 2) / 8)
        evening_peak = math.exp(-((hour - 20) ** 2) / 8)
        base_activity = 0.2

        return base_activity + 0.8 * max(morning_peak, evening_peak)

    def _calculate_virality_probability(
        self,
        author: UserProfile,
        text: str,
        timestamp: datetime,
    ) -> float:
        """
        Calculate probability that content goes viral.

        Factors:
        - Author influence (follower count, historical viral rate)
        - Content characteristics (length, keywords)
        - Timing (time of day)
        """
        # Base probability from config
        base_prob = self.viral_ratio

        # Author influence multiplier
        follower_factor = min(author.follower_count / 10000, 5.0)
        author_mult = 1.0 + follower_factor + (author.historical_viral_rate * 10)

        # Content factors (simple heuristics)
        text_len = len(text)
        length_factor = 1.0 if 50 < text_len < 200 else 0.7

        has_keywords = any(
            kw in text.lower()
            for kw in ["breaking", "thread", "huge", "confirmed"]
        )
        keyword_factor = 1.5 if has_keywords else 1.0

        # Time of day
        time_factor = self._time_of_day_factor(timestamp.hour)

        # Combine factors
        probability = base_prob * author_mult * length_factor * keyword_factor * time_factor

        return min(probability, 0.5)  # Cap at 50%

    def generate_content_event(
        self,
        timestamp: Optional[datetime] = None,
    ) -> ContentEvent:
        """Generate a single content creation event."""
        self._content_counter += 1
        timestamp = timestamp or datetime.now(timezone.utc)

        author = self._rng.choice(self._user_pool)
        text = self._generate_text()

        # Determine media
        has_media = self._rng.random() < 0.4
        media_type = None
        if has_media:
            media_type = self._rng.choices(
                ["image", "video", "gif", "link"],
                weights=[0.5, 0.2, 0.15, 0.15],
            )[0]

        # Generate hashtags
        num_hashtags = self._rng.choices([0, 1, 2, 3, 4], weights=[0.3, 0.3, 0.2, 0.1, 0.1])[0]
        hashtags = tuple(
            self._rng.choice(self.TOPICS).lower()
            for _ in range(num_hashtags)
        )

        return ContentEvent.create(
            content_id=f"synth_{self._content_counter:08d}",
            platform=Platform.SYNTHETIC,
            text=text,
            author=author,
            timestamp=timestamp,
            media_type=media_type,
            hashtags=hashtags,
        )

    def generate_engagement_cascade(
        self,
        content: ContentEvent,
        duration_hours: float = 72.0,
        time_steps: int = 100,
    ) -> Generator[EngagementEvent, None, None]:
        """
        Generate engagement events following cascade dynamics.

        Models viral spread using Hawkes process-like dynamics:
        - Initial engagement based on author reach
        - Self-exciting: engagement begets engagement
        - Temporal decay as content ages

        Args:
            content: The content event to generate engagements for
            duration_hours: Time window for engagement simulation
            time_steps: Number of discrete time steps

        Yields:
            EngagementEvent objects over time
        """
        virality_prob = self._calculate_virality_probability(
            content.author,
            content.text,
            content.timestamp,
        )
        is_viral = self._rng.random() < virality_prob

        # Set engagement scale based on virality
        if is_viral:
            max_engagements = self._rng.randint(1000, 100000)
            peak_hour = self._rng.uniform(1, 12)  # Peak within first 12 hours
        else:
            max_engagements = self._rng.randint(5, 500)
            peak_hour = self._rng.uniform(0.5, 3)

        # Time decay function
        def decay(hours: float) -> float:
            """Exponential decay with initial rise."""
            if hours < peak_hour:
                return (hours / peak_hour) ** 0.5
            return math.exp(-(hours - peak_hour) / (duration_hours / 3))

        step_duration = duration_hours / time_steps
        cumulative_engagements = 0
        engagement_counter = 0

        for step in range(time_steps):
            hours_elapsed = step * step_duration
            current_time = content.timestamp + timedelta(hours=hours_elapsed)

            # Calculate expected engagements this step
            intensity = decay(hours_elapsed) * max_engagements / time_steps

            # Self-excitation: recent engagement increases probability
            if step > 0:
                recent_rate = cumulative_engagements / (step * step_duration + 0.1)
                intensity *= (1 + 0.1 * min(recent_rate, 100))

            # Time of day modulation
            intensity *= self._time_of_day_factor(current_time.hour)

            # Poisson-sample number of events
            num_events = self._rng.poisson(intensity) if hasattr(self._rng, 'poisson') else int(intensity + self._rng.random())

            for _ in range(num_events):
                engagement_counter += 1
                cumulative_engagements += 1

                # Choose engagement type with realistic distribution
                eng_type = self._rng.choices(
                    [
                        EngagementType.LIKE,
                        EngagementType.COMMENT,
                        EngagementType.SHARE,
                        EngagementType.SAVE,
                    ],
                    weights=[0.7, 0.15, 0.1, 0.05],
                )[0]

                # Random actor from user pool
                actor = self._rng.choice(self._user_pool)

                # Add some temporal jitter within the step
                jitter = timedelta(minutes=self._rng.uniform(0, step_duration * 60))

                yield EngagementEvent.create(
                    content_id=content.content_id,
                    platform=Platform.SYNTHETIC,
                    engagement_type=eng_type,
                    actor_id=actor.user_id_hash,
                    timestamp=current_time + jitter,
                )

    def stream_events(
        self,
        duration_seconds: Optional[float] = None,
    ) -> Generator[ContentEvent, None, None]:
        """
        Generate continuous stream of content events.

        Args:
            duration_seconds: How long to stream (None = infinite)

        Yields:
            ContentEvent objects at configured rate
        """
        start_time = datetime.now(timezone.utc)
        interval = 1.0 / self.events_per_second

        event_count = 0
        while True:
            # Check duration limit
            if duration_seconds:
                elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
                if elapsed >= duration_seconds:
                    break

            # Generate event with current timestamp
            event = self.generate_content_event()
            event_count += 1

            yield event

            # For simulation, we don't actually sleep - caller controls pacing

    def generate_batch(
        self,
        num_events: int,
        start_time: Optional[datetime] = None,
        time_span_hours: float = 24.0,
    ) -> list[ContentEvent]:
        """
        Generate batch of content events spread over time span.

        Useful for generating training/test datasets.
        """
        start_time = start_time or datetime.now(timezone.utc)
        events = []

        for i in range(num_events):
            # Distribute events over time span with some randomness
            hours_offset = (i / num_events) * time_span_hours
            hours_offset += self._rng.uniform(-0.5, 0.5)
            hours_offset = max(0, min(hours_offset, time_span_hours))

            timestamp = start_time + timedelta(hours=hours_offset)
            event = self.generate_content_event(timestamp=timestamp)
            events.append(event)

        return sorted(events, key=lambda e: e.timestamp)
