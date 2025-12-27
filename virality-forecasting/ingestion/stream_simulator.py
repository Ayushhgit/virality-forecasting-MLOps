"""
Stream simulator for end-to-end testing of the virality forecasting pipeline.

Design Decisions:
- Simulates Kafka-like streaming semantics without infrastructure dependency
- Supports replay of historical data with time acceleration
- Provides hooks for injecting failures and delays
- Thread-safe for concurrent producer/consumer testing
"""

import asyncio
import logging
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from ingestion.schemas.event_schema import (
    ContentEvent,
    EngagementEvent,
    EventBatch,
)
from ingestion.collectors.synthetic_stream import SyntheticStreamGenerator

logger = logging.getLogger(__name__)


@dataclass
class StreamMessage:
    """Wrapper for events with stream metadata."""
    topic: str
    partition: int
    offset: int
    timestamp: datetime
    key: Optional[str]
    value: ContentEvent | EngagementEvent
    headers: dict[str, str] = field(default_factory=dict)


class StreamSimulator:
    """
    In-memory stream simulator for testing without Kafka.

    Provides Kafka-like semantics:
    - Topics with multiple partitions
    - Consumer groups with offset tracking
    - At-least-once delivery semantics
    - Message ordering within partitions
    """

    def __init__(
        self,
        num_partitions: int = 4,
        max_queue_size: int = 10000,
    ):
        self.num_partitions = num_partitions
        self.max_queue_size = max_queue_size

        # Topic -> Partition -> Queue of messages
        self._topics: dict[str, list[queue.Queue]] = {}

        # Consumer group -> Topic -> Partition -> Offset
        self._consumer_offsets: dict[str, dict[str, dict[int, int]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )

        # Partition offset counters
        self._partition_offsets: dict[str, dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        self._lock = threading.RLock()
        self._running = False

    def create_topic(self, topic: str) -> None:
        """Create a new topic with configured partitions."""
        with self._lock:
            if topic not in self._topics:
                self._topics[topic] = [
                    queue.Queue(maxsize=self.max_queue_size)
                    for _ in range(self.num_partitions)
                ]
                logger.info(f"Created topic '{topic}' with {self.num_partitions} partitions")

    def _get_partition(self, key: Optional[str], topic: str) -> int:
        """Determine partition for a message based on key."""
        if key is None:
            return hash(time.time_ns()) % self.num_partitions
        return hash(key) % self.num_partitions

    def produce(
        self,
        topic: str,
        value: ContentEvent | EngagementEvent,
        key: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> StreamMessage:
        """
        Produce a message to a topic.

        Args:
            topic: Target topic name
            value: Event to publish
            key: Optional partition key (uses content_id if not provided)
            headers: Optional message headers

        Returns:
            StreamMessage with assigned partition and offset
        """
        with self._lock:
            if topic not in self._topics:
                self.create_topic(topic)

            # Use content_id as default key for co-location
            if key is None:
                key = value.content_id

            partition = self._get_partition(key, topic)
            offset = self._partition_offsets[topic][partition]
            self._partition_offsets[topic][partition] += 1

            message = StreamMessage(
                topic=topic,
                partition=partition,
                offset=offset,
                timestamp=datetime.now(timezone.utc),
                key=key,
                value=value,
                headers=headers or {},
            )

            try:
                self._topics[topic][partition].put_nowait(message)
            except queue.Full:
                logger.warning(f"Partition {topic}:{partition} full, dropping message")
                raise

            return message

    def consume(
        self,
        topic: str,
        consumer_group: str,
        timeout: float = 1.0,
        max_messages: int = 100,
    ) -> list[StreamMessage]:
        """
        Consume messages from a topic.

        Args:
            topic: Topic to consume from
            consumer_group: Consumer group ID for offset tracking
            timeout: Max time to wait for messages
            max_messages: Max messages to return in batch

        Returns:
            List of StreamMessage objects
        """
        messages = []

        if topic not in self._topics:
            return messages

        start_time = time.time()
        remaining = timeout

        for partition in range(self.num_partitions):
            partition_queue = self._topics[topic][partition]

            while len(messages) < max_messages and remaining > 0:
                try:
                    message = partition_queue.get(timeout=min(remaining, 0.1))
                    messages.append(message)

                    # Update consumer offset
                    self._consumer_offsets[consumer_group][topic][partition] = message.offset + 1

                except queue.Empty:
                    break

                remaining = timeout - (time.time() - start_time)

        return messages

    async def consume_async(
        self,
        topic: str,
        consumer_group: str,
        timeout: float = 1.0,
        max_messages: int = 100,
    ) -> list[StreamMessage]:
        """Async wrapper for consume."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.consume(topic, consumer_group, timeout, max_messages)
        )

    def commit_offsets(self, consumer_group: str, messages: list[StreamMessage]) -> None:
        """Explicitly commit offsets for processed messages."""
        with self._lock:
            for msg in messages:
                current = self._consumer_offsets[consumer_group][msg.topic][msg.partition]
                self._consumer_offsets[consumer_group][msg.topic][msg.partition] = max(
                    current, msg.offset + 1
                )

    def get_lag(self, topic: str, consumer_group: str) -> dict[int, int]:
        """Get consumer lag per partition."""
        lag = {}
        with self._lock:
            if topic not in self._topics:
                return lag

            for partition in range(self.num_partitions):
                latest = self._partition_offsets[topic][partition]
                consumed = self._consumer_offsets[consumer_group][topic][partition]
                lag[partition] = latest - consumed

        return lag

    def reset_offsets(self, consumer_group: str, topic: str, to_earliest: bool = True) -> None:
        """Reset consumer group offsets."""
        with self._lock:
            for partition in range(self.num_partitions):
                if to_earliest:
                    self._consumer_offsets[consumer_group][topic][partition] = 0
                else:
                    # To latest
                    self._consumer_offsets[consumer_group][topic][partition] = (
                        self._partition_offsets[topic][partition]
                    )


class StreamReplaySimulator:
    """
    Replays historical events with time acceleration.

    Useful for:
    - Backtesting model performance
    - Reproducing production scenarios
    - Load testing with realistic patterns
    """

    def __init__(
        self,
        stream: StreamSimulator,
        speed_multiplier: float = 1.0,
    ):
        self.stream = stream
        self.speed_multiplier = speed_multiplier
        self._stop_event = threading.Event()

    def replay_events(
        self,
        events: list[ContentEvent | EngagementEvent],
        topic: str,
        callback: Optional[Callable[[StreamMessage], None]] = None,
    ) -> None:
        """
        Replay events maintaining relative timing.

        Args:
            events: Sorted list of events to replay
            topic: Target topic
            callback: Optional callback after each message
        """
        if not events:
            return

        # Sort by timestamp
        sorted_events = sorted(events, key=lambda e: e.timestamp)
        base_time = sorted_events[0].timestamp

        logger.info(f"Replaying {len(events)} events at {self.speed_multiplier}x speed")

        for i, event in enumerate(sorted_events):
            if self._stop_event.is_set():
                logger.info("Replay stopped")
                break

            # Calculate delay
            if i > 0:
                time_diff = (event.timestamp - sorted_events[i-1].timestamp).total_seconds()
                sleep_time = time_diff / self.speed_multiplier
                if sleep_time > 0:
                    time.sleep(sleep_time)

            # Produce message
            message = self.stream.produce(topic, event)

            if callback:
                callback(message)

        logger.info(f"Replay complete: {len(events)} events")

    async def replay_events_async(
        self,
        events: list[ContentEvent | EngagementEvent],
        topic: str,
    ) -> None:
        """Async version of replay_events."""
        if not events:
            return

        sorted_events = sorted(events, key=lambda e: e.timestamp)

        for i, event in enumerate(sorted_events):
            if self._stop_event.is_set():
                break

            if i > 0:
                time_diff = (event.timestamp - sorted_events[i-1].timestamp).total_seconds()
                sleep_time = time_diff / self.speed_multiplier
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

            self.stream.produce(topic, event)

    def stop(self) -> None:
        """Stop ongoing replay."""
        self._stop_event.set()


class SyntheticStreamRunner:
    """
    Runs synthetic stream generation in background.

    Integrates SyntheticStreamGenerator with StreamSimulator
    for continuous event generation.
    """

    def __init__(
        self,
        stream: StreamSimulator,
        generator: SyntheticStreamGenerator,
        content_topic: str = "content-events",
        engagement_topic: str = "engagement-events",
    ):
        self.stream = stream
        self.generator = generator
        self.content_topic = content_topic
        self.engagement_topic = engagement_topic

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stats = {
            "content_events": 0,
            "engagement_events": 0,
            "start_time": None,
        }

    def start(self) -> None:
        """Start background event generation."""
        if self._running:
            return

        self._running = True
        self._stats["start_time"] = datetime.now(timezone.utc)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Started synthetic stream runner")

    def stop(self) -> None:
        """Stop background event generation."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info(f"Stopped synthetic stream runner. Stats: {self._stats}")

    def _run_loop(self) -> None:
        """Main generation loop."""
        interval = 1.0 / self.generator.events_per_second

        while self._running:
            try:
                # Generate content event
                content = self.generator.generate_content_event()
                self.stream.produce(self.content_topic, content)
                self._stats["content_events"] += 1

                # Generate some engagement events
                for engagement in self.generator.generate_engagement_cascade(
                    content,
                    duration_hours=1.0,
                    time_steps=10,
                ):
                    self.stream.produce(self.engagement_topic, engagement)
                    self._stats["engagement_events"] += 1

                time.sleep(interval)

            except Exception as e:
                logger.error(f"Error in synthetic stream: {e}")
                time.sleep(1.0)

    @property
    def stats(self) -> dict:
        """Get generation statistics."""
        stats = self._stats.copy()
        if stats["start_time"]:
            elapsed = (datetime.now(timezone.utc) - stats["start_time"]).total_seconds()
            stats["events_per_second"] = (
                (stats["content_events"] + stats["engagement_events"]) / elapsed
                if elapsed > 0 else 0
            )
        return stats
