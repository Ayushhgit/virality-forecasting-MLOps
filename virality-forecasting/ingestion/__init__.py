"""
Ingestion layer for virality forecasting system.

This module handles data collection from various sources including:
- Reddit API
- Twitter/X API
- Synthetic stream generation for testing

All collectors produce standardized events conforming to the EventSchema.
"""

from ingestion.schemas.event_schema import (
    ContentEvent,
    EngagementEvent,
    EventType,
    Platform,
)
from ingestion.stream_simulator import StreamSimulator

__all__ = [
    "ContentEvent",
    "EngagementEvent",
    "EventType",
    "Platform",
    "StreamSimulator",
]
