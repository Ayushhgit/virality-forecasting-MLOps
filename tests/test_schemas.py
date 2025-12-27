"""Tests for API schemas."""
import pytest
from datetime import datetime, timezone

import sys
sys.path.insert(0, "/home/user/Virality/virality-forecasting")

from inference.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchPredictionError,
    ContentFeatures,
    AuthorFeatures,
    EngagementSnapshot,
    Platform,
)


class TestContentFeatures:
    """Tests for ContentFeatures schema."""

    def test_content_features_valid(self):
        """Test valid content features."""
        features = ContentFeatures(
            text="Test content",
            has_media=True,
            hashtags=["test", "python"],
        )
        assert features.text == "Test content"
        assert features.has_media is True
        assert features.hashtags == ["test", "python"]

    def test_content_features_text_length_computed(self):
        """Test text length is computed if not provided."""
        features = ContentFeatures(text="Hello world")
        assert features.text_length == 11


class TestAuthorFeatures:
    """Tests for AuthorFeatures schema."""

    def test_author_features_valid(self):
        """Test valid author features."""
        author = AuthorFeatures(
            author_id="user123",
            follower_count=1000,
            verified=True,
        )
        assert author.author_id == "user123"
        assert author.follower_count == 1000
        assert author.verified is True

    def test_author_features_defaults(self):
        """Test author features defaults."""
        author = AuthorFeatures(author_id="user123")
        assert author.follower_count == 0
        assert author.following_count == 0
        assert author.verified is False


class TestPredictionRequest:
    """Tests for PredictionRequest schema."""

    def test_prediction_request_valid(self):
        """Test valid prediction request."""
        request = PredictionRequest(
            content_id="post_123",
            platform=Platform.TWITTER,
            created_at=datetime.now(timezone.utc),
            content=ContentFeatures(text="Test tweet"),
            author=AuthorFeatures(author_id="user123"),
        )
        assert request.content_id == "post_123"
        assert request.platform == Platform.TWITTER

    def test_prediction_request_defaults(self):
        """Test prediction request defaults."""
        request = PredictionRequest(
            content_id="post_123",
            platform=Platform.TWITTER,
            created_at=datetime.now(timezone.utc),
            content=ContentFeatures(text="Test tweet"),
            author=AuthorFeatures(author_id="user123"),
        )
        assert request.prediction_window_hours == 24
        assert request.include_uncertainty is True


class TestBatchPredictionResponse:
    """Tests for BatchPredictionResponse schema."""

    def test_batch_prediction_response_with_errors(self):
        """Test batch prediction response includes errors."""
        response = BatchPredictionResponse(
            predictions=[],
            failed=[
                BatchPredictionError(
                    content_id="post_1",
                    error="Model error",
                    index=0,
                )
            ],
            total_latency_ms=100.0,
            avg_latency_ms=100.0,
            success_count=0,
            failure_count=1,
        )
        assert len(response.failed) == 1
        assert response.failure_count == 1


class TestEngagementSnapshot:
    """Tests for EngagementSnapshot schema."""

    def test_engagement_snapshot_timestamp(self):
        """Test engagement snapshot has timezone-aware timestamp."""
        snapshot = EngagementSnapshot(likes=10, shares=5)
        assert snapshot.timestamp.tzinfo is not None
