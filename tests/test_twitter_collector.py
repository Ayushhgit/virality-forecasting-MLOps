"""Tests for Twitter collector."""
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import sys
sys.path.insert(0, "/home/user/Virality/virality-forecasting")

from ingestion.collectors.twitter_collector import TwitterCollector


class TestTwitterCollector:
    """Tests for TwitterCollector."""

    def test_init(self):
        """Test collector initialization."""
        collector = TwitterCollector(
            bearer_token="test_token",
            track_keywords=["python", "ml"],
        )
        assert collector.bearer_token == "test_token"
        assert collector.track_keywords == ["python", "ml"]
        assert len(collector._seen_tweets) == 0

    def test_max_seen_cache_size(self):
        """Test that max cache size is set."""
        collector = TwitterCollector(bearer_token="test")
        assert collector._max_seen_cache_size == 10000

    def test_build_params(self):
        """Test query parameter building."""
        collector = TwitterCollector(bearer_token="test")
        params = collector._build_params({"query": "test"})

        assert "tweet.fields" in params
        assert "user.fields" in params
        assert "media.fields" in params
        assert params["query"] == "test"

    def test_parse_user_with_created_at(self):
        """Test user parsing with created_at."""
        collector = TwitterCollector(bearer_token="test")
        user_data = {
            "id": "123",
            "username": "testuser",
            "created_at": "2020-01-01T00:00:00Z",
            "public_metrics": {
                "followers_count": 1000,
                "following_count": 500,
            },
            "verified": True,
        }
        profile = collector._parse_user(user_data)
        assert profile.follower_count == 1000
        assert profile.following_count == 500
        assert profile.account_age_days > 0

    def test_parse_user_without_created_at(self):
        """Test user parsing without created_at."""
        collector = TwitterCollector(bearer_token="test")
        user_data = {
            "id": "123",
            "username": "testuser",
        }
        profile = collector._parse_user(user_data)
        assert profile.account_age_days == 0

    def test_seen_tweets_deduplication(self):
        """Test that seen tweets are tracked for deduplication."""
        collector = TwitterCollector(bearer_token="test")
        tweet_data = {
            "id": "tweet_123",
            "text": "Test tweet",
            "author_id": "user_123",
        }

        # First parse should succeed
        event = collector._parse_tweet(tweet_data)
        assert event is not None

        # Second parse should return None (duplicate)
        event2 = collector._parse_tweet(tweet_data)
        assert event2 is None

    def test_seen_cache_cleanup(self):
        """Test that cache is cleaned up when limit reached."""
        collector = TwitterCollector(bearer_token="test")
        collector._max_seen_cache_size = 10  # Small limit for testing

        # Add tweets up to the limit
        for i in range(10):
            tweet_data = {
                "id": f"tweet_{i}",
                "text": "Test tweet",
                "author_id": "user_123",
            }
            collector._parse_tweet(tweet_data)

        assert len(collector._seen_tweets) == 10

        # Adding one more should trigger cleanup
        tweet_data = {
            "id": "tweet_10",
            "text": "Test tweet",
            "author_id": "user_123",
        }
        collector._parse_tweet(tweet_data)

        # Cache should be reduced
        assert len(collector._seen_tweets) <= 6  # 10 - 5 + 1 = 6

    def test_clear_seen_cache(self):
        """Test clearing the seen cache."""
        collector = TwitterCollector(bearer_token="test")
        collector._seen_tweets.add("tweet_1")
        collector._seen_tweets.add("tweet_2")

        collector.clear_seen_cache()
        assert len(collector._seen_tweets) == 0
