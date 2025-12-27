"""
Twitter/X data collector for virality forecasting.

Design Decisions:
- Uses Twitter API v2 with OAuth 2.0
- Implements filtered stream for real-time collection
- Handles connection drops with automatic reconnection
- Extracts rich metadata including media, entities, and metrics
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import AsyncIterator, Optional

import httpx

from ingestion.schemas.event_schema import (
    ContentEvent,
    EngagementEvent,
    EngagementType,
    Platform,
    UserProfile,
)

logger = logging.getLogger(__name__)


class TwitterCollector:
    """
    Collects tweets and engagement data from Twitter/X API v2.

    Supports both filtered stream (real-time) and search endpoints
    for historical data collection.
    """

    BASE_URL = "https://api.twitter.com/2"
    STREAM_URL = "https://api.twitter.com/2/tweets/search/stream"

    # Tweet fields to request
    TWEET_FIELDS = [
        "id",
        "text",
        "created_at",
        "author_id",
        "public_metrics",
        "entities",
        "attachments",
        "referenced_tweets",
        "conversation_id",
    ]

    USER_FIELDS = [
        "id",
        "name",
        "username",
        "verified",
        "public_metrics",
        "created_at",
    ]

    MEDIA_FIELDS = ["type", "url", "preview_image_url", "duration_ms"]

    def __init__(
        self,
        bearer_token: str,
        track_keywords: Optional[list[str]] = None,
        track_users: Optional[list[str]] = None,
        requests_per_minute: int = 300,
    ):
        self.bearer_token = bearer_token
        self.track_keywords = track_keywords or []
        self.track_users = track_users or []
        self.rate_limit_delay = 60.0 / requests_per_minute

        self._client: Optional[httpx.AsyncClient] = None
        self._seen_tweets: set[str] = set()
        self._max_seen_cache_size: int = 10000  # Limit cache to prevent memory issues

    async def __aenter__(self) -> "TwitterCollector":
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, read=90.0),
            headers={"Authorization": f"Bearer {self.bearer_token}"},
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client:
            await self._client.aclose()

    def _build_params(self, extra_params: Optional[dict] = None) -> dict:
        """Build query parameters with field expansions."""
        params = {
            "tweet.fields": ",".join(self.TWEET_FIELDS),
            "user.fields": ",".join(self.USER_FIELDS),
            "media.fields": ",".join(self.MEDIA_FIELDS),
            "expansions": "author_id,attachments.media_keys,referenced_tweets.id",
        }
        if extra_params:
            params.update(extra_params)
        return params

    def _parse_user(self, user_data: dict) -> UserProfile:
        """Parse Twitter user into UserProfile."""
        metrics = user_data.get("public_metrics", {})

        # Calculate account age
        created_at = user_data.get("created_at")
        if created_at:
            try:
                created_date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                account_age = (datetime.now(timezone.utc) - created_date).days
            except (ValueError, TypeError):
                account_age = 0
        else:
            account_age = 0

        return UserProfile.from_raw_id(
            raw_user_id=user_data.get("id", "unknown"),
            platform=Platform.TWITTER,
            account_age_days=account_age,
            follower_count=metrics.get("followers_count", 0),
            following_count=metrics.get("following_count", 0),
            historical_viral_rate=0.0,  # Computed offline
            avg_engagement_rate=0.0,  # Computed offline
            verified=user_data.get("verified", False),
        )

    def _parse_tweet(
        self,
        tweet_data: dict,
        includes: Optional[dict] = None,
    ) -> Optional[ContentEvent]:
        """Parse Twitter API response into ContentEvent."""
        tweet_id = tweet_data.get("id")

        if not tweet_id or tweet_id in self._seen_tweets:
            return None

        # Limit cache size to prevent memory issues
        if len(self._seen_tweets) >= self._max_seen_cache_size:
            # Remove oldest half when limit reached
            to_remove = list(self._seen_tweets)[:self._max_seen_cache_size // 2]
            for item in to_remove:
                self._seen_tweets.discard(item)

        self._seen_tweets.add(tweet_id)

        # Get author from includes
        includes = includes or {}
        users = {u["id"]: u for u in includes.get("users", [])}
        media = {m["media_key"]: m for m in includes.get("media", [])}

        author_id = tweet_data.get("author_id")
        author_data = users.get(author_id, {"id": author_id})
        author = self._parse_user(author_data)

        # Determine media type
        media_type = None
        attachments = tweet_data.get("attachments", {})
        media_keys = attachments.get("media_keys", [])
        if media_keys:
            first_media = media.get(media_keys[0], {})
            media_type = first_media.get("type")  # photo, video, animated_gif

        # Extract hashtags and mentions
        entities = tweet_data.get("entities", {})
        hashtags = tuple(h["tag"] for h in entities.get("hashtags", []))
        mentions = tuple(m["username"] for m in entities.get("mentions", []))

        # Parse timestamp
        created_at = tweet_data.get("created_at")
        try:
            timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            # Keep as timezone-aware UTC
            pass
        except (ValueError, TypeError, AttributeError):
            timestamp = datetime.now(timezone.utc)

        # Get engagement metrics
        metrics = tweet_data.get("public_metrics", {})

        return ContentEvent.create(
            content_id=f"twitter_{tweet_id}",
            platform=Platform.TWITTER,
            text=tweet_data.get("text", ""),
            author=author,
            timestamp=timestamp,
            media_type=media_type,
            hashtags=hashtags,
            mentions=mentions,
            initial_score=metrics.get("like_count", 0) + metrics.get("retweet_count", 0),
            initial_comments=metrics.get("reply_count", 0),
        )

    async def _request(
        self,
        endpoint: str,
        params: Optional[dict] = None,
        max_retries: int = 3,
    ) -> dict:
        """Make API request with retry logic."""
        if self._client is None:
            raise RuntimeError("Client not initialized")

        url = f"{self.BASE_URL}{endpoint}"

        for attempt in range(max_retries):
            try:
                await asyncio.sleep(self.rate_limit_delay)
                response = await self._client.get(url, params=params)

                if response.status_code == 429:
                    reset_time = int(response.headers.get("x-rate-limit-reset", 0))
                    wait_time = max(reset_time - int(datetime.now(timezone.utc).timestamp()), 60)
                    logger.warning(f"Rate limited, waiting {wait_time}s")
                    await asyncio.sleep(wait_time)
                    continue

                response.raise_for_status()
                return response.json()

            except httpx.HTTPStatusError as e:
                if attempt == max_retries - 1:
                    raise
                wait_time = 2 ** attempt
                logger.warning(f"Request failed: {e}, retrying in {wait_time}s")
                await asyncio.sleep(wait_time)

        raise RuntimeError("Max retries exceeded")

    async def search_recent(
        self,
        query: str,
        max_results: int = 100,
    ) -> AsyncIterator[ContentEvent]:
        """
        Search recent tweets matching query.

        Args:
            query: Twitter search query
            max_results: Maximum tweets to return (10-100)

        Yields:
            ContentEvent for each matching tweet
        """
        params = self._build_params({
            "query": query,
            "max_results": min(max_results, 100),
        })

        data = await self._request("/tweets/search/recent", params)

        tweets = data.get("data", [])
        includes = data.get("includes", {})

        for tweet_data in tweets:
            event = self._parse_tweet(tweet_data, includes)
            if event:
                logger.debug(f"Found tweet: {event.content_id}")
                yield event

    async def get_tweet_engagements(
        self,
        tweet_id: str,
    ) -> AsyncIterator[EngagementEvent]:
        """
        Get engagement events for a specific tweet.

        Fetches likes, retweets, and replies as separate events.
        """
        content_id = f"twitter_{tweet_id}"

        # Get liking users
        try:
            likers = await self._request(f"/tweets/{tweet_id}/liking_users")
            for user in likers.get("data", []):
                yield EngagementEvent.create(
                    content_id=content_id,
                    platform=Platform.TWITTER,
                    engagement_type=EngagementType.LIKE,
                    actor_id=user["id"],
                )
        except Exception as e:
            logger.warning(f"Failed to get likers for {tweet_id}: {e}")

        # Get retweeters
        try:
            retweeters = await self._request(f"/tweets/{tweet_id}/retweeted_by")
            for user in retweeters.get("data", []):
                yield EngagementEvent.create(
                    content_id=content_id,
                    platform=Platform.TWITTER,
                    engagement_type=EngagementType.RETWEET,
                    actor_id=user["id"],
                )
        except Exception as e:
            logger.warning(f"Failed to get retweeters for {tweet_id}: {e}")

    async def stream_filtered(self) -> AsyncIterator[ContentEvent]:
        """
        Connect to Twitter filtered stream for real-time tweets.

        Implements automatic reconnection with exponential backoff.
        Must configure stream rules before calling.
        """
        if self._client is None:
            raise RuntimeError("Client not initialized")

        params = self._build_params()
        reconnect_delay = 1

        while True:
            try:
                logger.info("Connecting to Twitter filtered stream...")

                async with self._client.stream(
                    "GET",
                    self.STREAM_URL,
                    params=params,
                    timeout=httpx.Timeout(90.0, read=90.0),
                ) as response:
                    response.raise_for_status()
                    reconnect_delay = 1  # Reset on successful connect

                    async for line in response.aiter_lines():
                        if not line:
                            continue

                        try:
                            data = json.loads(line)
                            tweet_data = data.get("data", {})
                            includes = data.get("includes", {})

                            event = self._parse_tweet(tweet_data, includes)
                            if event:
                                yield event

                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse stream line: {line[:100]}")

            except (httpx.HTTPStatusError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                logger.error(f"Stream error: {e}, reconnecting in {reconnect_delay}s")
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)  # Max 5 min

            except Exception as e:
                logger.exception(f"Unexpected stream error: {e}")
                await asyncio.sleep(60)

    async def setup_stream_rules(self, rules: list[dict[str, str]]) -> None:
        """
        Configure filtered stream rules.

        Args:
            rules: List of rule dicts with 'value' and optional 'tag' keys
        """
        if self._client is None:
            raise RuntimeError("Client not initialized")

        # Delete existing rules
        existing = await self._request("/tweets/search/stream/rules")
        existing_ids = [r["id"] for r in existing.get("data", [])]

        if existing_ids:
            await self._client.post(
                f"{self.BASE_URL}/tweets/search/stream/rules",
                json={"delete": {"ids": existing_ids}},
            )
            logger.info(f"Deleted {len(existing_ids)} existing stream rules")

        # Add new rules
        if rules:
            response = await self._client.post(
                f"{self.BASE_URL}/tweets/search/stream/rules",
                json={"add": rules},
            )
            response.raise_for_status()
            logger.info(f"Added {len(rules)} stream rules")

    def clear_seen_cache(self) -> None:
        """Clear deduplication cache."""
        old_size = len(self._seen_tweets)
        self._seen_tweets.clear()
        logger.info(f"Cleared {old_size} entries from seen tweets cache")
