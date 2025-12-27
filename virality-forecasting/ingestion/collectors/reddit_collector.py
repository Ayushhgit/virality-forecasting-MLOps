"""
Reddit data collector for virality forecasting.

Design Decisions:
- Uses async HTTP for efficient I/O
- Implements exponential backoff for rate limiting
- Deduplicates posts using content hashing
- Streams to Kafka for downstream processing
"""

import asyncio
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import httpx

from ingestion.schemas.event_schema import (
    ContentEvent,
    EngagementEvent,
    EngagementType,
    EventType,
    Platform,
    UserProfile,
)

logger = logging.getLogger(__name__)


class RedditCollector:
    """
    Collects posts and comments from Reddit using the public API.

    Implements rate limiting, deduplication, and error handling
    for production-grade data collection.
    """

    BASE_URL = "https://oauth.reddit.com"
    USER_AGENT = "ViralityForecasting/1.0"

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        subreddits: list[str],
        requests_per_minute: int = 60,
        lookback_hours: int = 24,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.subreddits = subreddits
        self.rate_limit_delay = 60.0 / requests_per_minute
        self.lookback_hours = lookback_hours

        self._access_token: Optional[str] = None
        self._token_expires: Optional[datetime] = None
        self._seen_posts: set[str] = set()
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "RedditCollector":
        self._client = httpx.AsyncClient(timeout=30.0)
        await self._authenticate()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client:
            await self._client.aclose()

    async def _authenticate(self) -> None:
        """Obtain OAuth2 access token from Reddit."""
        if self._client is None:
            raise RuntimeError("Client not initialized")

        auth = (self.client_id, self.client_secret)
        response = await self._client.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=auth,
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self.USER_AGENT},
        )
        response.raise_for_status()
        data = response.json()

        self._access_token = data["access_token"]
        self._token_expires = datetime.now(timezone.utc) + timedelta(
            seconds=data["expires_in"] - 60
        )
        logger.info("Successfully authenticated with Reddit API")

    async def _ensure_authenticated(self) -> None:
        """Refresh token if expired."""
        if self._token_expires and datetime.now(timezone.utc) >= self._token_expires:
            await self._authenticate()

    async def _request(
        self,
        endpoint: str,
        params: Optional[dict] = None,
        max_retries: int = 3,
    ) -> dict:
        """Make authenticated request with retry logic."""
        await self._ensure_authenticated()

        if self._client is None or self._access_token is None:
            raise RuntimeError("Collector not properly initialized")

        headers = {
            "Authorization": f"Bearer {self._access_token}",
            "User-Agent": self.USER_AGENT,
        }

        for attempt in range(max_retries):
            try:
                await asyncio.sleep(self.rate_limit_delay)
                response = await self._client.get(
                    f"{self.BASE_URL}{endpoint}",
                    headers=headers,
                    params=params,
                )

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 60))
                    logger.warning(f"Rate limited, waiting {retry_after}s")
                    await asyncio.sleep(retry_after)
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

    def _parse_post(self, post_data: dict) -> Optional[ContentEvent]:
        """Parse Reddit post into canonical ContentEvent."""
        data = post_data.get("data", post_data)
        post_id = data.get("id")

        if not post_id or post_id in self._seen_posts:
            return None

        self._seen_posts.add(post_id)

        # Determine media type
        media_type = None
        if data.get("is_video"):
            media_type = "video"
        elif data.get("post_hint") == "image":
            media_type = "image"
        elif data.get("is_gallery"):
            media_type = "gallery"
        elif data.get("url", "").endswith((".gif", ".gifv")):
            media_type = "gif"
        elif data.get("is_self") is False:
            media_type = "link"

        # Build author profile
        author = UserProfile.from_raw_id(
            raw_user_id=data.get("author", "unknown"),
            platform=Platform.REDDIT,
            account_age_days=0,  # Would need additional API call
            follower_count=0,
            following_count=0,
            historical_viral_rate=0.0,
            avg_engagement_rate=0.0,
            verified=data.get("author_premium", False),
        )

        text = data.get("title", "") + "\n" + data.get("selftext", "")

        return ContentEvent.create(
            content_id=f"reddit_{post_id}",
            platform=Platform.REDDIT,
            text=text.strip(),
            author=author,
            timestamp=datetime.utcfromtimestamp(data.get("created_utc", 0)),
            media_type=media_type,
            subreddit=data.get("subreddit"),
            initial_score=data.get("score", 0),
            initial_comments=data.get("num_comments", 0),
        )

    async def collect_posts(
        self,
        subreddit: str,
        sort: str = "new",
        limit: int = 100,
    ) -> AsyncIterator[ContentEvent]:
        """
        Collect posts from a subreddit.

        Args:
            subreddit: Subreddit name (without r/)
            sort: Sort order (new, hot, rising, top)
            limit: Maximum posts to fetch

        Yields:
            ContentEvent for each new post
        """
        params = {"limit": min(limit, 100)}
        data = await self._request(f"/r/{subreddit}/{sort}", params)

        for child in data.get("data", {}).get("children", []):
            event = self._parse_post(child)
            if event:
                logger.debug(f"Collected post: {event.content_id}")
                yield event

    async def collect_comments(
        self,
        post_id: str,
        limit: int = 500,
    ) -> AsyncIterator[EngagementEvent]:
        """
        Collect comments for a specific post.

        Args:
            post_id: Reddit post ID
            limit: Maximum comments to fetch

        Yields:
            EngagementEvent for each comment
        """
        params = {"limit": limit, "depth": 10}
        data = await self._request(f"/comments/{post_id}", params)

        if len(data) < 2:
            return

        def traverse_comments(comments: list, parent_id: Optional[str] = None, depth: int = 0):
            """Recursively traverse comment tree."""
            for comment in comments:
                if comment.get("kind") != "t1":
                    continue

                comment_data = comment.get("data", {})
                comment_id = comment_data.get("id")

                if not comment_id:
                    continue

                yield EngagementEvent.create(
                    content_id=f"reddit_{post_id}",
                    platform=Platform.REDDIT,
                    engagement_type=EngagementType.COMMENT,
                    actor_id=comment_data.get("author", "unknown"),
                    timestamp=datetime.utcfromtimestamp(
                        comment_data.get("created_utc", 0)
                    ),
                    parent_engagement_id=parent_id,
                    depth=depth,
                )

                # Traverse replies
                replies = comment_data.get("replies")
                if isinstance(replies, dict):
                    reply_children = replies.get("data", {}).get("children", [])
                    yield from traverse_comments(
                        reply_children, comment_id, depth + 1
                    )

        comments_data = data[1].get("data", {}).get("children", [])
        for event in traverse_comments(comments_data):
            yield event

    async def stream(self) -> AsyncIterator[ContentEvent]:
        """
        Continuously stream posts from configured subreddits.

        Implements round-robin polling across subreddits with
        deduplication to ensure we don't miss posts during polling gaps.
        """
        logger.info(f"Starting stream for subreddits: {self.subreddits}")

        while True:
            for subreddit in self.subreddits:
                try:
                    async for event in self.collect_posts(subreddit, sort="new"):
                        yield event
                except Exception as e:
                    logger.error(f"Error collecting from r/{subreddit}: {e}")
                    await asyncio.sleep(5)

            # Brief pause before next round
            await asyncio.sleep(1)

    def clear_seen_cache(self) -> None:
        """Clear the deduplication cache (e.g., on memory pressure)."""
        old_size = len(self._seen_posts)
        self._seen_posts.clear()
        logger.info(f"Cleared {old_size} entries from seen posts cache")
