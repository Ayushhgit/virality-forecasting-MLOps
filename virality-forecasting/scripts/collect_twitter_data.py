#!/usr/bin/env python3
"""
Twitter Data Collection Script for Virality Prediction.

Collects real tweets about AI/LLMs with engagement metrics for training.

Usage:
    # Set your bearer token
    export TWITTER_BEARER_TOKEN="your_token_here"

    # Run collection
    python scripts/collect_twitter_data.py --num-tweets 1000
    python scripts/collect_twitter_data.py --num-tweets 5000 --output data/tweets.csv
"""

import argparse
import asyncio
import csv
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TwitterDataCollector:
    """Collects tweets with engagement data for ML training."""

    BASE_URL = "https://api.twitter.com/2"

    # Search queries for AI/LLM content
    QUERIES = [
        "(ChatGPT OR GPT-4 OR GPT4) -is:retweet lang:en",
        "(#AI OR #ArtificialIntelligence) -is:retweet lang:en",
        "(#LLM OR #LargeLanguageModel) -is:retweet lang:en",
        "(Claude OR Anthropic) AI -is:retweet lang:en",
        "(OpenAI OR #OpenAI) -is:retweet lang:en",
        "(Gemini Google AI) -is:retweet lang:en",
        "(machine learning viral) -is:retweet lang:en",
        "(AI breakthrough OR AI announcement) -is:retweet lang:en",
    ]

    TWEET_FIELDS = [
        "id", "text", "created_at", "author_id",
        "public_metrics", "entities", "attachments",
        "conversation_id", "lang"
    ]

    USER_FIELDS = [
        "id", "name", "username", "verified",
        "public_metrics", "created_at", "description"
    ]

    def __init__(self, bearer_token: str):
        self.bearer_token = bearer_token
        self.client: Optional[httpx.AsyncClient] = None
        self.collected_tweets = []
        self.seen_ids = set()

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            headers={"Authorization": f"Bearer {self.bearer_token}"}
        )
        return self

    async def __aexit__(self, *args):
        if self.client:
            await self.client.aclose()

    async def search_tweets(self, query: str, max_results: int = 100) -> list:
        """Search for recent tweets matching query."""
        params = {
            "query": query,
            "max_results": min(max_results, 100),
            "tweet.fields": ",".join(self.TWEET_FIELDS),
            "user.fields": ",".join(self.USER_FIELDS),
            "expansions": "author_id,attachments.media_keys",
        }

        try:
            response = await self.client.get(
                f"{self.BASE_URL}/tweets/search/recent",
                params=params
            )

            if response.status_code == 429:
                reset_time = int(response.headers.get("x-rate-limit-reset", 0))
                wait_time = max(reset_time - int(datetime.now(timezone.utc).timestamp()), 60)
                logger.warning(f"Rate limited. Waiting {wait_time}s...")
                await asyncio.sleep(wait_time)
                return await self.search_tweets(query, max_results)

            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as e:
            logger.error(f"API error: {e.response.status_code} - {e.response.text}")
            return {"data": [], "includes": {}}
        except Exception as e:
            logger.error(f"Request failed: {e}")
            return {"data": [], "includes": {}}

    def parse_tweet(self, tweet: dict, users: dict) -> Optional[dict]:
        """Parse tweet into training data format."""
        tweet_id = tweet.get("id")

        if not tweet_id or tweet_id in self.seen_ids:
            return None

        self.seen_ids.add(tweet_id)

        # Get author info
        author_id = tweet.get("author_id")
        author = users.get(author_id, {})
        author_metrics = author.get("public_metrics", {})

        # Calculate author account age
        author_created = author.get("created_at")
        account_age_days = 0
        if author_created:
            try:
                created_date = datetime.fromisoformat(author_created.replace("Z", "+00:00"))
                account_age_days = (datetime.now(timezone.utc) - created_date).days
            except (ValueError, AttributeError):
                pass

        # Get engagement metrics (this is what we predict)
        metrics = tweet.get("public_metrics", {})

        # Extract entities
        entities = tweet.get("entities", {})
        hashtags = [h["tag"] for h in entities.get("hashtags", [])]
        mentions = [m["username"] for m in entities.get("mentions", [])]
        urls = entities.get("urls", [])

        # Check for media
        has_media = bool(tweet.get("attachments", {}).get("media_keys"))

        # Parse timestamp
        created_at = tweet.get("created_at", "")

        return {
            # Identifiers
            "tweet_id": tweet_id,
            "author_id": author_id,
            "created_at": created_at,

            # Content features
            "text": tweet.get("text", ""),
            "text_length": len(tweet.get("text", "")),
            "has_media": has_media,
            "num_hashtags": len(hashtags),
            "num_mentions": len(mentions),
            "num_urls": len(urls),
            "hashtags": ",".join(hashtags),

            # Author features
            "author_followers": author_metrics.get("followers_count", 0),
            "author_following": author_metrics.get("following_count", 0),
            "author_tweets": author_metrics.get("tweet_count", 0),
            "author_verified": author.get("verified", False),
            "author_account_age_days": account_age_days,

            # Engagement metrics (TARGETS for prediction)
            "likes": metrics.get("like_count", 0),
            "retweets": metrics.get("retweet_count", 0),
            "replies": metrics.get("reply_count", 0),
            "quotes": metrics.get("quote_count", 0),
            "impressions": metrics.get("impression_count", 0),

            # Derived target
            "total_engagement": (
                metrics.get("like_count", 0) +
                metrics.get("retweet_count", 0) * 2 +  # Retweets worth more
                metrics.get("reply_count", 0) +
                metrics.get("quote_count", 0) * 2
            ),
        }

    async def collect(self, num_tweets: int = 1000, progress_callback=None) -> list:
        """Collect tweets from multiple queries."""
        tweets_per_query = max(100, num_tweets // len(self.QUERIES))
        total_collected = 0

        logger.info(f"Collecting {num_tweets} tweets across {len(self.QUERIES)} queries...")

        for i, query in enumerate(self.QUERIES):
            if total_collected >= num_tweets:
                break

            logger.info(f"Query {i+1}/{len(self.QUERIES)}: {query[:50]}...")

            result = await self.search_tweets(query, tweets_per_query)

            # Build user lookup
            users = {}
            for user in result.get("includes", {}).get("users", []):
                users[user["id"]] = user

            # Parse tweets
            for tweet in result.get("data", []):
                parsed = self.parse_tweet(tweet, users)
                if parsed:
                    self.collected_tweets.append(parsed)
                    total_collected += 1

                    if progress_callback:
                        progress_callback(total_collected, num_tweets)

            logger.info(f"  Collected {len(result.get('data', []))} tweets. Total: {total_collected}")

            # Rate limit delay
            await asyncio.sleep(2)

        logger.info(f"Collection complete: {len(self.collected_tweets)} unique tweets")
        return self.collected_tweets

    def save_to_csv(self, filepath: str):
        """Save collected tweets to CSV."""
        if not self.collected_tweets:
            logger.warning("No tweets to save!")
            return

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = list(self.collected_tweets[0].keys())

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.collected_tweets)

        logger.info(f"Saved {len(self.collected_tweets)} tweets to {filepath}")

    def save_to_json(self, filepath: str):
        """Save collected tweets to JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.collected_tweets, f, indent=2)

        logger.info(f"Saved {len(self.collected_tweets)} tweets to {filepath}")


async def main():
    parser = argparse.ArgumentParser(description="Collect Twitter data for virality prediction")
    parser.add_argument("--num-tweets", type=int, default=1000, help="Number of tweets to collect")
    parser.add_argument("--output", type=str, default="./data/tweets.csv", help="Output file path")
    parser.add_argument("--format", choices=["csv", "json"], default="csv", help="Output format")
    args = parser.parse_args()

    # Get bearer token
    bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
    if not bearer_token:
        logger.error("TWITTER_BEARER_TOKEN environment variable not set!")
        logger.error("Set it with: export TWITTER_BEARER_TOKEN='your_token'")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("TWITTER DATA COLLECTION FOR VIRALITY PREDICTION")
    print("=" * 60)
    print(f"Target tweets: {args.num_tweets}")
    print(f"Output file: {args.output}")
    print(f"Topics: AI, LLMs, ChatGPT, OpenAI, etc.")
    print("=" * 60 + "\n")

    async with TwitterDataCollector(bearer_token) as collector:
        await collector.collect(args.num_tweets)

        if args.format == "csv":
            collector.save_to_csv(args.output)
        else:
            collector.save_to_json(args.output)

    print("\n" + "=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)
    print(f"Tweets collected: {len(collector.collected_tweets)}")
    print(f"Saved to: {args.output}")
    print("\nNext step: Process data and train models:")
    print("  python scripts/process_data.py")
    print("  python scripts/train_all_models.py --data-source real")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
