"""Data collectors for various social media platforms."""

from ingestion.collectors.reddit_collector import RedditCollector
from ingestion.collectors.twitter_collector import TwitterCollector
from ingestion.collectors.synthetic_stream import SyntheticStreamGenerator

__all__ = ["RedditCollector", "TwitterCollector", "SyntheticStreamGenerator"]
