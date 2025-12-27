#!/usr/bin/env python3
"""
Data Processing Script - Converts raw tweets to training features.

Usage:
    python scripts/process_data.py
    python scripts/process_data.py --input data/tweets.csv --output data/training_data.csv
"""

import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataProcessor:
    """Processes raw tweet data into ML-ready features."""

    def __init__(self):
        self.feature_names = [
            "text_length",
            "has_media",
            "num_hashtags",
            "num_mentions",
            "num_urls",
            "log_followers",
            "log_following",
            "follower_following_ratio",
            "log_author_tweets",
            "is_verified",
            "account_age_days",
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "is_weekend",
            "text_has_question",
            "text_has_exclamation",
            "text_has_numbers",
            "avg_word_length",
            "num_words",
        ]

    def extract_features(self, tweet: Dict) -> Dict:
        """Extract ML features from a tweet."""
        # Parse timestamp
        created_at = tweet.get("created_at", "")
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            hour = dt.hour
            day_of_week = dt.weekday()
        except (ValueError, AttributeError):
            hour = 12
            day_of_week = 3

        text = tweet.get("text", "")
        words = text.split()

        # Calculate features
        followers = int(tweet.get("author_followers", 0))
        following = int(tweet.get("author_following", 1))

        features = {
            # Content features
            "text_length": int(tweet.get("text_length", len(text))),
            "has_media": 1 if tweet.get("has_media") in [True, "True", "true", 1, "1"] else 0,
            "num_hashtags": int(tweet.get("num_hashtags", 0)),
            "num_mentions": int(tweet.get("num_mentions", 0)),
            "num_urls": int(tweet.get("num_urls", 0)),

            # Author features
            "log_followers": np.log1p(followers),
            "log_following": np.log1p(following),
            "follower_following_ratio": min(followers / max(following, 1), 100),  # Cap at 100 to avoid extreme values
            "log_author_tweets": np.log1p(int(tweet.get("author_tweets", 0))),
            "is_verified": 1 if tweet.get("author_verified") in [True, "True", "true", 1, "1"] else 0,
            "account_age_days": int(tweet.get("author_account_age_days", 0)),

            # Temporal features
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "day_of_week": day_of_week / 6.0,
            "is_weekend": 1 if day_of_week >= 5 else 0,

            # Text features
            "text_has_question": 1 if "?" in text else 0,
            "text_has_exclamation": 1 if "!" in text else 0,
            "text_has_numbers": 1 if any(c.isdigit() for c in text) else 0,
            "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
            "num_words": len(words),
        }

        return features

    def process_file(self, input_path: str, output_path: str):
        """Process raw tweet CSV into training data."""
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            logger.error(f"Input file not found: {input_path}")
            return

        logger.info(f"Processing {input_path}...")

        processed_data = []

        with open(input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                features = self.extract_features(row)

                # Add target (what we're predicting)
                target = int(row.get("total_engagement", 0))

                # Add metadata
                features["tweet_id"] = row.get("tweet_id", "")
                features["target"] = target
                features["likes"] = int(row.get("likes", 0))
                features["retweets"] = int(row.get("retweets", 0))

                processed_data.append(features)

        # Filter out tweets with very low engagement (noise)
        min_engagement = 1
        processed_data = [d for d in processed_data if d["target"] >= min_engagement]

        logger.info(f"Processed {len(processed_data)} tweets (filtered low engagement)")

        # Save processed data
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = ["tweet_id"] + self.feature_names + ["target", "likes", "retweets"]

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(processed_data)

        logger.info(f"Saved processed data to {output_path}")

        # Print statistics
        targets = [d["target"] for d in processed_data]
        print("\n" + "=" * 60)
        print("DATA STATISTICS")
        print("=" * 60)
        print(f"Total samples: {len(processed_data)}")
        print(f"Target (engagement) stats:")
        print(f"  Min: {min(targets)}")
        print(f"  Max: {max(targets)}")
        print(f"  Mean: {np.mean(targets):.2f}")
        print(f"  Median: {np.median(targets):.2f}")
        print(f"  Std: {np.std(targets):.2f}")
        print(f"\nFeatures: {len(self.feature_names)}")
        print("=" * 60 + "\n")

        return processed_data


def main():
    parser = argparse.ArgumentParser(description="Process raw tweets into training features")
    parser.add_argument("--input", type=str, default="./data/tweets.csv", help="Input CSV file")
    parser.add_argument("--output", type=str, default="./data/training_data.csv", help="Output CSV file")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("DATA PROCESSING")
    print("=" * 60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print("=" * 60 + "\n")

    processor = DataProcessor()
    processor.process_file(args.input, args.output)

    print("Next step: Train models on real data:")
    print("  python scripts/train_all_models.py --data-source real")
    print()


if __name__ == "__main__":
    main()
