"""
Sentiment volatility features for virality prediction.

Design Decisions:
- Uses pre-trained transformer for sentiment analysis
- Tracks sentiment distribution over time, not just average
- Volatility captures controversy (high variance = polarizing content)
- Batched inference for efficiency
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SentimentScore:
    """Individual sentiment analysis result."""
    positive: float
    negative: float
    neutral: float
    timestamp: datetime
    text_hash: str

    @property
    def compound(self) -> float:
        """Compound score: positive - negative."""
        return self.positive - self.negative

    @property
    def polarity(self) -> float:
        """Polarity: how non-neutral the sentiment is."""
        return 1.0 - self.neutral


@dataclass
class SentimentVolatilityFeatures:
    """Container for sentiment volatility features."""
    content_id: str
    timestamp: datetime

    # Current sentiment
    current_positive: float = 0.0
    current_negative: float = 0.0
    current_neutral: float = 0.0
    current_compound: float = 0.0

    # Aggregate sentiment stats
    mean_compound: float = 0.0
    std_compound: float = 0.0
    mean_polarity: float = 0.0

    # Distribution features
    positive_ratio: float = 0.0  # % of positive comments
    negative_ratio: float = 0.0  # % of negative comments
    neutral_ratio: float = 0.0   # % of neutral comments

    # Volatility features
    sentiment_volatility: float = 0.0  # Std of compound scores
    polarity_volatility: float = 0.0   # Std of polarity
    sentiment_range: float = 0.0       # Max - min compound

    # Temporal dynamics
    sentiment_trend: float = 0.0       # Change in sentiment over time
    volatility_trend: float = 0.0      # Change in volatility over time

    # Controversy indicator
    controversy_score: float = 0.0     # High when both positive and negative

    # Sample count
    num_samples: int = 0

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for model input."""
        return np.array([
            self.current_positive, self.current_negative, self.current_neutral,
            self.current_compound, self.mean_compound, self.std_compound,
            self.mean_polarity, self.positive_ratio, self.negative_ratio,
            self.neutral_ratio, self.sentiment_volatility, self.polarity_volatility,
            self.sentiment_range, self.sentiment_trend, self.volatility_trend,
            self.controversy_score, self.num_samples,
        ], dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        """Return feature names for interpretability."""
        return [
            "current_positive", "current_negative", "current_neutral",
            "current_compound", "mean_compound", "std_compound",
            "mean_polarity", "positive_ratio", "negative_ratio",
            "neutral_ratio", "sentiment_volatility", "polarity_volatility",
            "sentiment_range", "sentiment_trend", "volatility_trend",
            "controversy_score", "num_samples",
        ]


class SentimentVolatilityComputer:
    """
    Computes sentiment volatility features from text streams.

    Uses transformer-based sentiment analysis with caching
    for efficiency in streaming scenarios.
    """

    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
        batch_size: int = 32,
        cache_size: int = 10000,
        max_history_hours: float = 24.0,
    ):
        """
        Initialize sentiment volatility computer.

        Args:
            model_name: HuggingFace model for sentiment analysis
            batch_size: Batch size for inference
            cache_size: LRU cache size for sentiment scores
            max_history_hours: How far back to track sentiment
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_history_hours = max_history_hours

        self._model = None
        self._tokenizer = None
        self._model_loaded = False

        # Per-content sentiment history
        self._history: dict[str, list[SentimentScore]] = defaultdict(list)

        # Cache for text -> sentiment (avoids re-analyzing same text)
        self._cache_size = cache_size

    def _load_model(self) -> None:
        """Lazy load the sentiment model."""
        if self._model_loaded:
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()

            # Move to GPU if available
            if torch.cuda.is_available():
                self._model = self._model.cuda()

            self._model_loaded = True
            logger.info(f"Loaded sentiment model: {self.model_name}")

        except ImportError:
            logger.warning("Transformers not available, using fallback sentiment")
            self._model_loaded = True
        except Exception as e:
            logger.error(f"Failed to load sentiment model: {e}")
            self._model_loaded = True

    @lru_cache(maxsize=10000)
    def _analyze_text_cached(self, text: str) -> tuple[float, float, float]:
        """
        Analyze sentiment with caching.

        Returns (positive, negative, neutral) scores.
        """
        return self._analyze_text(text)

    def _analyze_text(self, text: str) -> tuple[float, float, float]:
        """
        Analyze sentiment of a single text.

        Returns (positive, negative, neutral) scores.
        """
        self._load_model()

        if self._model is None or self._tokenizer is None:
            # Fallback: simple lexicon-based sentiment
            return self._fallback_sentiment(text)

        try:
            import torch

            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                scores = torch.softmax(outputs.logits, dim=1)[0].cpu().numpy()

            # Model outputs: negative, neutral, positive
            return float(scores[2]), float(scores[0]), float(scores[1])

        except Exception as e:
            logger.warning(f"Sentiment analysis failed: {e}")
            return self._fallback_sentiment(text)

    def _fallback_sentiment(self, text: str) -> tuple[float, float, float]:
        """Simple lexicon-based fallback sentiment."""
        text_lower = text.lower()

        positive_words = {
            "good", "great", "awesome", "amazing", "love", "best",
            "excellent", "wonderful", "fantastic", "happy", "beautiful",
        }
        negative_words = {
            "bad", "terrible", "awful", "hate", "worst", "horrible",
            "disappointing", "sad", "angry", "ugly", "failure",
        }

        words = set(text_lower.split())
        pos_count = len(words & positive_words)
        neg_count = len(words & negative_words)
        total = pos_count + neg_count + 1  # +1 to avoid division by zero

        positive = pos_count / total
        negative = neg_count / total
        neutral = 1.0 - positive - negative

        return positive, negative, max(0, neutral)

    def analyze_batch(self, texts: list[str]) -> list[tuple[float, float, float]]:
        """
        Analyze sentiment of multiple texts efficiently.

        Args:
            texts: List of texts to analyze

        Returns:
            List of (positive, negative, neutral) tuples
        """
        self._load_model()

        if self._model is None or self._tokenizer is None:
            return [self._fallback_sentiment(t) for t in texts]

        try:
            import torch

            results = []

            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]

                inputs = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128,
                    padding=True,
                )

                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self._model(**inputs)
                    scores = torch.softmax(outputs.logits, dim=1).cpu().numpy()

                for score in scores:
                    # Model outputs: negative, neutral, positive
                    results.append((float(score[2]), float(score[0]), float(score[1])))

            return results

        except Exception as e:
            logger.warning(f"Batch sentiment analysis failed: {e}")
            return [self._fallback_sentiment(t) for t in texts]

    def add_text(
        self,
        content_id: str,
        text: str,
        timestamp: Optional[datetime] = None,
    ) -> SentimentScore:
        """
        Add a text (e.g., comment) and compute sentiment.

        Args:
            content_id: Content this text is associated with
            text: The text to analyze
            timestamp: When the text was posted

        Returns:
            SentimentScore for the text
        """
        timestamp = timestamp or datetime.now(timezone.utc)
        text_hash = str(hash(text))

        # Check cache
        cached = self._analyze_text_cached(text[:500])  # Truncate for cache key
        positive, negative, neutral = cached

        score = SentimentScore(
            positive=positive,
            negative=negative,
            neutral=neutral,
            timestamp=timestamp,
            text_hash=text_hash,
        )

        # Add to history
        self._history[content_id].append(score)
        self._prune_history(content_id)

        return score

    def _prune_history(self, content_id: str) -> None:
        """Remove old sentiment scores from history."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.max_history_hours)
        self._history[content_id] = [
            s for s in self._history[content_id]
            if s.timestamp >= cutoff
        ]

    def compute_features(
        self,
        content_id: str,
        current_time: Optional[datetime] = None,
    ) -> SentimentVolatilityFeatures:
        """
        Compute sentiment volatility features for content.

        Args:
            content_id: Content to compute features for
            current_time: Reference time for temporal features

        Returns:
            SentimentVolatilityFeatures with all computed metrics
        """
        current_time = current_time or datetime.now(timezone.utc)
        self._prune_history(content_id)

        history = self._history.get(content_id, [])

        features = SentimentVolatilityFeatures(
            content_id=content_id,
            timestamp=current_time,
            num_samples=len(history),
        )

        if not history:
            return features

        # Current (most recent) sentiment
        latest = history[-1]
        features.current_positive = latest.positive
        features.current_negative = latest.negative
        features.current_neutral = latest.neutral
        features.current_compound = latest.compound

        # Aggregate stats
        compounds = [s.compound for s in history]
        polarities = [s.polarity for s in history]

        features.mean_compound = float(np.mean(compounds))
        features.std_compound = float(np.std(compounds)) if len(compounds) > 1 else 0.0
        features.mean_polarity = float(np.mean(polarities))

        # Distribution ratios
        positive_count = sum(1 for s in history if s.compound > 0.1)
        negative_count = sum(1 for s in history if s.compound < -0.1)
        neutral_count = len(history) - positive_count - negative_count

        features.positive_ratio = positive_count / len(history)
        features.negative_ratio = negative_count / len(history)
        features.neutral_ratio = neutral_count / len(history)

        # Volatility
        features.sentiment_volatility = features.std_compound
        features.polarity_volatility = float(np.std(polarities)) if len(polarities) > 1 else 0.0
        features.sentiment_range = float(np.max(compounds) - np.min(compounds))

        # Temporal dynamics
        if len(history) >= 3:
            # Split into halves and compare
            mid = len(history) // 2
            first_half = [s.compound for s in history[:mid]]
            second_half = [s.compound for s in history[mid:]]

            features.sentiment_trend = float(np.mean(second_half) - np.mean(first_half))

            # Volatility trend
            first_vol = float(np.std(first_half)) if len(first_half) > 1 else 0
            second_vol = float(np.std(second_half)) if len(second_half) > 1 else 0
            features.volatility_trend = second_vol - first_vol

        # Controversy score: high when both positive and negative are significant
        features.controversy_score = 2 * min(
            features.positive_ratio,
            features.negative_ratio
        )

        return features

    def get_content_ids(self) -> list[str]:
        """Return all tracked content IDs."""
        return list(self._history.keys())

    def clear_content(self, content_id: str) -> None:
        """Remove tracking for a content item."""
        self._history.pop(content_id, None)

    def clear_cache(self) -> None:
        """Clear the sentiment analysis cache."""
        self._analyze_text_cached.cache_clear()
