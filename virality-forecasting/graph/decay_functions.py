"""
Temporal decay functions for edge weights.

Design Decisions:
- Multiple decay models for different spreading patterns
- Configurable parameters for tuning
- Support for both discrete and continuous time
- Memory-efficient vectorized operations
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Union

import numpy as np


class DecayFunction(ABC):
    """Abstract base class for temporal decay functions."""

    @abstractmethod
    def decay(self, age_hours: float) -> float:
        """
        Compute decay factor for given age.

        Args:
            age_hours: Age in hours

        Returns:
            Decay factor between 0 and 1
        """
        pass

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        """Vectorized decay computation."""
        return np.vectorize(self.decay)(ages_hours)

    def effective_weight(
        self,
        base_weight: float,
        timestamp: datetime,
        reference_time: Optional[datetime] = None,
    ) -> float:
        """Compute weight after decay."""
        reference_time = reference_time or datetime.now(timezone.utc)
        age_hours = (reference_time - timestamp).total_seconds() / 3600
        return base_weight * self.decay(age_hours)


@dataclass
class ExponentialDecay(DecayFunction):
    """
    Exponential decay: w(t) = exp(-λt)

    Properties:
    - Constant half-life
    - Memoryless (future decay independent of past)
    - Commonly used for modeling information spread
    """
    half_life_hours: float = 24.0

    def __post_init__(self):
        self.lambda_param = math.log(2) / self.half_life_hours

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0
        return math.exp(-self.lambda_param * age_hours)

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        ages_clipped = np.maximum(ages_hours, 0)
        return np.exp(-self.lambda_param * ages_clipped)


@dataclass
class PowerLawDecay(DecayFunction):
    """
    Power-law decay: w(t) = 1 / (1 + t/τ)^α

    Properties:
    - Heavy tail (slow decay for old items)
    - Models long-term memory effects
    - Common in social network dynamics
    """
    tau: float = 24.0  # Time constant
    alpha: float = 1.0  # Decay exponent

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0
        return 1.0 / (1.0 + age_hours / self.tau) ** self.alpha

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        ages_clipped = np.maximum(ages_hours, 0)
        return 1.0 / (1.0 + ages_clipped / self.tau) ** self.alpha


@dataclass
class LinearDecay(DecayFunction):
    """
    Linear decay: w(t) = max(0, 1 - t/T)

    Properties:
    - Simple, interpretable
    - Zero after cutoff time
    - Useful for hard time windows
    """
    cutoff_hours: float = 72.0

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0
        return max(0.0, 1.0 - age_hours / self.cutoff_hours)

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        ages_clipped = np.maximum(ages_hours, 0)
        return np.maximum(0.0, 1.0 - ages_clipped / self.cutoff_hours)


@dataclass
class LogisticDecay(DecayFunction):
    """
    Logistic decay: w(t) = 1 / (1 + exp(k(t - t₀)))

    Properties:
    - S-curve shape
    - Configurable steepness and midpoint
    - Models threshold effects
    """
    midpoint_hours: float = 24.0
    steepness: float = 0.2

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0
        exponent = self.steepness * (age_hours - self.midpoint_hours)
        # Clip to avoid overflow
        exponent = min(exponent, 700)
        return 1.0 / (1.0 + math.exp(exponent))

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        ages_clipped = np.maximum(ages_hours, 0)
        exponent = self.steepness * (ages_clipped - self.midpoint_hours)
        exponent = np.clip(exponent, -700, 700)
        return 1.0 / (1.0 + np.exp(exponent))


@dataclass
class CompositeDecay(DecayFunction):
    """
    Composite decay combining multiple functions.

    Useful for modeling complex decay patterns with
    multiple timescales.
    """
    components: list[tuple[DecayFunction, float]]  # (function, weight)

    def __post_init__(self):
        # Normalize weights
        total = sum(w for _, w in self.components)
        self.components = [(f, w/total) for f, w in self.components]

    def decay(self, age_hours: float) -> float:
        return sum(
            weight * func.decay(age_hours)
            for func, weight in self.components
        )

    def decay_batch(self, ages_hours: np.ndarray) -> np.ndarray:
        result = np.zeros_like(ages_hours)
        for func, weight in self.components:
            result += weight * func.decay_batch(ages_hours)
        return result


@dataclass
class ViralDecay(DecayFunction):
    """
    Viral content decay model.

    Two-phase decay:
    1. Initial spike phase with potential growth
    2. Long-tail decay phase

    Inspired by viral spreading dynamics.
    """
    peak_hours: float = 6.0       # Time to peak
    spike_decay: float = 12.0     # Fast initial decay
    tail_decay: float = 72.0      # Slow long-term decay
    peak_multiplier: float = 2.0  # Max amplification at peak

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0

        if age_hours < self.peak_hours:
            # Rising phase (log curve)
            progress = age_hours / self.peak_hours
            return 1.0 + (self.peak_multiplier - 1.0) * math.log1p(progress * 10) / math.log(11)

        else:
            # Decay phase (two-component exponential)
            age_after_peak = age_hours - self.peak_hours

            fast = 0.7 * math.exp(-math.log(2) * age_after_peak / self.spike_decay)
            slow = 0.3 * math.exp(-math.log(2) * age_after_peak / self.tail_decay)

            return self.peak_multiplier * (fast + slow)


class AdaptiveDecay(DecayFunction):
    """
    Adaptive decay that learns from observed patterns.

    Updates decay parameters based on actual engagement
    decay observed in data.
    """

    def __init__(
        self,
        initial_half_life: float = 24.0,
        learning_rate: float = 0.01,
        min_half_life: float = 1.0,
        max_half_life: float = 168.0,
    ):
        self.half_life = initial_half_life
        self.learning_rate = learning_rate
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life

        self._observations: list[tuple[float, float]] = []  # (age, actual_ratio)

    def decay(self, age_hours: float) -> float:
        if age_hours < 0:
            return 1.0
        lambda_param = math.log(2) / self.half_life
        return math.exp(-lambda_param * age_hours)

    def observe(self, age_hours: float, actual_weight_ratio: float) -> None:
        """
        Record an observation for learning.

        Args:
            age_hours: Age when weight was observed
            actual_weight_ratio: Actual weight / initial weight
        """
        self._observations.append((age_hours, actual_weight_ratio))

        # Update after enough observations
        if len(self._observations) >= 100:
            self._update_parameters()
            self._observations = self._observations[-50:]  # Keep recent

    def _update_parameters(self) -> None:
        """Update decay parameters based on observations."""
        if len(self._observations) < 10:
            return

        # Fit exponential decay to observations
        ages = np.array([a for a, _ in self._observations])
        ratios = np.array([r for _, r in self._observations])

        # Filter valid observations
        valid = ratios > 0.01
        if valid.sum() < 5:
            return

        ages = ages[valid]
        log_ratios = np.log(np.clip(ratios[valid], 0.01, 1.0))

        # Linear regression in log space: log(r) = -λ * t
        # Optimal λ minimizes squared error
        if len(ages) > 1:
            lambda_estimate = -np.sum(ages * log_ratios) / (np.sum(ages ** 2) + 1e-10)
            lambda_estimate = max(lambda_estimate, 1e-6)

            new_half_life = math.log(2) / lambda_estimate
            new_half_life = np.clip(new_half_life, self.min_half_life, self.max_half_life)

            # Smooth update
            self.half_life = (1 - self.learning_rate) * self.half_life + self.learning_rate * new_half_life


def get_decay_function(
    decay_type: str,
    **kwargs
) -> DecayFunction:
    """
    Factory function to create decay functions.

    Args:
        decay_type: One of 'exponential', 'power', 'linear', 'logistic', 'viral'
        **kwargs: Parameters for the decay function

    Returns:
        Configured DecayFunction
    """
    decay_classes = {
        "exponential": ExponentialDecay,
        "power": PowerLawDecay,
        "linear": LinearDecay,
        "logistic": LogisticDecay,
        "viral": ViralDecay,
    }

    if decay_type not in decay_classes:
        raise ValueError(f"Unknown decay type: {decay_type}. Options: {list(decay_classes.keys())}")

    return decay_classes[decay_type](**kwargs)
