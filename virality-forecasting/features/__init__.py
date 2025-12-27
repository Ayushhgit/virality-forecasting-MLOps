"""
Feature engineering layer for virality forecasting.

This module provides:
- Online features: computed in real-time from streaming data
- Offline features: computed in batch from historical data
- Feature store: unified interface for feature access
"""

from features.feature_store import FeatureStore, FeatureVector

__all__ = ["FeatureStore", "FeatureVector"]
