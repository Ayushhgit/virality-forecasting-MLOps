"""
Training layer for virality forecasting.

This module provides:
- Training pipeline orchestration
- Validation strategies
- MLflow experiment tracking
"""

from training.train_pipeline import TrainingPipeline, TrainingConfig
from training.validation import TemporalValidator, ValidationResult

__all__ = [
    "TrainingPipeline",
    "TrainingConfig",
    "TemporalValidator",
    "ValidationResult",
]
