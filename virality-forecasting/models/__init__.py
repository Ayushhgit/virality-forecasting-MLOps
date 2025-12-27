"""
Model layer for virality forecasting.

This module provides:
- Baseline models (LightGBM)
- Temporal models (Transformer)
- Uncertainty quantification (MC Dropout, Calibration)
- Model routing for ensemble predictions
"""

from models.model_router import ModelRouter, ModelConfig

__all__ = ["ModelRouter", "ModelConfig"]
