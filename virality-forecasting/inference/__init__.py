"""
Inference layer for virality forecasting.

This module provides:
- FastAPI-based prediction API
- Request/response schemas
- Latency testing utilities
"""

from inference.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    HealthResponse,
)

__all__ = [
    "PredictionRequest",
    "PredictionResponse",
    "BatchPredictionRequest",
    "HealthResponse",
]
