"""
API schemas for inference endpoints.

Design Decisions:
- Pydantic models for validation and serialization
- Comprehensive input validation
- Structured uncertainty outputs
- Versioned schema support
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class Platform(str, Enum):
    """Supported platforms."""
    REDDIT = "reddit"
    TWITTER = "twitter"
    GENERIC = "generic"


class MediaType(str, Enum):
    """Types of media attachments."""
    IMAGE = "image"
    VIDEO = "video"
    GIF = "gif"
    LINK = "link"
    NONE = "none"


class ContentFeatures(BaseModel):
    """Features of the content being predicted."""
    text: str = Field(..., min_length=1, max_length=10000, description="Content text")
    text_length: Optional[int] = Field(None, description="Pre-computed text length")
    has_media: bool = Field(False, description="Whether content has media")
    media_type: Optional[MediaType] = Field(None, description="Type of media")
    hashtags: List[str] = Field(default_factory=list, description="Hashtags in content")
    mentions: List[str] = Field(default_factory=list, description="User mentions")

    @field_validator("text_length", mode="before")
    @classmethod
    def compute_text_length(cls, v, info):
        if v is None and "text" in info.data:
            return len(info.data["text"])
        return v


class AuthorFeatures(BaseModel):
    """Features of the content author."""
    author_id: str = Field(..., description="Author identifier")
    follower_count: int = Field(0, ge=0, description="Number of followers")
    following_count: int = Field(0, ge=0, description="Number following")
    account_age_days: int = Field(365, ge=0, description="Account age in days")
    verified: bool = Field(False, description="Whether account is verified")
    historical_viral_rate: float = Field(0.0, ge=0, le=1, description="Historical viral rate")


class EngagementSnapshot(BaseModel):
    """Current engagement state."""
    likes: int = Field(0, ge=0)
    shares: int = Field(0, ge=0)
    comments: int = Field(0, ge=0)
    views: Optional[int] = Field(None, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PredictionRequest(BaseModel):
    """Request for single content prediction."""
    content_id: str = Field(..., description="Unique content identifier")
    platform: Platform = Field(..., description="Source platform")
    created_at: datetime = Field(..., description="When content was created")

    content: ContentFeatures = Field(..., description="Content features")
    author: AuthorFeatures = Field(..., description="Author features")
    current_engagement: Optional[EngagementSnapshot] = Field(None, description="Current engagement")

    # Optional pre-computed features
    features: Optional[Dict[str, float]] = Field(None, description="Pre-computed features")

    # Prediction options
    prediction_window_hours: int = Field(24, ge=1, le=168, description="Prediction horizon")
    include_uncertainty: bool = Field(True, description="Include uncertainty estimates")
    include_explanation: bool = Field(False, description="Include feature importance")

    model_config = {
        "json_schema_extra": {
            "example": {
                "content_id": "post_12345",
                "platform": "twitter",
                "created_at": "2024-01-15T10:30:00Z",
                "content": {
                    "text": "Breaking: Major announcement coming soon! #tech #news",
                    "has_media": True,
                    "media_type": "image",
                    "hashtags": ["tech", "news"],
                },
                "author": {
                    "author_id": "user_789",
                    "follower_count": 50000,
                    "verified": True,
                },
                "prediction_window_hours": 24,
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions."""
    requests: List[PredictionRequest] = Field(..., min_length=1, max_length=100)
    parallel: bool = Field(True, description="Process requests in parallel")


class UncertaintyEstimate(BaseModel):
    """Uncertainty information for a prediction."""
    epistemic: float = Field(..., description="Model uncertainty")
    aleatoric: float = Field(..., description="Data uncertainty")
    total: float = Field(..., description="Total uncertainty")
    confidence_lower: float = Field(..., description="Lower confidence bound")
    confidence_upper: float = Field(..., description="Upper confidence bound")
    confidence_level: float = Field(0.95, description="Confidence level (e.g., 0.95)")


class FeatureImportance(BaseModel):
    """Feature importance explanation."""
    feature_name: str
    importance: float
    direction: str = Field(..., description="positive or negative")


class PredictionResponse(BaseModel):
    """Response for a single prediction."""
    content_id: str
    prediction: float = Field(..., description="Predicted engagement score")
    prediction_window_hours: int

    # Normalized prediction
    viral_probability: float = Field(..., ge=0, le=1, description="Probability of going viral")
    viral_percentile: float = Field(..., ge=0, le=100, description="Percentile vs historical")

    # Uncertainty
    uncertainty: Optional[UncertaintyEstimate] = None

    # Explanation
    top_features: Optional[List[FeatureImportance]] = None

    # Ensemble details
    models_used: List[str] = Field(default_factory=list, description="List of models used for prediction")
    model_predictions: Optional[Dict[str, float]] = Field(None, description="Individual predictions from each model")

    # Metadata
    model_version: str = Field("v1", description="Model version used")
    latency_ms: float = Field(..., description="Prediction latency in ms")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BatchPredictionError(BaseModel):
    """Error information for a failed batch item."""
    content_id: str
    error: str
    index: int


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""
    predictions: List[PredictionResponse]
    failed: List[BatchPredictionError] = Field(default_factory=list)
    total_latency_ms: float
    avg_latency_ms: float
    success_count: int = 0
    failure_count: int = 0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field("healthy")
    model_loaded: bool = True
    model_version: str = "v1"
    uptime_seconds: float = 0.0
    predictions_served: int = 0
    avg_latency_ms: float = 0.0

    # Component health
    feature_store_connected: bool = True
    model_registry_connected: bool = True


class ModelInfo(BaseModel):
    """Information about loaded model."""
    name: str
    version: str
    type: str
    loaded_at: datetime
    features_count: int
    training_date: Optional[datetime] = None
    metrics: Dict[str, float] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    error_code: str
    details: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    request_id: Optional[str] = None
