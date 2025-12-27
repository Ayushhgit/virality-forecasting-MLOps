"""
FastAPI-based inference API for virality prediction.

Design Decisions:
- Async endpoints for high throughput
- Request batching for efficiency
- Comprehensive error handling
- Prometheus metrics integration
"""

import asyncio
import logging
import math
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from inference.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchPredictionError,
    HealthResponse,
    ModelInfo,
    ErrorResponse,
    UncertaintyEstimate,
)

logger = logging.getLogger(__name__)


def _compute_percentile(score: float) -> float:
    """Compute percentile rank based on engagement score.

    Uses empirical thresholds based on typical social media engagement distributions.
    Returns values from 0 to 99.9 with more granular steps.
    """
    thresholds = [
        (0, 0), (2, 5), (5, 10), (8, 15), (10, 20), (15, 30), (20, 40),
        (30, 50), (40, 55), (50, 60), (60, 65), (75, 70), (100, 75),
        (150, 80), (200, 85), (300, 90), (500, 93), (750, 95),
        (1000, 97), (2000, 98), (3000, 99), (5000, 99.5), (10000, 99.9),
    ]
    for threshold, pct in reversed(thresholds):
        if score >= threshold:
            return pct
    return 0.0


def _compute_viral_probability(score: float) -> float:
    """Compute viral probability using sigmoid function.

    Uses a sigmoid centered at viral_threshold=100 to convert raw scores
    to a proper probability between 0 and 1.
    """
    viral_threshold = 100.0
    steepness = 0.05
    try:
        return round(1.0 / (1.0 + math.exp(-steepness * (score - viral_threshold))), 4)
    except OverflowError:
        return 0.0 if score < viral_threshold else 1.0


def validate_environment():
    """Validate required environment variables and log warnings for missing optional ones."""
    errors = []
    warnings = []

    model_type = os.getenv("MODEL_TYPE", "ensemble")
    models_dir = Path(os.getenv("MODELS_DIR", "./models/production"))

    if model_type == "ensemble":
        # In ensemble mode, check if models directory exists and has at least one model
        if not models_dir.exists():
            errors.append(f"MODELS_DIR '{models_dir}' does not exist. Please train models first with: python scripts/train_all_models.py")
        else:
            # Check for any model files
            model_files = [
                models_dir / "lightgbm_model.pkl",
                models_dir / "temporal_transformer.pt",
                models_dir / "gnn_model.pt",
            ]
            if not any(f.exists() for f in model_files):
                errors.append(f"No trained models found in '{models_dir}'. Please train models first with: python scripts/train_all_models.py")
    else:
        # Single model mode - check specific model path
        model_path = os.getenv("MODEL_PATH", "./models/production/model.pkl")
        if not os.path.exists(model_path):
            errors.append(f"MODEL_PATH '{model_path}' does not exist. Please train models first with: python scripts/train_all_models.py")

    # Check CORS configuration
    cors_origins = os.getenv("CORS_ORIGINS")
    if not cors_origins:
        warnings.append("CORS_ORIGINS not set, allowing all origins (not recommended for production)")

    # Log all warnings
    for warning in warnings:
        logger.warning(f"Environment validation: {warning}")

    # Log errors
    for error in errors:
        logger.error(f"Environment validation: {error}")

    return len(errors) == 0, errors


# MLflow tracking for inference metrics
try:
    from training.mlflow_tracking import MLflowTracker
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False
    MLflowTracker = None


# Application state
class AppState:
    """Global application state."""

    def __init__(self):
        self.model = None  # Primary model (for backward compatibility)
        self.models = {}  # Dict of all loaded models: {"lightgbm": model, "temporal": model, "gnn": model}
        self.model_version = "v1"
        self.loaded_at: Optional[datetime] = None
        self.start_time = time.time()
        self.predictions_served = 0
        self.total_latency_ms = 0.0
        self.feature_store = None
        self.ensemble_mode = False  # Whether to use ensemble predictions
        self.mlflow_tracker: Optional[MLflowTracker] = None  # MLflow tracker for metrics

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self.start_time

    @property
    def avg_latency_ms(self) -> float:
        if self.predictions_served == 0:
            return 0.0
        return self.total_latency_ms / self.predictions_served

    @property
    def loaded_models(self) -> list:
        """Return list of loaded model names."""
        return list(self.models.keys())


state = AppState()


# Lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info("Starting virality prediction API...")

    # Initialize MLflow tracker for inference metrics
    if HAS_MLFLOW:
        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
        experiment_name = os.getenv("MLFLOW_EXPERIMENT", "virality-inference")
        state.mlflow_tracker = MLflowTracker(
            tracking_uri=mlflow_uri,
            experiment_name=experiment_name,
        )
        if state.mlflow_tracker.is_enabled:
            state.mlflow_tracker.start_run(
                run_name=f"inference_{datetime.now():%Y%m%d_%H%M%S}",
                tags={"service": "inference-api"}
            )
            logger.info("MLflow tracking enabled for inference metrics")

    is_valid, errors = validate_environment()
    if not is_valid:
        logger.error("=" * 60)
        logger.error("STARTUP FAILED - Missing trained models")
        logger.error("=" * 60)
        for error in errors:
            logger.error(error)
        logger.error("")
        logger.error("To train models, run:")
        logger.error("  cd virality-forecasting")
        logger.error("  python scripts/train_all_models.py")
        logger.error("=" * 60)
        raise RuntimeError("No trained model found. Please train models first.")

    await load_model()

    # Log model info to MLflow
    if state.mlflow_tracker and state.mlflow_tracker.is_enabled:
        state.mlflow_tracker.log_params({
            "model_version": state.model_version,
            "ensemble_mode": state.ensemble_mode,
            "loaded_models": ",".join(state.loaded_models),
        })

    logger.info("API ready to serve predictions")

    yield

    # Shutdown - log final metrics
    if state.mlflow_tracker and state.mlflow_tracker.is_enabled:
        state.mlflow_tracker.log_metrics({
            "total_predictions": state.predictions_served,
            "avg_latency_ms": state.avg_latency_ms,
            "uptime_seconds": state.uptime_seconds,
        })
        state.mlflow_tracker.end_run()

    logger.info("Shutting down API...")
    await cleanup()


async def load_model():
    """Load prediction models. Supports single model or ensemble mode.

    Environment variables:
    - MODEL_TYPE: "lightgbm", "temporal", "gnn", or "ensemble" (default: "ensemble")
    - MODEL_PATH: Path to model file (for single model mode)
    - MODELS_DIR: Directory containing all models (for ensemble mode, default: "./models/production")
    """
    model_type = os.getenv("MODEL_TYPE", "ensemble")
    models_dir = Path(os.getenv("MODELS_DIR", "./models/production"))

    logger.info(f"Loading models in {model_type} mode from {models_dir}")

    # Model file paths
    model_paths = {
        "lightgbm": models_dir / "lightgbm_model.pkl",
        "temporal": models_dir / "temporal_transformer.pt",
        "gnn": models_dir / "gnn_model.pt",
    }

    if model_type == "ensemble":
        # Load all available models
        state.ensemble_mode = True
        loaded_count = 0

        # Try to load LightGBM
        if model_paths["lightgbm"].exists():
            try:
                from models.baselines.lightgbm_model import LightGBMViralityModel
                state.models["lightgbm"] = LightGBMViralityModel.load(model_paths["lightgbm"])
                logger.info(f"Loaded LightGBM model from {model_paths['lightgbm']}")
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Failed to load LightGBM: {e}")

        # Try to load Temporal Transformer
        if model_paths["temporal"].exists():
            try:
                import torch
                from models.temporal.temporal_transformer import TemporalTransformer, TransformerConfig
                checkpoint = torch.load(model_paths["temporal"], map_location="cpu", weights_only=False)
                config = checkpoint.get("config", TransformerConfig())
                model = TemporalTransformer(config)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
                state.models["temporal"] = model
                logger.info(f"Loaded Temporal Transformer from {model_paths['temporal']}")
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Failed to load Temporal Transformer: {e}")

        # Try to load GNN
        if model_paths["gnn"].exists():
            try:
                import torch
                from graph.gnn_model import ViralityGNN, GNNConfig
                checkpoint = torch.load(model_paths["gnn"], map_location="cpu", weights_only=False)
                config = checkpoint.get("config", GNNConfig())
                model = ViralityGNN(config)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
                state.models["gnn"] = model
                logger.info(f"Loaded GNN from {model_paths['gnn']}")
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Failed to load GNN: {e}")

        if loaded_count == 0:
            raise RuntimeError(
                f"No models found in {models_dir}. "
                "Please train models first with: python scripts/train_all_models.py --models lightgbm temporal gnn"
            )

        # Set primary model for backward compatibility
        state.model = state.models.get("lightgbm") or list(state.models.values())[0]
        state.model_version = f"ensemble-{'+'.join(state.models.keys())}"
        logger.info(f"Ensemble mode: loaded {loaded_count} models: {list(state.models.keys())}")

    else:
        # Single model mode
        state.ensemble_mode = False
        model_path = os.getenv("MODEL_PATH") or model_paths.get(model_type)

        if not model_path or not Path(model_path).exists():
            raise RuntimeError(
                f"Model not found at {model_path}. "
                "Please train models first with: python scripts/train_all_models.py"
            )

        try:
            if model_type == "lightgbm":
                from models.baselines.lightgbm_model import LightGBMViralityModel
                state.model = LightGBMViralityModel.load(model_path)
                state.models["lightgbm"] = state.model
                state.model_version = "lightgbm-v1"

            elif model_type == "temporal":
                import torch
                from models.temporal.temporal_transformer import TemporalTransformer, TransformerConfig
                checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
                config = checkpoint.get("config", TransformerConfig())
                state.model = TemporalTransformer(config)
                state.model.load_state_dict(checkpoint["model_state_dict"])
                state.model.eval()
                state.models["temporal"] = state.model
                state.model_version = "temporal-v1"

            elif model_type == "gnn":
                import torch
                from graph.gnn_model import ViralityGNN, GNNConfig
                checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
                config = checkpoint.get("config", GNNConfig())
                state.model = ViralityGNN(config)
                state.model.load_state_dict(checkpoint["model_state_dict"])
                state.model.eval()
                state.models["gnn"] = state.model
                state.model_version = "gnn-v1"

            else:
                raise ValueError(f"Unknown model type: {model_type}. Supported: lightgbm, temporal, gnn, ensemble")

            logger.info(f"Successfully loaded {model_type} model from {model_path}")

        except FileNotFoundError:
            logger.error(f"Model file not found: {model_path}")
            raise RuntimeError(
                f"Model not found at {model_path}. "
                "Please train models first with: python scripts/train_all_models.py"
            )

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    state.loaded_at = datetime.now(timezone.utc)


async def cleanup():
    """Cleanup resources on shutdown."""
    state.model = None


# Create FastAPI app
app = FastAPI(
    title="Virality Forecasting API",
    description="Predict content virality using ML models",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
# SECURITY: Configure allowed origins from environment variable
# In production, set CORS_ORIGINS to comma-separated list of allowed origins
cors_origins = os.getenv("CORS_ORIGINS", "").split(",")
cors_origins = [origin.strip() for origin in cors_origins if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    # Use specific origins if configured, otherwise allow all without credentials
    allow_origins=cors_origins if cors_origins else ["*"],
    # Only allow credentials when specific origins are configured
    allow_credentials=bool(cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_code=f"HTTP_{exc.status_code}",
            request_id=request.headers.get("X-Request-ID"),
        ).model_dump(mode="json"),  # mode="json" ensures datetime is serialized
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            details={"message": str(exc)} if os.getenv("DEBUG") else None,
            request_id=request.headers.get("X-Request-ID"),
        ).model_dump(mode="json"),  # mode="json" ensures datetime is serialized
    )


# Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.model else "unhealthy",
        model_loaded=state.model is not None,
        model_version=state.model_version,
        uptime_seconds=state.uptime_seconds,
        predictions_served=state.predictions_served,
        avg_latency_ms=state.avg_latency_ms,
    )


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get information about the loaded model."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfo(
        name="virality_predictor",
        version=state.model_version,
        type=type(state.model).__name__,
        loaded_at=state.loaded_at,
        features_count=len(getattr(state.model, "feature_names", [])),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Generate virality prediction for a single content item.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Extract features
        features = await extract_features(request)

        # Make prediction
        prediction = await make_prediction(features, request.include_uncertainty)

        latency_ms = (time.time() - start_time) * 1000

        # Update stats
        state.predictions_served += 1
        state.total_latency_ms += latency_ms

        # Log metrics to MLflow (every 100 predictions to reduce overhead)
        if state.mlflow_tracker and state.mlflow_tracker.is_enabled:
            if state.predictions_served % 100 == 0:
                state.mlflow_tracker.log_metrics({
                    "predictions_served": state.predictions_served,
                    "avg_latency_ms": state.avg_latency_ms,
                    "last_prediction_score": float(prediction["score"]),
                }, step=state.predictions_served)

        # Build response
        response = PredictionResponse(
            content_id=request.content_id,
            prediction=float(prediction["score"]),
            prediction_window_hours=request.prediction_window_hours,
            viral_probability=float(prediction.get("viral_prob", 0.5)),
            viral_percentile=float(prediction.get("percentile", 50.0)),
            models_used=prediction.get("models_used", []),
            model_predictions=prediction.get("model_predictions"),
            model_version=state.model_version,
            latency_ms=latency_ms,
        )

        if request.include_uncertainty and "uncertainty" in prediction:
            response.uncertainty = UncertaintyEstimate(
                epistemic=prediction["uncertainty"]["epistemic"],
                aleatoric=prediction["uncertainty"]["aleatoric"],
                total=prediction["uncertainty"]["total"],
                confidence_lower=prediction["uncertainty"]["lower"],
                confidence_upper=prediction["uncertainty"]["upper"],
            )

        return response

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Generate predictions for multiple content items.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    valid_predictions = []
    failed_predictions = []

    if request.parallel:
        # Process in parallel
        tasks = [predict(req) for req in request.requests]
        predictions = await asyncio.gather(*tasks, return_exceptions=True)

        # Track both successes and failures
        for idx, (pred, req) in enumerate(zip(predictions, request.requests)):
            if isinstance(pred, Exception):
                logger.error(f"Batch prediction error for {req.content_id}: {pred}")
                failed_predictions.append(BatchPredictionError(
                    content_id=req.content_id,
                    error=str(pred),
                    index=idx,
                ))
            else:
                valid_predictions.append(pred)
    else:
        # Process sequentially
        for idx, req in enumerate(request.requests):
            try:
                pred = await predict(req)
                valid_predictions.append(pred)
            except Exception as e:
                logger.error(f"Batch prediction error for {req.content_id}: {e}")
                failed_predictions.append(BatchPredictionError(
                    content_id=req.content_id,
                    error=str(e),
                    index=idx,
                ))

    total_latency = (time.time() - start_time) * 1000

    return BatchPredictionResponse(
        predictions=valid_predictions,
        failed=failed_predictions,
        total_latency_ms=total_latency,
        avg_latency_ms=total_latency / len(request.requests) if request.requests else 0,
        success_count=len(valid_predictions),
        failure_count=len(failed_predictions),
    )


async def extract_features(request: PredictionRequest) -> np.ndarray:
    """Extract features from prediction request.

    Must match FEATURE_NAMES from scripts/train_all_models.py (20 features):
    text_length, has_media, num_hashtags, num_mentions, num_urls,
    log_followers, log_following, follower_following_ratio, log_author_tweets,
    is_verified, account_age_days, hour_sin, hour_cos, day_of_week, is_weekend,
    text_has_question, text_has_exclamation, text_has_numbers, avg_word_length, num_words
    """
    # If pre-computed features provided, use them
    if request.features:
        return np.array(list(request.features.values())).reshape(1, -1)

    text = request.content.text
    features = []

    # 1. text_length
    features.append(len(text))

    # 2. has_media
    features.append(1.0 if request.content.has_media else 0.0)

    # 3. num_hashtags
    features.append(len(request.content.hashtags))

    # 4. num_mentions
    features.append(len(request.content.mentions))

    # 5. num_urls - count URLs in text
    url_pattern = r'https?://\S+'
    num_urls = len(re.findall(url_pattern, text))
    features.append(num_urls)

    # 6. log_followers
    log_followers = np.log1p(request.author.follower_count)
    features.append(log_followers)

    # 7. log_following
    log_following = np.log1p(request.author.following_count)
    features.append(log_following)

    # 8. follower_following_ratio
    if request.author.following_count > 0:
        following = request.author.following_count
    else:
        # Estimate following_count based on verified status
        # Verified accounts typically follow fewer people relative to followers
        if request.author.verified:
            following = max(1, int(request.author.follower_count * 0.01))  # 1% of followers
        else:
            following = max(1, int(request.author.follower_count * 0.5))  # 50% of followers

    ratio = request.author.follower_count / following if following > 0 else 1.0
    features.append(min(ratio, 100))  # Cap at 100 to avoid extreme values

    # 9. log_author_tweets (estimate from account age if not available)
    # Assume ~1 tweet per day on average as fallback
    estimated_tweets = max(request.author.account_age_days, 1)
    features.append(np.log1p(estimated_tweets))

    # 10. is_verified
    features.append(1.0 if request.author.verified else 0.0)

    # 11. account_age_days
    features.append(request.author.account_age_days)

    # 12. hour_sin
    created = request.created_at
    features.append(np.sin(2 * np.pi * created.hour / 24))

    # 13. hour_cos
    features.append(np.cos(2 * np.pi * created.hour / 24))

    # 14. day_of_week (0-6)
    features.append(created.weekday())

    # 15. is_weekend
    features.append(1.0 if created.weekday() >= 5 else 0.0)

    # 16. text_has_question
    features.append(1.0 if '?' in text else 0.0)

    # 17. text_has_exclamation
    features.append(1.0 if '!' in text else 0.0)

    # 18. text_has_numbers
    features.append(1.0 if re.search(r'\d', text) else 0.0)

    # 19. avg_word_length
    words = text.split()
    if words:
        avg_word_len = sum(len(w) for w in words) / len(words)
    else:
        avg_word_len = 0.0
    features.append(avg_word_len)

    # 20. num_words
    features.append(len(words))

    return np.array(features).reshape(1, -1)


async def make_prediction(
    features: np.ndarray,
    include_uncertainty: bool,
) -> dict:
    """Make prediction using loaded models (ensemble or single).

    In ensemble mode, predictions from all loaded models are combined:
    - LightGBM: Uses tabular features directly
    - Temporal: Uses simulated temporal sequence (for demo, extrapolates from features)
    - GNN: Uses simulated graph structure (for demo, creates simple graph from features)

    Final prediction is weighted average with model disagreement as uncertainty.
    """
    predictions = {}
    model_scores = []

    # Get prediction from each loaded model
    for model_name, model in state.models.items():
        try:
            if model_name == "lightgbm":
                # LightGBM uses tabular features directly
                pred = model.predict(features)
                score = float(pred[0]) if hasattr(pred, "__len__") else float(pred)
                predictions["lightgbm"] = score
                model_scores.append(score)

            elif model_name == "temporal":
                # Temporal model needs sequence data - create from features
                import torch
                # Create a simple sequence: repeat features over time with decay
                seq_length = 24
                input_dim = model.config.input_dim if hasattr(model, 'config') else 16

                # Build temporal sequence from tabular features
                seq = np.zeros((1, seq_length, input_dim))
                for t in range(seq_length):
                    # Simulate engagement growth over time
                    time_factor = (t + 1) / seq_length
                    seq[0, t, :min(features.shape[1], input_dim)] = features[0, :min(features.shape[1], input_dim)] * time_factor

                with torch.no_grad():
                    seq_tensor = torch.tensor(seq, dtype=torch.float32)
                    pred, _ = model(seq_tensor)
                    score = float(pred.squeeze().item())
                    predictions["temporal"] = max(0, score)  # Ensure non-negative
                    model_scores.append(predictions["temporal"])

            elif model_name == "gnn":
                # GNN needs graph data - create simple graph from features
                import torch

                input_dim = model.config.input_dim if hasattr(model, 'config') else 64
                n_nodes = 10  # Simulate small social graph

                # Create node features from tabular features
                x = np.zeros((n_nodes, input_dim))
                # Center node has the content features
                x[0, :min(features.shape[1], input_dim)] = features[0, :min(features.shape[1], input_dim)]
                # Other nodes are potential sharers with random features
                x[1:, :] = np.random.randn(n_nodes - 1, input_dim) * 0.1

                # Create edges (star graph - center connected to all)
                src = np.zeros(n_nodes - 1, dtype=np.int64)
                dst = np.arange(1, n_nodes, dtype=np.int64)
                edge_index = np.stack([
                    np.concatenate([src, dst]),
                    np.concatenate([dst, src])
                ])

                # Convert to tensors
                x_tensor = torch.tensor(x, dtype=torch.float32)
                edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
                batch_tensor = torch.zeros(n_nodes, dtype=torch.long)

                with torch.no_grad():
                    # GNN forward expects separate arguments: x, edge_index, edge_weight, batch
                    pred, _ = model(x_tensor, edge_index_tensor, edge_weight=None, batch=batch_tensor)
                    score = float(pred.squeeze().item())
                    predictions["gnn"] = max(0, score)  # Ensure non-negative
                    model_scores.append(predictions["gnn"])

        except Exception as e:
            logger.warning(f"Failed to get prediction from {model_name}: {e}")
            continue

    if not model_scores:
        raise RuntimeError("All models failed to produce predictions")

    # Ensemble: weighted average (equal weights for now)
    # Bug fix: Ensure ensemble score is non-negative
    ensemble_score = max(0.0, float(np.mean(model_scores)))

    # Compute percentile and viral probability using helper functions
    percentile = _compute_percentile(ensemble_score)
    viral_prob = _compute_viral_probability(ensemble_score)

    # Use model disagreement as a proxy for uncertainty
    if len(model_scores) > 1:
        model_std = np.std(model_scores)
        # Epistemic uncertainty from model disagreement
        epistemic = model_std
        # Aleatoric uncertainty estimate (fixed baseline)
        aleatoric = ensemble_score * 0.1  # 10% of prediction
        total = np.sqrt(epistemic ** 2 + aleatoric ** 2)

        result = {
            "score": float(ensemble_score),
            "viral_prob": viral_prob,
            "percentile": percentile,
            "model_predictions": predictions,
            "models_used": list(predictions.keys()),
        }

        if include_uncertainty:
            result["uncertainty"] = {
                "epistemic": float(epistemic),
                "aleatoric": float(aleatoric),
                "total": float(total),
                # Bug fix: Clamp lower bound to non-negative
                "lower": max(0.0, float(ensemble_score - 1.96 * total)),
                "upper": float(ensemble_score + 1.96 * total),
            }

        return result

    else:
        # Single model mode
        score = max(0.0, float(model_scores[0]))  # Ensure non-negative
        result = {
            "score": float(score),
            "viral_prob": _compute_viral_probability(score),
            "percentile": _compute_percentile(score),
            "models_used": list(predictions.keys()),
            "model_predictions": predictions,  # Include individual model predictions
        }

        if include_uncertainty and hasattr(state.model, "predict_with_uncertainty"):
            mean, epistemic, aleatoric = state.model.predict_with_uncertainty(features)
            total = np.sqrt(epistemic ** 2 + aleatoric ** 2)
            mean_val = float(mean[0]) if hasattr(mean, "__len__") else float(mean)
            total_val = float(total[0]) if hasattr(total, "__len__") else float(total)
            result["uncertainty"] = {
                "epistemic": float(epistemic[0]) if hasattr(epistemic, "__len__") else float(epistemic),
                "aleatoric": float(aleatoric[0]) if hasattr(aleatoric, "__len__") else float(aleatoric),
                "total": total_val,
                # Bug fix: Clamp lower bound to non-negative
                "lower": max(0.0, mean_val - 1.96 * total_val),
                "upper": mean_val + 1.96 * total_val,
            }

        return result


def main():
    """Run the API server."""
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    workers = int(os.getenv("API_WORKERS", "4"))

    uvicorn.run(
        "inference.api:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
