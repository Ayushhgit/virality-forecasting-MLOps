# System Architecture

## Overview

The Virality Forecasting System is designed as a modular, production-ready ML pipeline for predicting content virality on social media platforms.

## Components

### 1. Ingestion Layer

**Purpose**: Collect and normalize data from multiple social platforms.

```
ingestion/
├── collectors/
│   ├── reddit_collector.py    # Reddit API integration
│   ├── twitter_collector.py   # Twitter/X API v2
│   └── synthetic_stream.py    # Test data generation
├── schemas/
│   └── event_schema.py        # Canonical event types
└── stream_simulator.py        # Kafka-like testing infrastructure
```

**Key Design Decisions**:
- Async HTTP for high throughput
- Platform-agnostic event schema
- Privacy-preserving user ID hashing

### 2. Feature Engineering

**Purpose**: Transform raw events into ML-ready features.

```
features/
├── online/                    # Real-time computation
│   ├── engagement_velocity.py # Multi-window velocity
│   ├── sentiment_volatility.py # Comment sentiment tracking
│   └── time_normalization.py  # Temporal adjustments
├── offline/                   # Batch computation
│   ├── historical_baselines.py # Cohort statistics
│   └── leakage_checks.py      # Data leakage prevention
└── feature_store.py           # Unified storage interface
```

**Key Design Decisions**:
- Separate online/offline paths
- Point-in-time feature retrieval
- Automated leakage detection

### 3. Graph Layer

**Purpose**: Model social network structure and influence.

```
graph/
├── build_graph.py      # Graph construction
├── influence_scores.py # PageRank, HITS
├── gnn_model.py        # Graph Attention Networks
└── decay_functions.py  # Temporal edge weighting
```

**Key Design Decisions**:
- Multiple graph types (user-user, user-content)
- Temporal decay for edge weights
- Heterogeneous node support

### 4. Models

**Purpose**: Multiple model architectures for different scenarios.

```
models/
├── baselines/
│   └── lightgbm_model.py      # Tabular baseline
├── temporal/
│   └── temporal_transformer.py # Sequence modeling
├── uncertainty/
│   ├── mc_dropout.py          # Epistemic uncertainty
│   └── calibration.py         # Probability calibration
└── model_router.py            # Ensemble routing
```

**Key Design Decisions**:
- Model-agnostic uncertainty
- Dynamic model routing
- Calibrated predictions

### 5. Training

**Purpose**: Reproducible model training with tracking.

```
training/
├── train_pipeline.py    # Unified training loop
├── validation.py        # Temporal cross-validation
└── mlflow_tracking.py   # Experiment management
```

**Key Design Decisions**:
- Temporal validation splits
- MLflow integration
- Early stopping with checkpointing

### 6. Inference

**Purpose**: Low-latency prediction serving.

```
inference/
├── api.py          # FastAPI endpoints
├── schemas.py      # Request/response models
└── latency_tests.py # Performance testing
```

**Key Design Decisions**:
- Async request handling
- Batch prediction support
- P99 latency < 50ms target

### 7. Monitoring

**Purpose**: Detect and alert on production issues.

```
monitoring/
├── drift_detection.py      # Feature/prediction drift
├── confidence_collapse.py  # Uncertainty monitoring
└── alerting.py             # Multi-channel alerts
```

## Data Flow

```
[Social APIs] → [Collectors] → [Kafka/Stream]
                     ↓
              [Feature Store] ← [Offline Features]
                     ↓
              [Model Ensemble]
                     ↓
              [Prediction API] → [Clients]
                     ↓
              [Monitoring] → [Alerts]
```

## Scalability

- **Horizontal**: K8s HPA based on CPU/memory
- **Vertical**: GPU support for transformer/GNN
- **Storage**: Redis feature store, S3 artifacts
- **Compute**: Batch training on GPU clusters
