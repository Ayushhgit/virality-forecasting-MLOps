# Design Decisions

This document explains the key design decisions made in the Virality Forecasting system.

## 1. Temporal Validation

**Decision**: Use temporal splits with embargo periods instead of random splits.

**Rationale**:
- Random splits cause data leakage when future data informs past predictions
- Embargo periods prevent information from the prediction window leaking into features
- More realistic evaluation of production performance

**Implementation**:
- `TemporalValidator` in `training/validation.py`
- Configurable embargo (default 24 hours)
- Walk-forward validation for production simulation

## 2. Uncertainty Quantification

**Decision**: Implement both epistemic (MC Dropout) and aleatoric uncertainty.

**Rationale**:
- Epistemic uncertainty identifies areas needing more training data
- Aleatoric uncertainty captures inherent prediction difficulty
- Combined uncertainty enables better decision-making

**Implementation**:
- MC Dropout wrapper for any PyTorch model
- Temperature scaling for calibration
- Confidence intervals in API responses

## 3. Feature Store Design

**Decision**: Separate online and offline feature computation with unified storage.

**Rationale**:
- Online features need sub-second latency
- Offline features can be complex aggregations
- Point-in-time retrieval prevents training leakage

**Implementation**:
- Redis backend for production
- In-memory backend for testing
- TTL-based expiration

## 4. Graph Neural Networks

**Decision**: Use Graph Attention Networks (GAT) for influence modeling.

**Rationale**:
- Attention mechanism learns edge importance
- Handles varying neighborhood sizes
- Interpretable through attention weights

**Alternatives Considered**:
- GCN: Simpler but less expressive
- GraphSAGE: Good for inductive learning but less flexible
- GAT chosen for balance of expressiveness and efficiency

## 5. Multi-Model Ensemble

**Decision**: Implement model routing based on content characteristics.

**Rationale**:
- Different models excel in different scenarios
- Cold-start content benefits from feature-based models
- Established content benefits from temporal/graph models

**Implementation**:
- `ModelRouter` with configurable routing rules
- Weighted ensemble predictions
- Dynamic weight adjustment

## 6. Delayed Label Evaluation

**Decision**: Track predictions and evaluate as labels arrive.

**Rationale**:
- True virality labels are only known after the prediction window
- Production evaluation must handle incomplete labels
- Enables continuous model performance monitoring

**Implementation**:
- `DelayedLabelEvaluator` tracks pending predictions
- Automatic label matching when data arrives
- Progressive metrics as coverage increases

## 7. Drift Detection

**Decision**: Monitor both feature and prediction distributions.

**Rationale**:
- Feature drift indicates changing input patterns
- Prediction drift indicates model behavior changes
- Early detection enables proactive intervention

**Metrics**:
- Population Stability Index (PSI)
- KL Divergence
- Statistical tests (Kolmogorov-Smirnov)

## 8. API Design

**Decision**: Async FastAPI with batch support.

**Rationale**:
- Async enables high concurrency
- Batching amortizes overhead
- Pydantic provides validation

**Performance Targets**:
- P99 latency < 50ms (single)
- P99 latency < 200ms (batch)
- Throughput > 1000 req/s per instance

## 9. Deployment

**Decision**: Kubernetes with horizontal pod autoscaling.

**Rationale**:
- Handles variable load patterns
- Rolling updates for zero-downtime
- Resource limits prevent runaway costs

**Configuration**:
- Min 3 replicas for availability
- Scale on CPU (70%) and memory (80%)
- Max 20 replicas

## 10. Monitoring Philosophy

**Decision**: Proactive alerting with multi-channel support.

**Rationale**:
- Different issues require different escalation
- INFO → log, WARNING → Slack, CRITICAL → PagerDuty
- Deduplication prevents alert fatigue

**Alert Types**:
- Feature drift
- Confidence collapse
- Latency SLA violations
- Error rate spikes
