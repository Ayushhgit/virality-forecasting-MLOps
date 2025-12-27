# Failure Modes & Mitigations

This document catalogs known failure modes and their mitigations.

## 1. Cold Start Problem

**Description**: New content has no engagement history for prediction.

**Detection**:
- Content age < 5 minutes
- Zero engagement features

**Mitigation**:
- Fall back to author-based and content-based features
- Use historical author performance as prior
- Route to baseline model (LightGBM)

**Implementation**:
```python
def cold_start_rule(features, metadata):
    if metadata.get("content_age_minutes", float("inf")) < 5:
        return RoutingDecision(models=["lightgbm"], weights=[1.0])
```

## 2. Confidence Collapse

**Description**: Model outputs near-identical predictions with minimal variance.

**Detection**:
- Uncertainty variance < 0.01
- Prediction entropy drops

**Mitigation**:
- Alert operations team
- Fall back to ensemble of simpler models
- Retrain with dropout regularization

**Monitoring**:
```python
if confidence_monitor.check_status().collapse_detected:
    alert_manager.send_alert(create_confidence_alert(...))
```

## 3. Feature Drift

**Description**: Input feature distributions shift from training.

**Detection**:
- PSI > 0.2
- KL divergence > 0.1

**Mitigation**:
- Increase monitoring granularity
- Trigger automated retraining
- Expand reference window

**Response**:
1. Alert: Investigate feature drift
2. Escalate: If >3 features drifting
3. Retrain: If performance degrades

## 4. Viral Cascade Overload

**Description**: Viral content generates excessive engagement events.

**Detection**:
- Engagement velocity > 1000/minute
- Feature store write latency spikes

**Mitigation**:
- Rate limiting per content item
- Sampling for very high-volume content
- Async feature updates

## 5. Platform API Rate Limits

**Description**: Hitting rate limits on Reddit/Twitter APIs.

**Detection**:
- HTTP 429 responses
- Increased collection latency

**Mitigation**:
- Exponential backoff with jitter
- Distributed collection across credentials
- Graceful degradation to cached data

## 6. Model Staleness

**Description**: Model performance degrades over time without retraining.

**Detection**:
- Increasing prediction error over 7+ days
- Calibration metrics degrading

**Mitigation**:
- Scheduled retraining (weekly)
- Triggered retraining on drift
- Champion/challenger deployment

## 7. Delayed Label Issues

**Description**: Labels arrive too late or never for some content.

**Detection**:
- Pending prediction queue growing
- Label coverage dropping

**Mitigation**:
- Imputation for missing labels
- Censored data modeling
- Time-bounded evaluation windows

## 8. Uncertainty Miscalibration

**Description**: Predicted uncertainties don't match actual error distribution.

**Detection**:
- 95% coverage != 95%
- Reliability diagram shows gaps

**Mitigation**:
- Post-hoc calibration (temperature scaling)
- Isotonic regression calibration
- Recalibrate on recent data

## 9. Graph Explosion

**Description**: Social graph grows too large for memory.

**Detection**:
- Graph node count > threshold
- Memory pressure alerts

**Mitigation**:
- Prune low-weight edges
- Time-based edge expiration
- Subgraph sampling for inference

## 10. Latency SLA Breach

**Description**: Prediction latency exceeds 50ms P99.

**Detection**:
- Prometheus latency metrics
- SLA compliance monitoring

**Mitigation**:
- Scale up replicas
- Enable request caching
- Simplify model (less MC samples)

## Response Playbook

| Severity | Response Time | Actions |
|----------|--------------|---------|
| INFO | 24 hours | Log, review in standup |
| WARNING | 4 hours | Investigate, prepare mitigation |
| CRITICAL | 15 minutes | On-call response, escalate |

## Automated Responses

```yaml
# Example: Automated scaling on latency
- trigger: latency_p99 > 100ms for 5min
  action: scale_up_replicas
  params:
    increment: 2
    max: 20

# Example: Automated retraining on drift
- trigger: psi > 0.25 for 3 features
  action: trigger_retraining
  params:
    priority: high
```
