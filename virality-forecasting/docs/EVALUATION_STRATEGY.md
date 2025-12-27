# Evaluation Strategy

This document outlines the comprehensive evaluation strategy for the Virality Forecasting system.

## Evaluation Dimensions

### 1. Accuracy Metrics

**Regression Metrics**:
| Metric | Target | Description |
|--------|--------|-------------|
| RMSE | < 500 | Root mean squared error in engagement |
| MAE | < 200 | Mean absolute error |
| MAPE | < 50% | Mean absolute percentage error |
| R² | > 0.6 | Coefficient of determination |

**Classification Metrics** (viral vs non-viral):
| Metric | Target | Description |
|--------|--------|-------------|
| Precision@10 | > 0.7 | Precision in top 10 predictions |
| Recall@50 | > 0.5 | Recall of viral content in top 50 |
| AUC-ROC | > 0.85 | Area under ROC curve |
| F1 | > 0.6 | Harmonic mean of precision/recall |

### 2. Ranking Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| NDCG@10 | > 0.75 | Normalized DCG for top 10 |
| NDCG@50 | > 0.70 | Normalized DCG for top 50 |
| MAP | > 0.6 | Mean average precision |
| MRR | > 0.5 | Mean reciprocal rank |
| Lift@10 | > 5x | Lift vs random in top 10 |

### 3. Calibration Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| ECE | < 0.05 | Expected calibration error |
| MCE | < 0.15 | Maximum calibration error |
| 95% Coverage | 93-97% | Coverage of 95% CI |
| Sharpness | Low | Average uncertainty magnitude |

### 4. Operational Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| P50 Latency | < 20ms | Median inference time |
| P99 Latency | < 50ms | 99th percentile latency |
| Throughput | > 1000/s | Requests per second |
| Availability | > 99.9% | Uptime percentage |

## Evaluation Protocols

### Offline Evaluation

```python
# Temporal cross-validation
validator = TemporalValidator(
    n_splits=5,
    embargo_hours=24,
    min_train_samples=1000
)

results = cross_validate(
    model_factory=lambda: LightGBMViralityModel(),
    X=features,
    y=targets,
    timestamps=timestamps,
    validator=validator
)
```

### Online Evaluation

1. **Shadow Deployment**: Run new model alongside production
2. **A/B Testing**: 5% traffic to challenger model
3. **Delayed Label Collection**: Track predictions until labels arrive

### Early Window Analysis

| Prediction Time | Target Window | Expected RMSE |
|-----------------|---------------|---------------|
| 5 min | 1 hour | 150 |
| 5 min | 24 hours | 600 |
| 15 min | 1 hour | 100 |
| 15 min | 24 hours | 450 |
| 1 hour | 24 hours | 300 |

## Baseline Comparisons

### Model Hierarchy
1. **Naive**: Predict mean engagement
2. **Author-based**: Predict author's average
3. **LightGBM**: Feature-based baseline
4. **Temporal Transformer**: Sequence model
5. **GNN**: Graph-aware model
6. **Ensemble**: Combined models

### Expected Relative Performance

| Model | Relative RMSE | Relative Lift@10 |
|-------|--------------|------------------|
| Naive | 1.0x | 1.0x |
| Author-based | 0.85x | 1.5x |
| LightGBM | 0.70x | 3.0x |
| Transformer | 0.65x | 4.0x |
| GNN | 0.60x | 5.0x |
| Ensemble | 0.55x | 6.0x |

## Data Splits

```
|<------ Training (70%) ------>|<- Embargo ->|<- Val (15%) ->|<- Test (15%) ->|
```

- **Embargo**: 24 hours between splits
- **Validation**: Hyperparameter tuning
- **Test**: Final evaluation (held-out)

## Continuous Evaluation

### Daily Metrics
- Prediction accuracy on yesterday's content
- Drift detection results
- Confidence calibration

### Weekly Metrics
- Ranking metrics on weekly top content
- Model comparison dashboard
- Feature importance stability

### Monthly Review
- Full offline evaluation
- Retraining decision
- Model architecture review

## Reporting

### Automated Reports
- Daily: Slack summary
- Weekly: Dashboard update
- Monthly: PDF report

### Key Visualizations
1. Reliability diagram
2. Lift curve
3. Prediction vs actual scatter
4. Latency histogram
5. Drift timeline

## Success Criteria

**Model Launch**:
- [ ] NDCG@10 > 0.75 on test set
- [ ] 95% coverage within 93-97%
- [ ] P99 latency < 50ms
- [ ] Zero critical bugs

**Ongoing Operation**:
- [ ] No drift alerts for 7 days
- [ ] Calibration maintained
- [ ] SLA compliance > 99.9%
