# Virality Forecasting Dashboard

A comprehensive Streamlit dashboard that integrates ALL modules from the Virality Forecasting system.

## Features

### Pages

1. **Home** - System overview and module status
2. **Predictions** - Real-time virality predictions using all models
3. **Feature Analysis** - Engagement velocity, sentiment, temporal features
4. **Graph Analysis** - Social graph construction, influence scoring, GNN
5. **Model Training** - Train models with MLflow tracking
6. **Evaluation** - Ranking, calibration, early window evaluation
7. **Monitoring** - Drift detection, confidence monitoring, alerting
8. **Data Ingestion** - Stream simulation, synthetic data generation
9. **Data Quality** - Leakage detection, data validation

### Modules Used

| Category | Modules |
|----------|---------|
| Models | `lightgbm_model`, `temporal_transformer`, `gnn_model`, `model_router`, `mc_dropout` |
| Features | `feature_store`, `engagement_velocity`, `sentiment_volatility`, `time_normalization`, `historical_baselines` |
| Graph | `build_graph`, `influence_scores`, `decay_functions` |
| Evaluation | `ranking_metrics`, `calibration_metrics`, `early_window_eval`, `delayed_label_eval` |
| Monitoring | `drift_detection`, `confidence_collapse`, `alerting` |
| Ingestion | `stream_simulator`, `synthetic_stream`, `event_schema` |
| Training | `mlflow_tracking`, `train_pipeline`, `validation` |
| Quality | `leakage_checks` |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
cd virality-forecasting
streamlit run streamlit_app/app.py
```

## Usage

1. **Train Models First** (recommended):
   ```bash
   python scripts/train_all_models.py --data-source synthetic
   ```

2. **Launch Dashboard**:
   ```bash
   streamlit run streamlit_app/app.py
   ```

3. **Access at**: http://localhost:8501

## Dashboard Architecture

```
streamlit_app/
├── app.py                 # Main application entry
├── requirements.txt       # Dashboard dependencies
├── README.md              # This file
└── views/
    ├── __init__.py
    ├── predictions.py     # Prediction interface
    ├── features.py        # Feature analysis
    ├── graph_analysis.py  # Graph tools
    ├── training.py        # Model training
    ├── evaluation.py      # Evaluation metrics
    ├── monitoring.py      # Production monitoring
    ├── ingestion.py       # Data ingestion
    └── quality.py         # Data quality
```

## Screenshots

The dashboard provides:
- Interactive model predictions with uncertainty
- Real-time feature visualization
- Graph network visualization
- MLflow experiment tracking
- Drift detection alerts
- Comprehensive evaluation metrics
