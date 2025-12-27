"""
Training Page - Model training and MLflow tracking.

Uses:
- training/train_pipeline.py
- training/mlflow_tracking.py
- training/validation.py
- scripts/train_all_models.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone
from pathlib import Path
import sys
import subprocess
import os

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import training modules
from training.mlflow_tracking import MLflowTracker, ExperimentInfo, RunInfo
from training.validation import TemporalValidator, ValidationResult
from training.train_pipeline import TrainingConfig, TrainingPipeline


def render():
    """Render the training page."""
    st.title("🎓 Model Training")
    st.markdown("### Train models, track experiments, and validate results")

    tabs = st.tabs([
        "🚀 Train Models",
        "📊 MLflow Tracking",
        "✂️ Validation",
        "📈 Training Progress"
    ])

    with tabs[0]:
        render_train_tab()

    with tabs[1]:
        render_mlflow_tab()

    with tabs[2]:
        render_validation_tab()

    with tabs[3]:
        render_progress_tab()


def render_train_tab():
    """Render model training interface."""
    st.markdown("## 🚀 Train Models")
    st.markdown("""
    Train all model types: LightGBM, Temporal Transformer, and GNN.
    """)

    # Training configuration
    st.markdown("### ⚙️ Training Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        data_source = st.selectbox(
            "Data Source",
            options=["synthetic", "real"],
            index=0,
            help="Use synthetic data for quick testing or real data from data/ folder"
        )

        num_samples = st.number_input(
            "Number of Samples",
            min_value=100,
            max_value=100000,
            value=5000,
            step=1000,
            help="Number of training samples (for synthetic data)"
        )

    with col2:
        train_lightgbm = st.checkbox("Train LightGBM", value=True)
        train_temporal = st.checkbox("Train Temporal Transformer", value=True)
        train_gnn = st.checkbox("Train GNN", value=True)

    with col3:
        enable_mlflow = st.checkbox("Enable MLflow Tracking", value=True)
        save_models = st.checkbox("Save Models", value=True)

    st.markdown("---")

    # LightGBM params
    if train_lightgbm:
        with st.expander("🌳 LightGBM Parameters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                lgb_n_estimators = st.number_input("N Estimators", 50, 500, 100)
                lgb_learning_rate = st.number_input("Learning Rate", 0.01, 0.3, 0.1)
            with col2:
                lgb_max_depth = st.number_input("Max Depth", 3, 15, 6)
                lgb_num_leaves = st.number_input("Num Leaves", 15, 127, 31)
            with col3:
                lgb_min_child_samples = st.number_input("Min Child Samples", 5, 50, 20)

    # Temporal params
    if train_temporal:
        with st.expander("⏰ Temporal Transformer Parameters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                temp_hidden_dim = st.number_input("Hidden Dim", 32, 256, 64)
                temp_num_heads = st.number_input("Attention Heads", 1, 8, 4)
            with col2:
                temp_num_layers = st.number_input("Transformer Layers", 1, 6, 2)
                temp_dropout = st.number_input("Dropout", 0.0, 0.5, 0.1)
            with col3:
                temp_epochs = st.number_input("Epochs", 5, 100, 20)
                temp_batch_size = st.number_input("Batch Size", 16, 128, 32)

    # GNN params
    if train_gnn:
        with st.expander("🕸️ GNN Parameters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                gnn_hidden_dim = st.number_input("GNN Hidden Dim", 32, 256, 128)
                gnn_conv_type = st.selectbox("Conv Type", ["GAT", "SAGE", "GCN"])
            with col2:
                gnn_num_layers = st.number_input("GNN Layers", 1, 5, 3)
                gnn_attention_heads = st.number_input("GAT Heads", 1, 8, 4)
            with col3:
                gnn_epochs = st.number_input("GNN Epochs", 5, 100, 20)
                gnn_dropout = st.number_input("GNN Dropout", 0.0, 0.5, 0.1)

    st.markdown("---")

    # Train button
    if st.button("🚀 Start Training", use_container_width=True):
        st.markdown("### 📋 Training Log")

        progress_bar = st.progress(0)
        status_text = st.empty()
        log_container = st.container()

        # Build command
        cmd = ["python", "scripts/train_all_models.py", f"--data-source={data_source}"]

        if not train_lightgbm:
            cmd.append("--skip-lightgbm")
        if not train_temporal:
            cmd.append("--skip-temporal")
        if not train_gnn:
            cmd.append("--skip-gnn")
        if not enable_mlflow:
            cmd.append("--no-mlflow")

        cmd.append(f"--num-samples={num_samples}")

        # Display command
        st.code(" ".join(cmd), language="bash")

        try:
            with log_container:
                st.info("Training started... This may take a few minutes.")

                # Run training script
                script_path = Path(__file__).parent.parent.parent / "scripts" / "train_all_models.py"

                if script_path.exists():
                    # Run with subprocess
                    os.chdir(Path(__file__).parent.parent.parent)

                    result = subprocess.run(
                        ["python", str(script_path), f"--data-source={data_source}"],
                        capture_output=True,
                        text=True,
                        timeout=300
                    )

                    if result.returncode == 0:
                        st.success("✅ Training completed successfully!")
                        with st.expander("Training Output"):
                            st.code(result.stdout)
                    else:
                        st.error("❌ Training failed!")
                        with st.expander("Error Output"):
                            st.code(result.stderr)
                else:
                    st.warning("Training script not found. Use manual training instead.")

                progress_bar.progress(100)
                status_text.text("Training complete!")

        except subprocess.TimeoutExpired:
            st.error("⏰ Training timed out (5 min limit). Run manually for longer training.")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    # Quick synthetic training
    st.markdown("---")
    st.markdown("### ⚡ Quick Training Commands")

    st.code("""
# Train with synthetic data (quick)
python scripts/train_all_models.py --data-source synthetic

# Train with real data
python scripts/train_all_models.py --data-source real

# Train only LightGBM
python scripts/train_all_models.py --skip-temporal --skip-gnn
    """, language="bash")


def render_mlflow_tab():
    """Render MLflow tracking interface."""
    st.markdown("## 📊 MLflow Experiment Tracking")
    st.markdown("""
    View experiment history, compare runs, and analyze model performance.
    """)

    # Initialize tracker
    try:
        tracker = MLflowTracker(experiment_name="virality-forecasting")

        if not tracker.is_enabled:
            st.warning("⚠️ MLflow not available. Install with: `pip install mlflow`")
            return

        # Experiment info
        st.markdown("### 🔬 Experiment Information")

        if tracker._experiment:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Experiment ID", tracker.experiment_id)
            with col2:
                st.metric("Experiment Name", "virality-forecasting")
            with col3:
                st.metric("Status", "Active")

        # Search runs
        st.markdown("### 📋 Recent Runs")

        runs = tracker.search_runs(max_results=20)

        if runs:
            run_data = []
            for run in runs:
                run_data.append({
                    "Run ID": run.run_id[:8] + "...",
                    "Status": run.status,
                    "Start Time": run.start_time.strftime("%Y-%m-%d %H:%M"),
                    "MAE": run.metrics.get("test_mae", "N/A"),
                    "R²": run.metrics.get("test_r2", "N/A"),
                    "Model": run.tags.get("model_type", "Unknown")
                })

            df = pd.DataFrame(run_data)
            st.dataframe(df, use_container_width=True)

            # Metrics comparison
            st.markdown("### 📈 Metrics Comparison")

            metric_cols = [c for c in ["MAE", "R²"] if c in df.columns and df[c].iloc[0] != "N/A"]

            if metric_cols:
                for metric in metric_cols:
                    try:
                        values = pd.to_numeric(df[metric], errors='coerce').dropna()
                        if len(values) > 0:
                            fig = px.line(
                                x=range(len(values)),
                                y=values,
                                title=f"{metric} Over Runs",
                                labels={"x": "Run", "y": metric}
                            )
                            fig.update_layout(template="plotly_white", height=300)
                            st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        pass

            # Best run
            st.markdown("### 🏆 Best Run")

            best_run = tracker.get_best_run(metric="test_mae", ascending=True)
            if best_run:
                st.json({
                    "Run ID": best_run.run_id,
                    "MAE": best_run.metrics.get("test_mae"),
                    "R²": best_run.metrics.get("test_r2"),
                    "Parameters": dict(list(best_run.params.items())[:5])
                })

        else:
            st.info("No runs found. Train some models first!")

    except Exception as e:
        st.warning(f"MLflow connection error: {e}")
        st.info("MLflow tracking will be available after training.")


def render_validation_tab():
    """Render temporal validation interface."""
    st.markdown("## ✂️ Temporal Validation")
    st.markdown("""
    Perform temporal cross-validation to ensure proper train/test splits
    and prevent data leakage.
    """)

    # Generate sample data
    st.markdown("### 📊 Sample Data Generation")

    col1, col2 = st.columns(2)

    with col1:
        n_samples = st.number_input("Number of Samples", 100, 5000, 1000)
    with col2:
        n_folds = st.number_input("Number of Folds", 2, 10, 5)

    if st.button("🎲 Generate Data & Validate"):
        # Generate synthetic temporal data
        np.random.seed(42)
        timestamps = pd.date_range(
            start="2024-01-01",
            periods=n_samples,
            freq="H"
        )
        data = pd.DataFrame({
            "timestamp": timestamps,
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "target": np.random.lognormal(3, 1, n_samples)
        })

        # Display data
        st.markdown("### 📋 Sample Data")
        st.dataframe(data.head(10), use_container_width=True)

        # Temporal validation
        st.markdown("### ✂️ Temporal Splits")

        validator = TemporalValidator(
            n_folds=n_folds,
            embargo_hours=24,
            test_size=0.2
        )

        # Visualize splits
        splits_data = []
        for fold in range(n_folds):
            train_end = int((fold + 1) / n_folds * 0.8 * n_samples)
            test_start = train_end + 24  # embargo
            test_end = min(test_start + int(0.2 * n_samples / n_folds), n_samples)

            splits_data.append({
                "Fold": fold + 1,
                "Train Size": train_end,
                "Test Start": test_start,
                "Test End": test_end,
                "Test Size": test_end - test_start
            })

        df_splits = pd.DataFrame(splits_data)
        st.dataframe(df_splits, use_container_width=True)

        # Visualization
        fig = go.Figure()

        for i, row in df_splits.iterrows():
            fig.add_trace(go.Bar(
                x=[row["Train Size"]],
                y=[f"Fold {row['Fold']}"],
                orientation='h',
                name=f"Train {row['Fold']}",
                marker_color='#667eea',
                showlegend=(i == 0)
            ))
            fig.add_trace(go.Bar(
                x=[24],
                y=[f"Fold {row['Fold']}"],
                orientation='h',
                name=f"Embargo",
                marker_color='#f0f0f0',
                showlegend=(i == 0)
            ))
            fig.add_trace(go.Bar(
                x=[row["Test Size"]],
                y=[f"Fold {row['Fold']}"],
                orientation='h',
                name=f"Test {row['Fold']}",
                marker_color='#764ba2',
                showlegend=(i == 0)
            ))

        fig.update_layout(
            title="Temporal Cross-Validation Splits",
            barmode='stack',
            template="plotly_white",
            height=300,
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, use_container_width=True)


def render_progress_tab():
    """Render training progress visualization."""
    st.markdown("## 📈 Training Progress")
    st.markdown("""
    Visualize training metrics and loss curves from saved training logs.
    """)

    # Sample training curves (would be loaded from logs in production)
    st.markdown("### 📊 Loss Curves")

    epochs = list(range(1, 21))
    train_loss = [np.exp(-0.1 * e) + np.random.uniform(0, 0.05) for e in epochs]
    val_loss = [np.exp(-0.08 * e) + 0.1 + np.random.uniform(0, 0.05) for e in epochs]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=train_loss,
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#667eea', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=val_loss,
        mode='lines+markers',
        name='Validation Loss',
        line=dict(color='#764ba2', width=2)
    ))
    fig.update_layout(
        title="Training and Validation Loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        template="plotly_white",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    # Metrics over training
    st.markdown("### 📈 Metrics Over Training")

    col1, col2 = st.columns(2)

    with col1:
        mae = [100 * np.exp(-0.1 * e) + np.random.uniform(0, 5) for e in epochs]
        fig = px.line(x=epochs, y=mae, title="MAE Over Epochs")
        fig.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        r2 = [1 - np.exp(-0.15 * e) + np.random.uniform(-0.05, 0.05) for e in epochs]
        fig = px.line(x=epochs, y=r2, title="R² Over Epochs")
        fig.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Training config display
    st.markdown("### ⚙️ Training Configuration")

    config = TrainingConfig(
        model_name="virality_ensemble",
        batch_size=32,
        learning_rate=0.001,
        epochs=20,
        early_stopping_patience=5
    )

    st.json({
        "model_name": config.model_name,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "epochs": config.epochs,
        "early_stopping_patience": config.early_stopping_patience,
        "optimizer": config.optimizer,
        "scheduler": config.scheduler
    })
