"""
Evaluation Page - Comprehensive model evaluation metrics.

Uses:
- evaluation/ranking_metrics.py
- evaluation/calibration_metrics.py
- evaluation/early_window_eval.py
- evaluation/delayed_label_eval.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import evaluation modules
from evaluation.ranking_metrics import compute_ranking_metrics, RankingResult
from evaluation.calibration_metrics import (
    compute_calibration_metrics, reliability_diagram_data, CalibrationResult
)
from evaluation.early_window_eval import (
    EarlyWindowEvaluator, WindowResult, EarlyWindowReport
)
from evaluation.delayed_label_eval import (
    DelayedLabelEvaluator, PendingPrediction, DelayedEvalResult
)


def render():
    """Render the evaluation page."""
    st.title("📈 Model Evaluation")
    st.markdown("### Comprehensive ranking, calibration, and temporal evaluation")

    tabs = st.tabs([
        "🏆 Ranking Metrics",
        "🎯 Calibration",
        "⏰ Early Window",
        "⏳ Delayed Labels"
    ])

    with tabs[0]:
        render_ranking_tab()

    with tabs[1]:
        render_calibration_tab()

    with tabs[2]:
        render_early_window_tab()

    with tabs[3]:
        render_delayed_labels_tab()


def render_ranking_tab():
    """Render ranking metrics evaluation."""
    st.markdown("## 🏆 Ranking Metrics")
    st.markdown("""
    Evaluate how well the model ranks content by predicted virality.
    Includes NDCG, MAP, MRR, Precision@K, and Lift metrics.
    """)

    # Generate sample predictions
    st.markdown("### 📊 Generate Predictions")

    col1, col2, col3 = st.columns(3)

    with col1:
        n_samples = st.slider("Number of Samples", 100, 2000, 500)
    with col2:
        model_quality = st.slider("Model Quality", 0.0, 1.0, 0.7,
                                   help="Higher = better correlation with true values")
    with col3:
        viral_percentile = st.slider("Viral Threshold (percentile)", 80, 99, 90)

    if st.button("📊 Compute Ranking Metrics"):
        # Generate synthetic predictions
        np.random.seed(42)

        # True engagement (log-normal distribution)
        y_true = np.random.lognormal(4, 1.5, n_samples)

        # Predictions = true values + noise (based on model quality)
        noise_scale = (1 - model_quality) * np.std(y_true)
        y_pred = y_true * model_quality + np.random.randn(n_samples) * noise_scale
        y_pred = np.maximum(y_pred, 0)

        # Compute metrics
        result = compute_ranking_metrics(y_true, y_pred, viral_percentile)

        # Display metrics
        st.markdown("### 📈 Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("NDCG@10", f"{result.ndcg_10:.4f}")
            st.metric("NDCG@50", f"{result.ndcg_50:.4f}")

        with col2:
            st.metric("MAP", f"{result.map_score:.4f}")
            st.metric("MRR", f"{result.mrr:.4f}")

        with col3:
            st.metric("Precision@10", f"{result.precision_at_10:.4f}")
            st.metric("Precision@50", f"{result.precision_at_50:.4f}")

        with col4:
            st.metric("Recall@50", f"{result.recall_at_50:.4f}")
            st.metric("Lift@10", f"{result.lift_at_10:.2f}x")

        # Visualization
        st.markdown("### 📊 Metrics Visualization")

        col1, col2 = st.columns(2)

        with col1:
            # NDCG comparison
            ndcg_values = [result.ndcg_10, result.ndcg_50, result.ndcg_100]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=["NDCG@10", "NDCG@50", "NDCG@100"],
                y=ndcg_values,
                marker_color=['#667eea', '#764ba2', '#f093fb'],
                text=[f"{v:.3f}" for v in ndcg_values],
                textposition='auto'
            ))
            fig.update_layout(
                title="NDCG at Different Cutoffs",
                template="plotly_white",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Predicted vs Actual (top predictions)
            top_k = 50
            top_pred_idx = np.argsort(y_pred)[::-1][:top_k]

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=y_pred[top_pred_idx],
                y=y_true[top_pred_idx],
                mode='markers',
                marker=dict(
                    size=8,
                    color=np.arange(top_k),
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Rank")
                ),
                text=[f"Rank {i+1}" for i in range(top_k)]
            ))
            fig.add_trace(go.Scatter(
                x=[0, max(y_pred[top_pred_idx])],
                y=[0, max(y_pred[top_pred_idx])],
                mode='lines',
                line=dict(dash='dash', color='gray'),
                name='Perfect Prediction'
            ))
            fig.update_layout(
                title="Top 50 Predictions vs Actual",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                template="plotly_white",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)


def render_calibration_tab():
    """Render calibration metrics evaluation."""
    st.markdown("## 🎯 Calibration Metrics")
    st.markdown("""
    Evaluate how well predicted probabilities match actual outcomes.
    Essential for reliable uncertainty estimates.
    """)

    # Generate sample data
    col1, col2 = st.columns(2)

    with col1:
        n_samples = st.slider("Samples", 500, 5000, 1000, key="cal_samples")
    with col2:
        n_bins = st.slider("Calibration Bins", 5, 20, 10)

    if st.button("🎯 Compute Calibration"):
        np.random.seed(42)

        # Generate synthetic calibration data
        # True probabilities (uniform)
        true_probs = np.random.uniform(0, 1, n_samples)

        # Binary outcomes based on true probs
        y_true = (np.random.uniform(0, 1, n_samples) < true_probs).astype(float)

        # Predicted probabilities (slightly miscalibrated)
        miscalibration = 0.1
        y_pred = np.clip(true_probs + np.random.randn(n_samples) * miscalibration, 0.01, 0.99)

        # Uncertainty estimates
        y_std = np.abs(np.random.randn(n_samples) * 0.1) + 0.05

        # Compute metrics
        result = compute_calibration_metrics(y_true, y_pred, y_std, n_bins)

        # Display metrics
        st.markdown("### 📈 Calibration Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("ECE", f"{result.ece:.4f}",
                     help="Expected Calibration Error (lower is better)")
        with col2:
            st.metric("MCE", f"{result.mce:.4f}",
                     help="Maximum Calibration Error")
        with col3:
            st.metric("Brier Score", f"{result.brier_score:.4f}",
                     help="Mean squared error of predictions")
        with col4:
            st.metric("Coverage (90%)", f"{result.coverage_90:.1%}",
                     help="Proportion within 90% confidence interval")

        # Reliability diagram
        st.markdown("### 📊 Reliability Diagram")

        diagram_data = reliability_diagram_data(y_true, y_pred, y_std, n_bins)

        fig = go.Figure()

        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Perfect Calibration'
        ))

        # Actual calibration
        bin_edges = diagram_data["bin_edges"]
        bin_centers = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in range(len(bin_edges)-1)]
        accuracies = diagram_data["accuracies"]
        counts = diagram_data["counts"]

        fig.add_trace(go.Bar(
            x=bin_centers,
            y=accuracies,
            width=0.08,
            name='Actual Accuracy',
            marker_color='#667eea',
            opacity=0.7
        ))

        fig.update_layout(
            title="Reliability Diagram",
            xaxis_title="Predicted Probability",
            yaxis_title="Actual Accuracy",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        # Confidence distribution
        st.markdown("### 📊 Prediction Confidence Distribution")

        fig = px.histogram(
            x=y_pred,
            nbins=30,
            title="Distribution of Predicted Probabilities",
            labels={"x": "Predicted Probability", "y": "Count"},
            color_discrete_sequence=['#667eea']
        )
        fig.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)


def render_early_window_tab():
    """Render early window evaluation."""
    st.markdown("## ⏰ Early Window Evaluation")
    st.markdown("""
    Evaluate how early the model can predict virality accurately.
    Tests predictions at different time windows after content creation.
    """)

    # Configuration
    st.markdown("### ⚙️ Configuration")

    col1, col2 = st.columns(2)

    with col1:
        windows = st.multiselect(
            "Evaluation Windows (minutes)",
            options=[5, 15, 30, 60, 120, 360, 720, 1440],
            default=[5, 15, 30, 60, 120, 360]
        )
    with col2:
        n_samples = st.number_input("Number of Samples", 100, 2000, 500)

    if st.button("⏰ Evaluate Early Windows"):
        np.random.seed(42)

        # Initialize evaluator
        evaluator = EarlyWindowEvaluator(
            prediction_windows_minutes=windows,
            viral_threshold_percentile=90
        )

        # Simulate predictions at different windows
        results = []

        for window in windows:
            # Earlier = less accurate (simulated)
            accuracy_factor = 1 - np.exp(-window / 60)

            # Generate predictions for this window
            y_true = np.random.lognormal(4, 1.5, n_samples)
            noise = (1 - accuracy_factor) * np.std(y_true)
            y_pred = y_true * accuracy_factor + np.random.randn(n_samples) * noise
            y_pred = np.maximum(y_pred, 0)

            # Compute metrics
            ranking = compute_ranking_metrics(y_true, y_pred, 90)

            results.append({
                "Window (min)": window,
                "NDCG@10": ranking.ndcg_10,
                "Precision@10": ranking.precision_at_10,
                "Lift@10": ranking.lift_at_10,
                "MAP": ranking.map_score
            })

        # Display results
        st.markdown("### 📈 Results by Window")

        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        # Visualization
        col1, col2 = st.columns(2)

        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["Window (min)"],
                y=df["NDCG@10"],
                mode='lines+markers',
                name='NDCG@10',
                line=dict(color='#667eea', width=2),
                marker=dict(size=10)
            ))
            fig.add_trace(go.Scatter(
                x=df["Window (min)"],
                y=df["Precision@10"],
                mode='lines+markers',
                name='Precision@10',
                line=dict(color='#764ba2', width=2),
                marker=dict(size=10)
            ))
            fig.update_layout(
                title="Metrics by Prediction Window",
                xaxis_title="Minutes After Post",
                yaxis_title="Score",
                template="plotly_white",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                df,
                x="Window (min)",
                y="Lift@10",
                color="Lift@10",
                color_continuous_scale="Viridis",
                title="Lift@10 by Window"
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Key insights
        st.markdown("### 💡 Key Insights")

        best_window = df.loc[df["NDCG@10"].idxmax()]
        early_window = df.iloc[0]

        col1, col2 = st.columns(2)

        with col1:
            st.info(f"""
            **Best Performance Window:** {best_window['Window (min)']} minutes
            - NDCG@10: {best_window['NDCG@10']:.3f}
            - Lift: {best_window['Lift@10']:.2f}x
            """)

        with col2:
            st.info(f"""
            **Earliest Window ({early_window['Window (min)']} min):**
            - NDCG@10: {early_window['NDCG@10']:.3f}
            - Still achieves {early_window['Lift@10']:.2f}x lift
            """)


def render_delayed_labels_tab():
    """Render delayed labels evaluation."""
    st.markdown("## ⏳ Delayed Label Evaluation")
    st.markdown("""
    Handle production scenarios where true engagement labels arrive with delay.
    Track predictions until labels become available.
    """)

    # Initialize evaluator
    if 'delayed_evaluator' not in st.session_state:
        st.session_state.delayed_evaluator = DelayedLabelEvaluator(
            target_windows_hours=[1, 6, 24, 48],
            max_pending_age_hours=72
        )

    evaluator = st.session_state.delayed_evaluator

    # Simulate predictions and labels
    col1, col2 = st.columns(2)

    with col1:
        n_predictions = st.number_input("New Predictions", 10, 100, 20)

        if st.button("📤 Register Predictions"):
            now = datetime.now(timezone.utc)

            for i in range(n_predictions):
                content_id = f"content_{np.random.randint(10000, 99999)}"
                prediction = np.random.lognormal(4, 1.5)

                evaluator.register_prediction(
                    content_id=content_id,
                    prediction=prediction,
                    timestamp=now - timedelta(hours=np.random.uniform(0, 48))
                )

            st.success(f"✅ Registered {n_predictions} predictions")

    with col2:
        n_labels = st.number_input("Labels to Receive", 5, 50, 10)

        if st.button("📥 Receive Labels"):
            # Simulate receiving labels for some content
            pending = list(evaluator._pending.keys())[:n_labels]

            for content_id in pending:
                true_value = np.random.lognormal(4, 1.5)
                evaluator.receive_label(content_id, true_value)

            st.success(f"✅ Received {len(pending)} labels")

    # Display status
    st.markdown("### 📊 Evaluator Status")

    stats = evaluator.get_stats()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Pending", stats.get("pending_count", 0))
    with col2:
        st.metric("Evaluated", stats.get("evaluated_count", 0))
    with col3:
        st.metric("Avg Delay (hrs)", f"{stats.get('avg_delay_hours', 0):.1f}")
    with col4:
        st.metric("Coverage", f"{stats.get('coverage', 0):.1%}")

    # Evaluate
    if st.button("📈 Evaluate"):
        result = evaluator.evaluate()

        if result and result.n_samples > 0:
            st.markdown("### 📈 Evaluation Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("MAE", f"{result.mae:.2f}")
            with col2:
                st.metric("RMSE", f"{result.rmse:.2f}")
            with col3:
                st.metric("Samples", result.n_samples)

        else:
            st.warning("Not enough data to evaluate. Add more predictions and labels.")

    # Cleanup
    st.markdown("---")

    if st.button("🧹 Prune Old Pending"):
        removed = evaluator.prune_old_pending()
        st.info(f"Removed {removed} old pending predictions")
