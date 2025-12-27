"""
Monitoring Page - Production monitoring, drift detection, and alerting.

Uses:
- monitoring/drift_detection.py
- monitoring/confidence_collapse.py
- monitoring/alerting.py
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

# Import monitoring modules
from monitoring.drift_detection import DriftDetector, DriftResult, DriftReport
from monitoring.confidence_collapse import ConfidenceMonitor, ConfidenceStatus
from monitoring.alerting import (
    AlertManager, Alert, AlertSeverity,
    create_drift_alert, create_confidence_alert
)


def render():
    """Render the monitoring page."""
    st.title("🔍 Production Monitoring")
    st.markdown("### Real-time drift detection, confidence monitoring, and alerting")

    tabs = st.tabs([
        "📊 Drift Detection",
        "🎯 Confidence Monitor",
        "🚨 Alert Management",
        "📈 Metrics Dashboard"
    ])

    with tabs[0]:
        render_drift_tab()

    with tabs[1]:
        render_confidence_tab()

    with tabs[2]:
        render_alerts_tab()

    with tabs[3]:
        render_metrics_tab()


def render_drift_tab():
    """Render drift detection interface."""
    st.markdown("## 📊 Feature Drift Detection")
    st.markdown("""
    Detect distribution drift between training and production data
    using PSI (Population Stability Index) and KL divergence.
    """)

    # Initialize detector
    if 'drift_detector' not in st.session_state:
        st.session_state.drift_detector = DriftDetector(
            psi_threshold=0.1,
            kl_threshold=0.1,
            n_bins=10
        )

    detector = st.session_state.drift_detector

    # Configuration
    col1, col2 = st.columns(2)

    with col1:
        n_reference = st.number_input("Reference Samples", 1000, 10000, 5000)
    with col2:
        n_current = st.number_input("Current Samples", 100, 5000, 1000)

    # Feature selection
    features = ["follower_count", "engagement_rate", "text_length",
                "hour_of_day", "sentiment_score", "velocity_5m"]
    selected_features = st.multiselect(
        "Features to Monitor",
        features,
        default=features[:4]
    )

    drift_amount = st.slider(
        "Simulate Drift Amount",
        0.0, 1.0, 0.2,
        help="Higher = more drift from reference distribution"
    )

    if st.button("🔍 Detect Drift"):
        np.random.seed(42)

        # Generate reference data
        reference_data = {}
        for feat in selected_features:
            reference_data[feat] = np.random.randn(n_reference)

        # Set reference
        detector.set_reference(reference_data)

        # Generate current data with drift
        current_data = {}
        for feat in selected_features:
            # Add drift
            drift = np.random.randn(n_current) + drift_amount * 2
            current_data[feat] = drift

        # Detect drift
        report = detector.detect_drift(current_data)

        # Display results
        st.markdown("### 📈 Drift Detection Results")

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Features Analyzed",
                len(report.results)
            )
        with col2:
            drifted = sum(1 for r in report.results if r.is_drifted)
            st.metric(
                "Features with Drift",
                drifted,
                delta="⚠️" if drifted > 0 else "✅"
            )
        with col3:
            st.metric(
                "Max PSI",
                f"{max(r.psi for r in report.results):.4f}"
            )
        with col4:
            st.metric(
                "Overall Status",
                "🔴 DRIFT" if report.overall_drift_detected else "🟢 OK"
            )

        # Detailed results
        st.markdown("### 📋 Feature-Level Results")

        results_data = []
        for result in report.results:
            results_data.append({
                "Feature": result.feature_name,
                "PSI": result.psi,
                "KL Divergence": result.kl_divergence,
                "Has Drift": "⚠️ Yes" if result.is_drifted else "✅ No",
                "Status": "ALERT" if result.is_drifted else "OK"
            })

        df = pd.DataFrame(results_data)
        st.dataframe(df, use_container_width=True)

        # Visualization
        st.markdown("### 📊 PSI by Feature")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[r["Feature"] for r in results_data],
            y=[r["PSI"] for r in results_data],
            marker_color=['#dc3545' if r["Has Drift"] == "⚠️ Yes" else '#28a745' for r in results_data],
            text=[f"{r['PSI']:.3f}" for r in results_data],
            textposition='auto'
        ))
        fig.add_hline(y=0.1, line_dash="dash", line_color="red",
                      annotation_text="Drift Threshold")
        fig.update_layout(
            title="Population Stability Index by Feature",
            xaxis_title="Feature",
            yaxis_title="PSI",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        # Distribution comparison
        st.markdown("### 📈 Distribution Comparison")

        for feat in selected_features[:2]:  # Show first 2
            col1, col2 = st.columns(2)

            with col1:
                fig = px.histogram(
                    x=reference_data[feat],
                    nbins=30,
                    title=f"{feat} - Reference",
                    color_discrete_sequence=['#667eea']
                )
                fig.update_layout(template="plotly_white", height=250)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.histogram(
                    x=current_data[feat],
                    nbins=30,
                    title=f"{feat} - Current",
                    color_discrete_sequence=['#764ba2']
                )
                fig.update_layout(template="plotly_white", height=250)
                st.plotly_chart(fig, use_container_width=True)


def render_confidence_tab():
    """Render confidence monitoring interface."""
    st.markdown("## 🎯 Confidence Monitoring")
    st.markdown("""
    Monitor model prediction confidence and detect anomalies
    like confidence collapse or over-confidence.
    """)

    # Initialize monitor
    if 'confidence_monitor' not in st.session_state:
        st.session_state.confidence_monitor = ConfidenceMonitor(
            collapse_threshold=0.1,
            min_variance=0.01,
            window_size=100
        )

    monitor = st.session_state.confidence_monitor

    # Simulate predictions
    col1, col2 = st.columns(2)

    with col1:
        n_predictions = st.number_input("Predictions to Add", 10, 500, 100)
    with col2:
        anomaly_type = st.selectbox(
            "Simulate Anomaly",
            ["None", "Confidence Collapse", "Over-Confidence", "High Uncertainty"]
        )

    if st.button("📊 Add Predictions"):
        np.random.seed(42)

        for i in range(n_predictions):
            # Base prediction
            prediction = np.random.lognormal(4, 1)

            # Uncertainty based on anomaly type
            if anomaly_type == "None":
                uncertainty = np.abs(np.random.randn() * 0.1) + 0.1
            elif anomaly_type == "Confidence Collapse":
                uncertainty = np.abs(np.random.randn() * 0.1) + 0.05  # Very low
            elif anomaly_type == "Over-Confidence":
                uncertainty = np.abs(np.random.randn() * 0.02) + 0.01  # Extremely low
            else:  # High Uncertainty
                uncertainty = np.abs(np.random.randn() * 0.3) + 0.4  # High

            monitor.add_observation(prediction, uncertainty)

        st.success(f"✅ Added {n_predictions} predictions")

    # Check status
    st.markdown("### 📊 Current Status")

    status = monitor.check_status()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        status_color = "🟢" if status.is_healthy else "🔴"
        status_text = "Healthy" if status.is_healthy else "Alert"
        st.metric("Health Status", f"{status_color} {status_text}")

    with col2:
        st.metric("Mean Uncertainty", f"{status.avg_uncertainty:.4f}")

    with col3:
        st.metric("Uncertainty Variance", f"{status.uncertainty_variance:.4f}")

    with col4:
        st.metric("Entropy", f"{status.entropy:.4f}")

    # Detailed status
    if not status.is_healthy:
        st.error(f"""
        **⚠️ Alert: Confidence Issue Detected**

        {status.message}
        """)

    # Historical uncertainty plot
    st.markdown("### 📈 Uncertainty History")

    if hasattr(monitor, '_uncertainties') and monitor._uncertainties:
        df = pd.DataFrame({
            "Prediction": list(monitor._predictions),
            "Uncertainty": list(monitor._uncertainties)
        })

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=df["Uncertainty"],
            mode='lines',
            name='Uncertainty',
            line=dict(color='#667eea', width=1)
        ))
        fig.add_hline(y=0.5, line_dash="dash", line_color="red",
                      annotation_text="High Threshold")
        fig.add_hline(y=0.1, line_dash="dash", line_color="orange",
                      annotation_text="Low Threshold")
        fig.update_layout(
            title="Prediction Uncertainty Over Time",
            xaxis_title="Observation",
            yaxis_title="Uncertainty",
            template="plotly_white",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    # Reset button
    if st.button("🔄 Reset Monitor"):
        st.session_state.confidence_monitor = ConfidenceMonitor()
        st.rerun()


def render_alerts_tab():
    """Render alert management interface."""
    st.markdown("## 🚨 Alert Management")
    st.markdown("""
    Manage production alerts for drift, confidence issues, and other anomalies.
    """)

    # Initialize alert manager
    if 'alert_manager' not in st.session_state:
        st.session_state.alert_manager = AlertManager()

    manager = st.session_state.alert_manager

    # Create alerts
    st.markdown("### ➕ Create Alert")

    col1, col2, col3 = st.columns(3)

    with col1:
        alert_type = st.selectbox(
            "Alert Type",
            ["Drift", "Confidence", "Custom"]
        )
    with col2:
        severity = st.selectbox(
            "Severity",
            ["INFO", "WARNING", "CRITICAL"]
        )
    with col3:
        feature_name = st.text_input("Feature/Component", "engagement_rate")

    if st.button("🚨 Create Alert"):
        if alert_type == "Drift":
            alert = create_drift_alert(feature_name, psi=0.25, threshold=0.1)
        elif alert_type == "Confidence":
            alert = create_confidence_alert(
                "collapse_detected",
                {"mean_uncertainty": 0.02, "trend": -0.5}
            )
        else:
            alert = Alert(
                id=f"custom_{datetime.now(timezone.utc):%Y%m%d%H%M%S}",
                title=f"Custom Alert: {feature_name}",
                message="Custom alert created from dashboard",
                severity=AlertSeverity[severity],
                source="dashboard"
            )

        manager.send_alert(alert)
        st.success(f"✅ Alert created: {alert.id}")

    # Display active alerts
    st.markdown("### 🔔 Active Alerts")

    active_alerts = manager.get_active_alerts()

    if active_alerts:
        for alert in active_alerts:
            severity_color = {
                AlertSeverity.INFO: "🔵",
                AlertSeverity.WARNING: "🟡",
                AlertSeverity.CRITICAL: "🔴"
            }.get(alert.severity, "⚪")

            with st.expander(f"{severity_color} {alert.title} - {alert.timestamp.strftime('%H:%M:%S')}"):
                st.markdown(f"**ID:** {alert.id}")
                st.markdown(f"**Message:** {alert.message}")
                st.markdown(f"**Source:** {alert.source}")
                st.markdown(f"**Severity:** {alert.severity.value}")

                if st.button(f"✅ Resolve", key=f"resolve_{alert.id}"):
                    manager.resolve_alert(alert.id)
                    st.rerun()
    else:
        st.success("🎉 No active alerts!")

    # Alert history
    st.markdown("### 📜 Alert History")

    history = manager.get_alert_history(limit=20)

    if history:
        history_data = []
        for alert in history:
            history_data.append({
                "Time": alert.timestamp.strftime("%Y-%m-%d %H:%M"),
                "Title": alert.title,
                "Severity": alert.severity.value,
                "Resolved": "✅" if alert.resolved else "⏳",
                "Source": alert.source
            })

        st.dataframe(pd.DataFrame(history_data), use_container_width=True)
    else:
        st.info("No alert history.")


def render_metrics_tab():
    """Render metrics dashboard."""
    st.markdown("## 📈 Metrics Dashboard")
    st.markdown("""
    Real-time production metrics and system health overview.
    """)

    # Simulated metrics
    np.random.seed(int(datetime.now().timestamp()) % 1000)

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Predictions/min",
            f"{np.random.randint(100, 500)}",
            delta=f"{np.random.randint(-20, 30)}"
        )
    with col2:
        st.metric(
            "Avg Latency (ms)",
            f"{np.random.randint(15, 50)}",
            delta=f"{np.random.randint(-5, 10)}"
        )
    with col3:
        st.metric(
            "Error Rate",
            f"{np.random.uniform(0, 0.5):.2f}%",
            delta=f"{np.random.uniform(-0.1, 0.1):.2f}%"
        )
    with col4:
        st.metric(
            "Model Confidence",
            f"{np.random.uniform(0.7, 0.95):.1%}",
            delta="Healthy"
        )

    st.markdown("---")

    # Time series metrics
    st.markdown("### 📊 Metrics Over Time")

    # Generate time series data
    times = pd.date_range(end=datetime.now(), periods=60, freq='1min')
    predictions = np.random.poisson(200, 60)
    latency = np.random.normal(30, 5, 60)
    errors = np.random.poisson(2, 60)

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times,
            y=predictions,
            mode='lines',
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.3)',
            line=dict(color='#667eea')
        ))
        fig.update_layout(
            title="Predictions per Minute",
            template="plotly_white",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times,
            y=latency,
            mode='lines',
            line=dict(color='#764ba2')
        ))
        fig.add_hline(y=50, line_dash="dash", line_color="red")
        fig.update_layout(
            title="Response Latency (ms)",
            template="plotly_white",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    # System health
    st.markdown("### 🖥️ System Health")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Model Status**")
        st.progress(0.95, text="LightGBM: Healthy")
        st.progress(0.90, text="Temporal: Healthy")
        st.progress(0.92, text="GNN: Healthy")

    with col2:
        st.markdown("**Resource Usage**")
        st.progress(0.45, text="CPU: 45%")
        st.progress(0.62, text="Memory: 62%")
        st.progress(0.30, text="GPU: 30%")

    with col3:
        st.markdown("**Data Pipeline**")
        st.progress(0.99, text="Ingestion: Active")
        st.progress(0.95, text="Feature Store: Healthy")
        st.progress(1.0, text="Model Server: Online")
