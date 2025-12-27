"""
Data Quality Page - Leakage detection and data validation.

Uses:
- features/offline/leakage_checks.py
- training/validation.py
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

# Import quality modules
from features.offline.leakage_checks import (
    LeakageChecker, LeakageReport, create_temporal_split
)
from training.validation import TemporalValidator, ValidationResult


def render():
    """Render the data quality page."""
    st.title("🛡️ Data Quality")
    st.markdown("### Leakage detection, data validation, and quality checks")

    tabs = st.tabs([
        "🔍 Leakage Detection",
        "✂️ Temporal Splits",
        "📊 Data Validation",
        "📋 Quality Report"
    ])

    with tabs[0]:
        render_leakage_tab()

    with tabs[1]:
        render_splits_tab()

    with tabs[2]:
        render_validation_tab()

    with tabs[3]:
        render_report_tab()


def render_leakage_tab():
    """Render leakage detection interface."""
    st.markdown("## 🔍 Data Leakage Detection")
    st.markdown("""
    Detect and prevent data leakage in ML pipelines:
    - **Temporal Leakage**: Using future information in features
    - **Train-Test Contamination**: Overlap between splits
    - **Feature-Target Correlation**: Suspiciously high correlations
    - **Target Encoding Leakage**: Encoding that leaks labels
    """)

    # Generate sample data
    st.markdown("### 📊 Generate Sample Dataset")

    col1, col2 = st.columns(2)

    with col1:
        n_samples = st.number_input("Samples", 500, 10000, 2000)
    with col2:
        inject_leakage = st.checkbox("Inject Leakage (for demo)", value=True)

    if st.button("🔍 Run Leakage Audit"):
        np.random.seed(42)

        # Generate timestamps
        timestamps = pd.date_range(
            start="2024-01-01",
            periods=n_samples,
            freq="H"
        )

        # Generate features and target
        target = np.random.lognormal(4, 1.5, n_samples)

        features = pd.DataFrame({
            "timestamp": timestamps,
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "feature_3": np.random.randn(n_samples),
            "target": target
        })

        # Inject leakage if requested
        if inject_leakage:
            # Feature correlated with target (leakage)
            features["leaky_feature"] = target * 0.9 + np.random.randn(n_samples) * 0.1

            # Future feature (temporal leakage)
            features["future_feature"] = np.roll(target, -10)  # Uses future values

        # Initialize checker
        checker = LeakageChecker(
            timestamp_column="timestamp",
            target_column="target",
            max_correlation=0.9,
            min_embargo_hours=24
        )

        # Run audit
        with st.spinner("Running leakage audit..."):
            report = checker.full_audit(features, target)

        # Display results
        st.markdown("### 📈 Audit Results")

        # Summary
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            status = "🔴 Issues Found" if report.has_leakage else "🟢 Clean"
            st.metric("Status", status)
        with col2:
            st.metric("Checks Performed", report.checks_performed)
        with col3:
            st.metric("Issues Found", len(report.issues))
        with col4:
            st.metric("Warnings", len(report.warnings))

        # Issues
        if report.issues:
            st.markdown("### ⚠️ Issues Detected")

            for issue in report.issues:
                st.error(f"""
                **{issue['type']}**

                {issue['description']}

                **Recommendation:** {issue.get('recommendation', 'Review and fix')}
                """)

        # Warnings
        if report.warnings:
            st.markdown("### ⚡ Warnings")

            for warning in report.warnings:
                st.warning(f"""
                **{warning['type']}**

                {warning['description']}
                """)

        # Feature correlations
        st.markdown("### 📊 Feature-Target Correlations")

        correlations = []
        feature_cols = [c for c in features.columns if c not in ["timestamp", "target"]]

        for col in feature_cols:
            corr = np.corrcoef(features[col].values, target)[0, 1]
            correlations.append({
                "Feature": col,
                "Correlation": corr,
                "Suspicious": "⚠️" if abs(corr) > 0.9 else "✅"
            })

        df_corr = pd.DataFrame(correlations).sort_values("Correlation", key=abs, ascending=False)
        st.dataframe(df_corr, use_container_width=True)

        # Visualization
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df_corr["Feature"],
            y=df_corr["Correlation"].abs(),
            marker_color=['#dc3545' if s == "⚠️" else '#28a745' for s in df_corr["Suspicious"]],
            text=[f"{c:.3f}" for c in df_corr["Correlation"]],
            textposition='auto'
        ))
        fig.add_hline(y=0.9, line_dash="dash", line_color="red",
                      annotation_text="Leakage Threshold")
        fig.update_layout(
            title="Feature-Target Correlation (Absolute)",
            xaxis_title="Feature",
            yaxis_title="|Correlation|",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


def render_splits_tab():
    """Render temporal splits interface."""
    st.markdown("## ✂️ Temporal Train/Test Splits")
    st.markdown("""
    Create proper temporal splits with embargo periods to prevent leakage.
    """)

    # Configuration
    col1, col2, col3 = st.columns(3)

    with col1:
        n_samples = st.number_input("Total Samples", 1000, 20000, 5000, key="split_samples")
    with col2:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2)
    with col3:
        embargo_hours = st.number_input("Embargo Hours", 1, 168, 24)

    if st.button("✂️ Create Splits"):
        np.random.seed(42)

        # Generate data
        timestamps = pd.date_range(
            start="2024-01-01",
            periods=n_samples,
            freq="H"
        )

        df = pd.DataFrame({
            "timestamp": timestamps,
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "target": np.random.lognormal(4, 1, n_samples)
        })

        # Create split
        train, val, test = create_temporal_split(
            df,
            timestamp_column="timestamp",
            val_size=0.1,
            test_size=test_size,
            embargo_hours=embargo_hours
        )

        # Display results
        st.markdown("### 📊 Split Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Train Size", len(train))
            st.markdown(f"**Range:** {train['timestamp'].min().strftime('%Y-%m-%d')} to {train['timestamp'].max().strftime('%Y-%m-%d')}")

        with col2:
            st.metric("Validation Size", len(val))
            st.markdown(f"**Range:** {val['timestamp'].min().strftime('%Y-%m-%d')} to {val['timestamp'].max().strftime('%Y-%m-%d')}")

        with col3:
            st.metric("Test Size", len(test))
            st.markdown(f"**Range:** {test['timestamp'].min().strftime('%Y-%m-%d')} to {test['timestamp'].max().strftime('%Y-%m-%d')}")

        # Visualization
        st.markdown("### 📈 Split Visualization")

        fig = go.Figure()

        # Train
        fig.add_trace(go.Scatter(
            x=train['timestamp'],
            y=[1] * len(train),
            mode='markers',
            name='Train',
            marker=dict(color='#667eea', size=3)
        ))

        # Validation
        fig.add_trace(go.Scatter(
            x=val['timestamp'],
            y=[1] * len(val),
            mode='markers',
            name='Validation',
            marker=dict(color='#764ba2', size=3)
        ))

        # Test
        fig.add_trace(go.Scatter(
            x=test['timestamp'],
            y=[1] * len(test),
            mode='markers',
            name='Test',
            marker=dict(color='#28a745', size=3)
        ))

        fig.update_layout(
            title="Temporal Split Distribution",
            xaxis_title="Time",
            yaxis_visible=False,
            template="plotly_white",
            height=250
        )
        st.plotly_chart(fig, use_container_width=True)

        # Target distribution comparison
        st.markdown("### 📊 Target Distribution by Split")

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=train['target'], name='Train', opacity=0.7))
        fig.add_trace(go.Histogram(x=val['target'], name='Validation', opacity=0.7))
        fig.add_trace(go.Histogram(x=test['target'], name='Test', opacity=0.7))
        fig.update_layout(
            barmode='overlay',
            title="Target Distribution Comparison",
            template="plotly_white",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)


def render_validation_tab():
    """Render data validation interface."""
    st.markdown("## 📊 Data Validation")
    st.markdown("""
    Validate data quality and consistency.
    """)

    # Upload or generate data
    st.markdown("### 📁 Data Source")

    data_source = st.radio("Select Data Source", ["Generate Sample", "Upload CSV"])

    if data_source == "Generate Sample":
        n_samples = st.slider("Samples", 100, 2000, 500)

        np.random.seed(42)
        df = pd.DataFrame({
            "feature_1": np.random.randn(n_samples),
            "feature_2": np.random.randn(n_samples),
            "feature_3": np.random.uniform(0, 1, n_samples),
            "category": np.random.choice(["A", "B", "C"], n_samples),
            "target": np.random.lognormal(4, 1, n_samples)
        })

        # Inject some issues
        df.loc[np.random.choice(n_samples, 10), "feature_1"] = np.nan
        df.loc[np.random.choice(n_samples, 5), "feature_2"] = np.inf

    else:
        uploaded_file = st.file_uploader("Upload CSV", type="csv")
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
        else:
            st.info("Please upload a CSV file.")
            return

    if 'df' in dir() and df is not None:
        st.markdown("### 📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("### 🔍 Validation Results")

        # Missing values
        st.markdown("#### Missing Values")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)

        missing_df = pd.DataFrame({
            "Column": missing.index,
            "Missing Count": missing.values,
            "Missing %": missing_pct.values,
            "Status": ["⚠️" if v > 0 else "✅" for v in missing.values]
        })
        st.dataframe(missing_df, use_container_width=True)

        # Infinite values
        st.markdown("#### Infinite Values")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_counts = {}
        for col in numeric_cols:
            inf_count = np.isinf(df[col]).sum()
            inf_counts[col] = inf_count

        inf_df = pd.DataFrame({
            "Column": list(inf_counts.keys()),
            "Infinite Count": list(inf_counts.values()),
            "Status": ["⚠️" if v > 0 else "✅" for v in inf_counts.values()]
        })
        st.dataframe(inf_df, use_container_width=True)

        # Basic statistics
        st.markdown("#### Basic Statistics")
        st.dataframe(df.describe(), use_container_width=True)

        # Data types
        st.markdown("#### Data Types")
        dtypes_df = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.values.astype(str),
            "Non-Null Count": df.count().values
        })
        st.dataframe(dtypes_df, use_container_width=True)


def render_report_tab():
    """Render quality report interface."""
    st.markdown("## 📋 Quality Report")
    st.markdown("""
    Generate comprehensive data quality report.
    """)

    # Report configuration
    st.markdown("### ⚙️ Report Configuration")

    col1, col2 = st.columns(2)

    with col1:
        include_stats = st.checkbox("Include Statistics", True)
        include_correlations = st.checkbox("Include Correlations", True)
    with col2:
        include_distributions = st.checkbox("Include Distributions", True)
        include_recommendations = st.checkbox("Include Recommendations", True)

    if st.button("📋 Generate Report"):
        st.markdown("---")

        # Generate sample data for report
        np.random.seed(42)
        n = 1000

        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="H"),
            "feature_1": np.random.randn(n),
            "feature_2": np.random.randn(n) * 2 + 1,
            "feature_3": np.random.lognormal(0, 0.5, n),
            "target": np.random.lognormal(4, 1, n)
        })

        # Report header
        st.markdown("# 📊 Data Quality Report")
        st.markdown(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        st.markdown(f"**Samples:** {len(df):,}")
        st.markdown(f"**Features:** {len(df.columns) - 1}")

        # Executive summary
        st.markdown("## 📌 Executive Summary")

        issues = []
        warnings = []

        # Check for issues
        if df.isnull().sum().sum() > 0:
            issues.append("Missing values detected")
        if (df.select_dtypes(include=[np.number]).apply(np.isinf).sum().sum() > 0):
            issues.append("Infinite values detected")

        if len(issues) == 0:
            st.success("✅ No critical issues detected!")
        else:
            for issue in issues:
                st.error(f"⚠️ {issue}")

        if include_stats:
            st.markdown("## 📈 Statistics")
            st.dataframe(df.describe(), use_container_width=True)

        if include_correlations:
            st.markdown("## 🔗 Correlations")

            numeric_df = df.select_dtypes(include=[np.number])
            corr_matrix = numeric_df.corr()

            fig = px.imshow(
                corr_matrix,
                title="Feature Correlation Matrix",
                color_continuous_scale="RdBu",
                zmin=-1, zmax=1
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

        if include_distributions:
            st.markdown("## 📊 Distributions")

            numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
            cols = st.columns(2)

            for i, col in enumerate(numeric_cols):
                with cols[i % 2]:
                    fig = px.histogram(df, x=col, title=f"Distribution: {col}")
                    fig.update_layout(template="plotly_white", height=250)
                    st.plotly_chart(fig, use_container_width=True)

        if include_recommendations:
            st.markdown("## 💡 Recommendations")

            recommendations = [
                "✅ Use temporal train/test splits to prevent leakage",
                "✅ Add embargo period between train and test sets",
                "✅ Monitor feature drift in production",
                "✅ Validate input data before prediction",
                "✅ Log all predictions for delayed evaluation"
            ]

            for rec in recommendations:
                st.markdown(rec)

        # Export option
        st.markdown("---")
        st.markdown("### 📥 Export Report")

        if st.button("📥 Download as HTML"):
            st.info("Report download functionality would be implemented here.")
