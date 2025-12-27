"""
Feature Analysis Page - Explore all feature extraction capabilities.

Uses:
- features/feature_store.py
- features/online/engagement_velocity.py
- features/online/sentiment_volatility.py
- features/online/time_normalization.py
- features/offline/historical_baselines.py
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

# Import all feature modules
from features.feature_store import (
    FeatureStore, FeatureVector, InMemoryBackend,
    PointInTimeFeatureStore, FEATURE_GROUPS
)
from features.online.engagement_velocity import (
    EngagementVelocityComputer, VelocityFeatures
)
from features.online.time_normalization import (
    TimeNormalizer, TimeFeatures, ContentAgeTracker
)

# Try to import sentiment (may need transformers)
try:
    from features.online.sentiment_volatility import (
        SentimentVolatilityComputer, SentimentScore
    )
    HAS_SENTIMENT = True
except ImportError:
    HAS_SENTIMENT = False

from features.offline.historical_baselines import (
    HistoricalBaselineComputer, BaselineStats
)


def render():
    """Render the feature analysis page."""
    st.title("📊 Feature Analysis")
    st.markdown("### Explore engagement velocity, sentiment, temporal features, and more")

    tabs = st.tabs([
        "🚀 Engagement Velocity",
        "💭 Sentiment Analysis",
        "⏰ Temporal Features",
        "📚 Historical Baselines",
        "🗄️ Feature Store"
    ])

    with tabs[0]:
        render_velocity_tab()

    with tabs[1]:
        render_sentiment_tab()

    with tabs[2]:
        render_temporal_tab()

    with tabs[3]:
        render_baselines_tab()

    with tabs[4]:
        render_feature_store_tab()


def render_velocity_tab():
    """Render engagement velocity analysis."""
    st.markdown("## 🚀 Engagement Velocity Analysis")
    st.markdown("""
    Track engagement velocity across multiple time windows to detect viral content early.
    Features computed include counts, weighted sums, velocities, acceleration, and burst detection.
    """)

    # Initialize velocity computer
    if 'velocity_computer' not in st.session_state:
        st.session_state.velocity_computer = EngagementVelocityComputer(
            decay_half_life_minutes=30.0,
            burst_threshold_sigma=2.0,
            min_samples_for_stats=3
        )

    computer = st.session_state.velocity_computer

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Simulate Engagements")

        content_id = st.text_input("Content ID", value="content_123")

        num_events = st.slider("Number of Events", 1, 100, 20)

        time_span = st.selectbox(
            "Time Span",
            options=["5 minutes", "15 minutes", "1 hour", "6 hours"],
            index=1
        )

        time_spans = {"5 minutes": 5, "15 minutes": 15, "1 hour": 60, "6 hours": 360}
        span_minutes = time_spans[time_span]

        if st.button("🎲 Generate Events"):
            # Generate random engagement events
            now = datetime.now(timezone.utc)

            # Clear existing and add new
            computer.clear_content(content_id)

            event_times = []
            for i in range(num_events):
                # Random time within span
                offset_minutes = np.random.uniform(0, span_minutes)
                timestamp = now - timedelta(minutes=offset_minutes)
                weight = np.random.choice([1.0, 2.0, 3.0], p=[0.7, 0.2, 0.1])

                computer.add_engagement(content_id, timestamp, weight)
                event_times.append((timestamp, weight))

            st.session_state.event_times = event_times
            st.success(f"✅ Generated {num_events} engagement events")

    with col2:
        if 'event_times' in st.session_state:
            st.markdown("### 📊 Velocity Features")

            # Compute features
            features = computer.compute_features(content_id)

            # Display key metrics
            col_a, col_b, col_c, col_d = st.columns(4)

            with col_a:
                st.metric("5min Count", features.count_5m)
            with col_b:
                st.metric("Velocity (5m)", f"{features.velocity_5m:.3f}")
            with col_c:
                st.metric("Acceleration", f"{features.acceleration_5m_vs_15m:.2f}")
            with col_d:
                st.metric("Is Bursting", "🔥 Yes" if features.is_bursting else "No")

            # Velocity across windows chart
            windows = ['5m', '15m', '1h', '6h', '24h']
            velocities = [
                features.velocity_5m,
                features.velocity_15m,
                features.velocity_1h,
                features.velocity_6h,
                features.velocity_24h
            ]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=windows,
                y=velocities,
                marker_color=['#ff6b6b', '#ffa502', '#2ed573', '#1e90ff', '#7b68ee'],
                text=[f"{v:.3f}" for v in velocities],
                textposition='auto'
            ))
            fig.update_layout(
                title="Velocity Across Time Windows",
                xaxis_title="Time Window",
                yaxis_title="Engagements per Minute",
                template="plotly_white",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

            # Show all features
            with st.expander("📋 All Velocity Features"):
                feature_names = VelocityFeatures.feature_names()
                feature_values = features.to_array()
                df = pd.DataFrame({
                    "Feature": feature_names,
                    "Value": feature_values
                })
                st.dataframe(df, use_container_width=True)


def render_sentiment_tab():
    """Render sentiment volatility analysis."""
    st.markdown("## 💭 Sentiment Volatility Analysis")

    if not HAS_SENTIMENT:
        st.warning("⚠️ Sentiment analysis requires `transformers` library. Install with: `pip install transformers`")
        st.markdown("""
        When available, the Sentiment Volatility Computer provides:
        - **Sentiment Scores**: Positive, negative, neutral probabilities
        - **Volatility Tracking**: Sentiment variance over time
        - **Polarity Shift Detection**: Identify controversial content
        """)
        return

    st.markdown("""
    Analyze sentiment patterns and volatility to identify potentially controversial
    or polarizing content that may go viral.
    """)

    # Initialize sentiment computer (lightweight mode)
    if 'sentiment_computer' not in st.session_state:
        st.session_state.sentiment_computer = SentimentVolatilityComputer()

    computer = st.session_state.sentiment_computer

    # Text input
    text_samples = st.text_area(
        "Enter text samples (one per line)",
        value="""This product is absolutely amazing! Best purchase ever!
I'm so disappointed, total waste of money.
It's okay I guess, nothing special.
WOW! Mind-blown by the quality! 🔥
Terrible experience, avoid at all costs.""",
        height=150
    )

    if st.button("🔍 Analyze Sentiment"):
        lines = [l.strip() for l in text_samples.split("\n") if l.strip()]

        if lines:
            content_id = "demo_content"

            # Clear previous
            computer.clear_content(content_id)

            results = []
            for i, text in enumerate(lines):
                score = computer.add_text(
                    content_id, text,
                    timestamp=datetime.now(timezone.utc) - timedelta(minutes=len(lines)-i)
                )
                results.append({
                    "Text": text[:50] + "..." if len(text) > 50 else text,
                    "Positive": f"{score.positive:.2f}",
                    "Negative": f"{score.negative:.2f}",
                    "Neutral": f"{score.neutral:.2f}",
                    "Compound": f"{score.compound:.2f}"
                })

            # Display results
            st.markdown("### Sentiment Scores")
            st.dataframe(pd.DataFrame(results), use_container_width=True)

            # Compute volatility features
            features = computer.compute_features(content_id)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Sentiment Std", f"{features.sentiment_std:.3f}")
            with col2:
                st.metric("Polarity Shift", f"{features.polarity_shift:.3f}")
            with col3:
                st.metric("Controversy Score", f"{features.controversy_score:.3f}")


def render_temporal_tab():
    """Render temporal features analysis."""
    st.markdown("## ⏰ Temporal Features")
    st.markdown("""
    Analyze time-based patterns and content age effects on engagement.
    """)

    # Initialize time normalizer
    normalizer = TimeNormalizer()
    age_tracker = ContentAgeTracker()

    # Time input
    col1, col2 = st.columns(2)

    with col1:
        selected_date = st.date_input("Date", value=datetime.now())
        selected_hour = st.slider("Hour of Day", 0, 23, datetime.now().hour)

    with col2:
        selected_minute = st.slider("Minute", 0, 59, 0)
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        st.info(f"Day: {day_names[selected_date.weekday()]}")

    # Create timestamp
    timestamp = datetime(
        selected_date.year, selected_date.month, selected_date.day,
        selected_hour, selected_minute, tzinfo=timezone.utc
    )

    # Compute features
    features = normalizer.compute_features(timestamp)

    # Display features
    st.markdown("### 📊 Time Features")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Hour Sin", f"{features.hour_sin:.3f}")
        st.metric("Hour Cos", f"{features.hour_cos:.3f}")

    with col2:
        st.metric("Day of Week Sin", f"{features.day_of_week_sin:.3f}")
        st.metric("Day of Week Cos", f"{features.day_of_week_cos:.3f}")

    with col3:
        st.metric("Is Prime Time", "✅ Yes" if features.is_prime_time else "No")
        st.metric("Is Weekend", "✅ Yes" if features.is_weekend else "No")

    with col4:
        st.metric("Traffic Multiplier", f"{features.traffic_multiplier:.2f}x")
        st.metric("Exponential Decay", f"{features.exponential_decay:.3f}")

    # Traffic pattern visualization
    st.markdown("### 📈 Daily Traffic Pattern")

    hours = list(range(24))
    traffic = []
    for h in hours:
        ts = datetime(2024, 1, 15, h, 0, tzinfo=timezone.utc)  # Monday
        f = normalizer.compute_features(ts)
        traffic.append(f.traffic_multiplier)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours,
        y=traffic,
        mode='lines+markers',
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.3)',
        line=dict(color='#667eea', width=2),
        marker=dict(size=8)
    ))
    fig.add_vline(x=selected_hour, line_dash="dash", line_color="red",
                  annotation_text=f"Selected: {selected_hour}:00")
    fig.update_layout(
        title="Expected Engagement by Hour of Day",
        xaxis_title="Hour",
        yaxis_title="Traffic Factor",
        template="plotly_white",
        height=350
    )
    st.plotly_chart(fig, use_container_width=True)


def render_baselines_tab():
    """Render historical baselines analysis."""
    st.markdown("## 📚 Historical Baselines")
    st.markdown("""
    Compare content performance against historical baselines stratified by
    platform, topic, time-of-day, and author tier.
    """)

    # Initialize baseline computer
    if 'baseline_computer' not in st.session_state:
        computer = HistoricalBaselineComputer(lookback_days=30)

        # Add synthetic historical data
        np.random.seed(42)
        now = datetime.now(timezone.utc)

        for i in range(500):
            timestamp = now - timedelta(days=np.random.uniform(0, 30))
            platform = np.random.choice(["twitter", "reddit"])
            topic = np.random.choice(["tech", "sports", "entertainment", "politics"])
            engagement = np.random.lognormal(3, 1.5)
            content_id = f"content_{i}"
            author_id = f"author_{np.random.randint(1, 100)}"

            computer.add_observation(
                content_id=content_id,
                engagement=engagement,
                platform=platform,
                topic=topic,
                author_id=author_id,
                timestamp=timestamp
            )

        computer.compute_baselines()
        st.session_state.baseline_computer = computer

    computer = st.session_state.baseline_computer

    # Query baselines
    col1, col2 = st.columns(2)

    with col1:
        stratification = st.selectbox(
            "Stratification",
            ["overall", "platform", "topic"]
        )
    with col2:
        if stratification == "platform":
            key = st.selectbox("Platform", ["twitter", "reddit"])
        elif stratification == "topic":
            key = st.selectbox("Topic", ["tech", "sports", "entertainment", "politics"])
        else:
            key = None
            st.info("Overall baseline - no key needed")

    # Get baseline
    baseline = computer.get_baseline(stratification=stratification, key=key)

    if baseline:
        st.markdown("### 📊 Baseline Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Median", f"{baseline.median:.1f}")
        with col2:
            st.metric("Mean", f"{baseline.mean:.1f}")
        with col3:
            st.metric("P75", f"{baseline.p75:.1f}")
        with col4:
            st.metric("P90", f"{baseline.p90:.1f}")

        # Comparison chart
        st.markdown("### 📈 Percentile Distribution")

        percentiles = [baseline.p25, baseline.p50, baseline.p75, baseline.p90, baseline.p95]
        labels = ["P25", "P50", "P75", "P90", "P95"]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=labels,
            y=percentiles,
            marker_color=['#3498db', '#2ecc71', '#f1c40f', '#e74c3c', '#9b59b6'],
            text=[f"{p:.0f}" for p in percentiles],
            textposition='auto'
        ))
        title_suffix = f" ({key})" if key else ""
        fig.update_layout(
            title=f"Engagement Percentiles - {stratification}{title_suffix}",
            xaxis_title="Percentile",
            yaxis_title="Engagement Score",
            template="plotly_white",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No baseline data available for this selection.")


def render_feature_store_tab():
    """Render feature store demonstration."""
    st.markdown("## 🗄️ Feature Store")
    st.markdown("""
    The Feature Store provides unified storage and retrieval for all feature types
    with support for point-in-time retrieval and multiple backends.
    """)

    # Initialize feature store
    if 'feature_store' not in st.session_state:
        backend = InMemoryBackend()
        st.session_state.feature_store = FeatureStore(backend)

    store = st.session_state.feature_store

    # Feature groups display
    st.markdown("### 📦 Feature Groups")

    group_data = []
    for group_name, features in FEATURE_GROUPS.items():
        group_data.append({
            "Group": group_name,
            "Features": len(features),
            "Feature Names": ", ".join(features[:5]) + ("..." if len(features) > 5 else "")
        })

    st.dataframe(pd.DataFrame(group_data), use_container_width=True)

    # Store/retrieve demo
    st.markdown("### 💾 Store & Retrieve Demo")

    col1, col2 = st.columns(2)

    with col1:
        content_id = st.text_input("Content ID", value="demo_content_1")
        feature_group = st.selectbox(
            "Feature Group",
            list(FEATURE_GROUPS.keys())
        )

        if st.button("📥 Store Random Features"):
            # Generate random features
            features = FEATURE_GROUPS[feature_group]
            feature_dict = {f: np.random.randn() for f in features}

            vector = FeatureVector(
                content_id=content_id,
                feature_group=feature_group,
                features=feature_dict,
                timestamp=datetime.now(timezone.utc)
            )

            store.store_features(vector)
            st.success(f"✅ Stored {len(features)} features for {content_id}")

    with col2:
        if st.button("📤 Retrieve Features"):
            vector = store.get_features(content_id, feature_group)

            if vector:
                st.success(f"✅ Retrieved {len(vector.features)} features")
                df = pd.DataFrame(list(vector.features.items()), columns=["Feature", "Value"])
                st.dataframe(df, use_container_width=True)
            else:
                st.warning("No features found. Store some features first!")

    # Stats
    st.markdown("### 📊 Store Statistics")

    stats = store.get_stats()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Features Stored", stats.get("total_features", 0))
    with col2:
        st.metric("Content Items", stats.get("content_count", 0))
    with col3:
        st.metric("Backend", "InMemory")
