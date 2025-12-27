"""
Predictions Page - Real-time virality predictions using all models.

Uses:
- models/baselines/lightgbm_model.py
- models/temporal/temporal_transformer.py
- graph/gnn_model.py
- models/model_router.py
- models/uncertainty/mc_dropout.py
- inference/schemas.py
- inference/api.py (extract_features, make_prediction logic)
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone
from pathlib import Path
import sys

# Add parent paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import all model modules
try:
    from models.baselines.lightgbm_model import LightGBMViralityModel, LightGBMConfig
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import torch
    from models.temporal.temporal_transformer import TemporalTransformer, TransformerConfig
    from graph.gnn_model import ViralityGNN, GNNConfig
    from models.uncertainty.mc_dropout import MCDropoutWrapper, UncertaintyEstimate
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from models.model_router import ModelRouter, ModelType, ModelConfig
from inference.schemas import (
    PredictionRequest, PredictionResponse, ContentFeatures,
    AuthorFeatures, Platform, MediaType, UncertaintyEstimate as SchemaUncertainty
)


# Feature names matching training
FEATURE_NAMES = [
    "text_length", "has_media", "num_hashtags", "num_mentions", "num_urls",
    "log_followers", "log_following", "follower_following_ratio", "log_author_tweets",
    "is_verified", "account_age_days", "hour_sin", "hour_cos", "day_of_week",
    "is_weekend", "text_has_question", "text_has_exclamation", "text_has_numbers",
    "avg_word_length", "num_words",
]


@st.cache_resource
def load_models():
    """Load all available models."""
    models = {}
    models_dir = Path(__file__).parent.parent.parent / "models" / "production"

    # Load LightGBM
    lgb_path = models_dir / "lightgbm_model.pkl"
    if lgb_path.exists() and HAS_LIGHTGBM:
        try:
            models["lightgbm"] = LightGBMViralityModel.load(lgb_path)
            st.sidebar.success("✅ LightGBM loaded")
        except Exception as e:
            st.sidebar.error(f"❌ LightGBM: {e}")

    # Load Temporal Transformer
    temp_path = models_dir / "temporal_transformer.pt"
    if temp_path.exists() and HAS_TORCH:
        try:
            checkpoint = torch.load(temp_path, map_location="cpu", weights_only=False)
            config = checkpoint.get("config", TransformerConfig())
            model = TemporalTransformer(config)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            models["temporal"] = model
            st.sidebar.success("✅ Temporal loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Temporal: {e}")

    # Load GNN
    gnn_path = models_dir / "gnn_model.pt"
    if gnn_path.exists() and HAS_TORCH:
        try:
            checkpoint = torch.load(gnn_path, map_location="cpu", weights_only=False)
            config = checkpoint.get("config", GNNConfig())
            model = ViralityGNN(config)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            models["gnn"] = model
            st.sidebar.success("✅ GNN loaded")
        except Exception as e:
            st.sidebar.error(f"❌ GNN: {e}")

    return models


def extract_features(text, has_media, hashtags, mentions, follower_count,
                     following_count, verified, account_age_days, created_at):
    """Extract features from input (mirrors inference/api.py)."""
    import re

    features = []

    # 1. text_length
    features.append(len(text))

    # 2. has_media
    features.append(1.0 if has_media else 0.0)

    # 3. num_hashtags
    features.append(len(hashtags))

    # 4. num_mentions
    features.append(len(mentions))

    # 5. num_urls
    url_pattern = r'https?://\S+'
    num_urls = len(re.findall(url_pattern, text))
    features.append(num_urls)

    # 6. log_followers
    features.append(np.log1p(follower_count))

    # 7. log_following
    features.append(np.log1p(following_count))

    # 8. follower_following_ratio
    following = max(following_count, 1)
    ratio = min(follower_count / following, 100)
    features.append(ratio)

    # 9. log_author_tweets (estimate)
    features.append(np.log1p(max(account_age_days, 1)))

    # 10. is_verified
    features.append(1.0 if verified else 0.0)

    # 11. account_age_days
    features.append(account_age_days)

    # 12-13. hour_sin, hour_cos
    hour = created_at.hour
    features.append(np.sin(2 * np.pi * hour / 24))
    features.append(np.cos(2 * np.pi * hour / 24))

    # 14. day_of_week
    features.append(created_at.weekday())

    # 15. is_weekend
    features.append(1.0 if created_at.weekday() >= 5 else 0.0)

    # 16-18. text features
    features.append(1.0 if '?' in text else 0.0)
    features.append(1.0 if '!' in text else 0.0)
    features.append(1.0 if any(c.isdigit() for c in text) else 0.0)

    # 19-20. word features
    words = text.split()
    avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
    features.append(avg_word_len)
    features.append(len(words))

    return np.array(features).reshape(1, -1)


def compute_viral_probability(score):
    """Compute viral probability using sigmoid."""
    import math
    viral_threshold = 100.0
    steepness = 0.05
    try:
        return 1.0 / (1.0 + math.exp(-steepness * (score - viral_threshold)))
    except OverflowError:
        return 0.0 if score < viral_threshold else 1.0


def compute_percentile(score):
    """Compute percentile rank based on engagement score."""
    thresholds = [
        (0, 0), (2, 5), (5, 10), (8, 15), (10, 20), (15, 30), (20, 40),
        (30, 50), (40, 55), (50, 60), (60, 65), (75, 70), (100, 75),
        (150, 80), (200, 85), (300, 90), (500, 93), (750, 95),
        (1000, 97), (2000, 98), (3000, 99), (5000, 99.5), (10000, 99.9),
    ]
    for threshold, pct in reversed(thresholds):
        if score >= threshold:
            return pct
    return 0.0


def render():
    """Render the predictions page."""
    st.title("🔮 Virality Predictions")
    st.markdown("### Real-time content virality prediction using ensemble ML models")

    # Load models
    models = load_models()

    if not models:
        st.warning("⚠️ No models available. Please train models first using the Training page.")
        st.code("python scripts/train_all_models.py --data-source synthetic")
        return

    # Input form
    st.markdown("---")
    st.markdown("### 📝 Content Input")

    col1, col2 = st.columns([2, 1])

    with col1:
        text = st.text_area(
            "Content Text",
            value="Breaking: AI revolutionizes social media analytics! 🚀 #AI #MachineLearning #Tech",
            height=100,
            help="Enter the text content to analyze"
        )

        hashtags_input = st.text_input(
            "Hashtags (comma-separated)",
            value="AI, MachineLearning, Tech",
            help="Enter hashtags without # symbol"
        )
        hashtags = [h.strip() for h in hashtags_input.split(",") if h.strip()]

        mentions_input = st.text_input(
            "Mentions (comma-separated)",
            value="",
            help="Enter @mentions without @ symbol"
        )
        mentions = [m.strip() for m in mentions_input.split(",") if m.strip()]

    with col2:
        has_media = st.checkbox("Has Media", value=True)
        media_type = st.selectbox(
            "Media Type",
            options=["image", "video", "gif", "link", "none"],
            index=0 if has_media else 4
        )

        platform = st.selectbox(
            "Platform",
            options=["twitter", "reddit", "generic"],
            index=0
        )

    st.markdown("---")
    st.markdown("### 👤 Author Information")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        follower_count = st.number_input("Followers", min_value=0, value=50000, step=1000)

    with col2:
        following_count = st.number_input("Following", min_value=0, value=500, step=100)

    with col3:
        verified = st.checkbox("Verified Account", value=True)

    with col4:
        account_age_days = st.number_input("Account Age (days)", min_value=1, value=1825, step=30)

    st.markdown("---")

    # Prediction button
    if st.button("🚀 Generate Prediction", use_container_width=True):
        with st.spinner("Analyzing content..."):
            # Extract features
            created_at = datetime.now(timezone.utc)
            features = extract_features(
                text, has_media, hashtags, mentions,
                follower_count, following_count, verified,
                account_age_days, created_at
            )

            # Get predictions from all models
            predictions = {}
            uncertainties = {}

            # LightGBM prediction
            if "lightgbm" in models:
                pred = models["lightgbm"].predict(features)
                predictions["LightGBM"] = float(pred[0])

            # Temporal prediction
            if "temporal" in models and HAS_TORCH:
                model = models["temporal"]
                seq_length = 24
                input_dim = model.config.input_dim if hasattr(model, 'config') else 16

                seq = np.zeros((1, seq_length, input_dim))
                for t in range(seq_length):
                    time_factor = (t + 1) / seq_length
                    seq[0, t, :min(features.shape[1], input_dim)] = features[0, :min(features.shape[1], input_dim)] * time_factor

                with torch.no_grad():
                    seq_tensor = torch.tensor(seq, dtype=torch.float32)
                    pred, uncertainty = model(seq_tensor)
                    predictions["Temporal"] = max(0, float(pred.squeeze().item()))
                    if uncertainty is not None:
                        uncertainties["Temporal"] = float(uncertainty.squeeze().item())

            # GNN prediction
            if "gnn" in models and HAS_TORCH:
                model = models["gnn"]
                input_dim = model.config.input_dim if hasattr(model, 'config') else 64
                n_nodes = 10

                x = np.zeros((n_nodes, input_dim))
                x[0, :min(features.shape[1], input_dim)] = features[0, :min(features.shape[1], input_dim)]
                x[1:, :] = np.random.randn(n_nodes - 1, input_dim) * 0.1

                src = np.zeros(n_nodes - 1, dtype=np.int64)
                dst = np.arange(1, n_nodes, dtype=np.int64)
                edge_index = np.stack([
                    np.concatenate([src, dst]),
                    np.concatenate([dst, src])
                ])

                x_tensor = torch.tensor(x, dtype=torch.float32)
                edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
                batch_tensor = torch.zeros(n_nodes, dtype=torch.long)

                with torch.no_grad():
                    pred, uncertainty = model(x_tensor, edge_index_tensor, batch=batch_tensor)
                    predictions["GNN"] = max(0, float(pred.squeeze().item()))
                    if uncertainty is not None:
                        uncertainties["GNN"] = float(uncertainty.squeeze().item())

            # Ensemble prediction
            if predictions:
                ensemble_score = np.mean(list(predictions.values()))
                predictions["Ensemble"] = ensemble_score

                # Display results
                st.markdown("---")
                st.markdown("### 📊 Prediction Results")

                # Main metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Predicted Engagement",
                        f"{ensemble_score:.0f}",
                        delta=f"Top {100-compute_percentile(ensemble_score):.1f}%"
                    )

                with col2:
                    viral_prob = compute_viral_probability(ensemble_score)
                    st.metric(
                        "Viral Probability",
                        f"{viral_prob*100:.1f}%",
                        delta="High" if viral_prob > 0.7 else ("Medium" if viral_prob > 0.3 else "Low")
                    )

                with col3:
                    st.metric(
                        "Percentile",
                        f"{compute_percentile(ensemble_score):.1f}",
                        delta="vs. historical"
                    )

                with col4:
                    if uncertainties:
                        avg_uncertainty = np.mean(list(uncertainties.values()))
                        st.metric(
                            "Uncertainty",
                            f"±{avg_uncertainty:.1f}",
                            delta="Model confidence"
                        )
                    else:
                        st.metric(
                            "Models Used",
                            f"{len(predictions)-1}",
                            delta="Ensemble"
                        )

                # Model comparison chart
                st.markdown("### 🤖 Model Predictions Comparison")

                fig = go.Figure()

                model_names = list(predictions.keys())
                model_scores = list(predictions.values())
                colors = ['#667eea', '#764ba2', '#f093fb', '#28a745']

                fig.add_trace(go.Bar(
                    x=model_names,
                    y=model_scores,
                    marker_color=colors[:len(model_names)],
                    text=[f"{s:.1f}" for s in model_scores],
                    textposition='auto',
                ))

                fig.update_layout(
                    title="Predicted Engagement Score by Model",
                    xaxis_title="Model",
                    yaxis_title="Engagement Score",
                    template="plotly_white",
                    height=400,
                )

                st.plotly_chart(fig, use_container_width=True)

                # Feature importance (if LightGBM available)
                if "lightgbm" in models:
                    st.markdown("### 📈 Feature Importance")

                    importance = models["lightgbm"].get_feature_importance()
                    top_features = importance.top_features(10, by="gain")

                    feat_df = pd.DataFrame(top_features, columns=["Feature", "Importance"])

                    fig2 = px.bar(
                        feat_df,
                        x="Importance",
                        y="Feature",
                        orientation='h',
                        color="Importance",
                        color_continuous_scale="Viridis",
                    )
                    fig2.update_layout(
                        title="Top 10 Most Important Features",
                        template="plotly_white",
                        height=400,
                        yaxis={'categoryorder': 'total ascending'}
                    )

                    st.plotly_chart(fig2, use_container_width=True)

                # Input features display
                with st.expander("📋 Extracted Features"):
                    feature_df = pd.DataFrame({
                        "Feature": FEATURE_NAMES,
                        "Value": features[0]
                    })
                    st.dataframe(feature_df, use_container_width=True)

    # Model Router Demo
    st.markdown("---")
    st.markdown("### 🔄 Model Router Configuration")

    with st.expander("Configure Model Router"):
        st.markdown("""
        The Model Router automatically selects the best model based on input characteristics:
        - **High Engagement**: Routes to GNN for graph-based analysis
        - **Temporal Patterns**: Routes to Temporal Transformer
        - **Cold Start**: Routes to LightGBM (most robust)
        - **Default**: Uses ensemble of all available models
        """)

        # Display routing rules
        router = ModelRouter()
        for rule_name in ["high_engagement", "temporal_pattern", "cold_start"]:
            if rule_name in router._routing_rules:
                rule = router._routing_rules[rule_name]
                st.markdown(f"**{rule_name}**: Priority {rule.get('priority', 0)}")
