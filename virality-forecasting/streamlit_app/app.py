"""
Virality Forecasting Dashboard - Main Application

A comprehensive Streamlit dashboard that integrates ALL modules:
- Models: LightGBM, Temporal Transformer, GNN, Ensemble
- Features: Velocity, Sentiment, Time, Historical, Graph
- Monitoring: Drift Detection, Confidence, Alerting
- Evaluation: Ranking, Calibration, Early Window
- Data: Stream Simulation, Synthetic Generation
"""

import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Page configuration
st.set_page_config(
    page_title="Virality Forecasting Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }

    [data-testid="stSidebar"] .css-1d391kg {
        padding-top: 2rem;
    }

    /* Headers */
    h1 {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    /* Metric cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }

    /* Cards */
    .stCard {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
    }

    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }

    /* Success boxes */
    .success-box {
        background: linear-gradient(135deg, #d4fc79 0%, #96e6a1 100%);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid #28a745;
    }

    /* Warning boxes */
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid #dc3545;
        color: white;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px 20px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(90deg, #f5f7fa 0%, #e4e8ed 100%);
        border-radius: 8px;
    }

    /* DataFrame styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application entry point."""

    # Sidebar navigation
    with st.sidebar:
        st.image("https://via.placeholder.com/200x60/667eea/ffffff?text=Virality+AI", width=200)
        st.markdown("---")

        st.markdown("### 🎯 Navigation")

        page = st.radio(
            "Select Page",
            [
                "🏠 Home",
                "🔮 Predictions",
                "📊 Feature Analysis",
                "🕸️ Graph Analysis",
                "🎓 Model Training",
                "📈 Evaluation",
                "🔍 Monitoring",
                "📡 Data Ingestion",
                "🛡️ Data Quality",
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")

        # System status
        st.markdown("### 📊 System Status")

        # Check model availability
        models_dir = Path(__file__).parent.parent / "models" / "production"
        models_available = {
            "LightGBM": (models_dir / "lightgbm_model.pkl").exists(),
            "Temporal": (models_dir / "temporal_transformer.pt").exists(),
            "GNN": (models_dir / "gnn_model.pt").exists(),
        }

        for model, available in models_available.items():
            status = "✅" if available else "❌"
            st.markdown(f"{status} {model}")

        st.markdown("---")
        st.markdown("### 🔧 Quick Actions")

        if st.button("🔄 Refresh Models"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    # Route to pages
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔮 Predictions":
        show_predictions_page()
    elif page == "📊 Feature Analysis":
        show_features_page()
    elif page == "🕸️ Graph Analysis":
        show_graph_page()
    elif page == "🎓 Model Training":
        show_training_page()
    elif page == "📈 Evaluation":
        show_evaluation_page()
    elif page == "🔍 Monitoring":
        show_monitoring_page()
    elif page == "📡 Data Ingestion":
        show_ingestion_page()
    elif page == "🛡️ Data Quality":
        show_quality_page()


def show_home_page():
    """Display the home/overview page."""
    st.title("🚀 Virality Forecasting Dashboard")
    st.markdown("### AI-Powered Content Virality Prediction System")

    st.markdown("""
    <div class="info-box">
        <h4>Welcome to the Virality Forecasting Platform</h4>
        <p>This comprehensive dashboard provides real-time virality prediction,
        feature analysis, model monitoring, and evaluation capabilities using
        state-of-the-art machine learning models.</p>
    </div>
    """, unsafe_allow_html=True)

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🤖 Models Available",
            value="3",
            delta="Ensemble Ready"
        )

    with col2:
        st.metric(
            label="📊 Features",
            value="20+",
            delta="All Categories"
        )

    with col3:
        st.metric(
            label="📈 Evaluation Metrics",
            value="15+",
            delta="Comprehensive"
        )

    with col4:
        st.metric(
            label="🔍 Monitoring",
            value="Active",
            delta="Real-time"
        )

    st.markdown("---")

    # Architecture overview
    st.markdown("### 🏗️ System Architecture")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 🤖 ML Models
        - **LightGBM**: Tabular baseline (20 features)
        - **Temporal Transformer**: Sequence modeling
        - **Graph Neural Network**: Social graph analysis
        - **Ensemble**: Weighted combination
        """)

        st.markdown("""
        #### 📊 Feature Categories
        - **Content**: Text, media, hashtags, mentions
        - **Author**: Followers, verification, history
        - **Temporal**: Time patterns, day/hour cycles
        - **Engagement**: Velocity, acceleration, bursts
        - **Sentiment**: Polarity, volatility, trends
        - **Graph**: Influence, centrality, clustering
        """)

    with col2:
        st.markdown("""
        #### 🔍 Monitoring Capabilities
        - **Drift Detection**: PSI, KL divergence
        - **Confidence Monitoring**: Uncertainty tracking
        - **Alerting**: Slack, Email integration
        - **MLflow**: Experiment tracking
        """)

        st.markdown("""
        #### 📈 Evaluation Metrics
        - **Ranking**: NDCG, MAP, MRR, Precision@K
        - **Calibration**: ECE, MCE, Brier Score
        - **Early Window**: Multi-horizon evaluation
        - **Delayed Labels**: Production evaluation
        """)

    st.markdown("---")

    # Module usage status
    st.markdown("### 📦 Module Status")

    modules = {
        "Evaluation": ["calibration_metrics", "ranking_metrics", "early_window_eval", "delayed_label_eval"],
        "Features": ["feature_store", "engagement_velocity", "sentiment_volatility", "time_normalization", "historical_baselines", "leakage_checks"],
        "Graph": ["build_graph", "gnn_model", "influence_scores", "decay_functions"],
        "Models": ["lightgbm_model", "temporal_transformer", "mc_dropout", "calibration", "model_router"],
        "Monitoring": ["drift_detection", "confidence_collapse", "alerting"],
        "Ingestion": ["stream_simulator", "synthetic_stream", "event_schema"],
        "Training": ["mlflow_tracking", "train_pipeline", "validation"],
    }

    cols = st.columns(len(modules))
    for i, (category, mods) in enumerate(modules.items()):
        with cols[i]:
            st.markdown(f"**{category}**")
            for mod in mods:
                st.markdown(f"✅ {mod}")


def show_predictions_page():
    """Show the predictions page."""
    from views import predictions
    predictions.render()


def show_features_page():
    """Show the feature analysis page."""
    from views import features
    features.render()


def show_graph_page():
    """Show the graph analysis page."""
    from views import graph_analysis
    graph_analysis.render()


def show_training_page():
    """Show the model training page."""
    from views import training
    training.render()


def show_evaluation_page():
    """Show the evaluation page."""
    from views import evaluation
    evaluation.render()


def show_monitoring_page():
    """Show the monitoring page."""
    from views import monitoring
    monitoring.render()


def show_ingestion_page():
    """Show the data ingestion page."""
    from views import ingestion
    ingestion.render()


def show_quality_page():
    """Show the data quality page."""
    from views import quality
    quality.render()


if __name__ == "__main__":
    main()
