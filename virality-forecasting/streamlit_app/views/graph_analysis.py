"""
Graph Analysis Page - Social graph construction and analysis.

Uses:
- graph/build_graph.py
- graph/influence_scores.py
- graph/decay_functions.py
- graph/gnn_model.py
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

# Import graph modules
from graph.build_graph import (
    SocialGraph, GraphBuilder, Edge, Node
)
from graph.influence_scores import (
    InfluenceScorer, InfluenceScores
)
from graph.decay_functions import (
    ExponentialDecay, PowerLawDecay, LinearDecay,
    LogisticDecay, ViralDecay, get_decay_function
)

# Try NetworkX for visualization
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def render():
    """Render the graph analysis page."""
    st.title("🕸️ Graph Analysis")
    st.markdown("### Social network construction, influence scoring, and GNN analysis")

    tabs = st.tabs([
        "📊 Graph Builder",
        "⭐ Influence Scores",
        "📉 Decay Functions",
        "🧠 GNN Visualization"
    ])

    with tabs[0]:
        render_graph_builder_tab()

    with tabs[1]:
        render_influence_tab()

    with tabs[2]:
        render_decay_tab()

    with tabs[3]:
        render_gnn_tab()


def render_graph_builder_tab():
    """Render graph construction demo."""
    st.markdown("## 📊 Social Graph Builder")
    st.markdown("""
    Build interaction graphs from engagement events. Supports user-user,
    user-content, and content-content similarity graphs.
    """)

    # Graph builder settings
    col1, col2, col3 = st.columns(3)

    with col1:
        num_users = st.slider("Number of Users", 5, 50, 15)
    with col2:
        num_interactions = st.slider("Number of Interactions", 10, 200, 50)
    with col3:
        decay_hours = st.slider("Decay Half-life (hours)", 6, 168, 72)

    # Initialize builder
    builder = GraphBuilder(
        min_interaction_weight=0.1,
        max_edges_per_node=100,
        temporal_decay_hours=decay_hours
    )

    if st.button("🔨 Build Graph"):
        # Generate synthetic interactions
        np.random.seed(42)
        users = [f"user_{i}" for i in range(num_users)]
        interaction_types = ["reply", "retweet", "like", "mention", "follow"]
        now = datetime.now(timezone.utc)

        interactions = []
        for _ in range(num_interactions):
            source = np.random.choice(users)
            target = np.random.choice([u for u in users if u != source])
            int_type = np.random.choice(interaction_types)
            timestamp = now - timedelta(hours=np.random.uniform(0, decay_hours * 2))

            interactions.append({
                "source_user": source,
                "target_user": target,
                "interaction_type": int_type,
                "timestamp": timestamp
            })

        # Build graph
        graph = builder.build_user_interaction_graph(interactions, reference_time=now)

        # Store in session state
        st.session_state.social_graph = graph

        st.success(f"✅ Built graph with {graph.num_nodes()} nodes and {graph.num_edges()} edges")

    # Display graph if exists
    if 'social_graph' in st.session_state:
        graph = st.session_state.social_graph

        # Graph stats
        st.markdown("### 📈 Graph Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Nodes", graph.num_nodes())
        with col2:
            st.metric("Edges", graph.num_edges())
        with col3:
            avg_degree = graph.num_edges() / max(graph.num_nodes(), 1)
            st.metric("Avg Degree", f"{avg_degree:.1f}")
        with col4:
            density = graph.num_edges() / max(graph.num_nodes() * (graph.num_nodes() - 1), 1)
            st.metric("Density", f"{density:.3f}")

        # Node degree distribution
        st.markdown("### 📊 Degree Distribution")

        degrees = []
        for node in graph.nodes():
            in_deg = graph.in_degree(node.node_id)
            out_deg = graph.out_degree(node.node_id)
            degrees.append({
                "Node": node.node_id,
                "In-Degree": in_deg,
                "Out-Degree": out_deg,
                "Total": in_deg + out_deg
            })

        df = pd.DataFrame(degrees).sort_values("Total", ascending=False)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df["Node"][:15],
            y=df["In-Degree"][:15],
            name="In-Degree",
            marker_color='#667eea'
        ))
        fig.add_trace(go.Bar(
            x=df["Node"][:15],
            y=df["Out-Degree"][:15],
            name="Out-Degree",
            marker_color='#764ba2'
        ))
        fig.update_layout(
            title="Top 15 Nodes by Degree",
            barmode='group',
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        # Network visualization
        if HAS_NETWORKX:
            st.markdown("### 🕸️ Network Visualization")

            try:
                G = graph.to_networkx()

                # Use spring layout
                pos = nx.spring_layout(G, k=2/np.sqrt(len(G.nodes())), iterations=50)

                # Create edge traces
                edge_x, edge_y = [], []
                for edge in G.edges():
                    x0, y0 = pos[edge[0]]
                    x1, y1 = pos[edge[1]]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])

                edge_trace = go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=0.5, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                )

                # Create node traces
                node_x = [pos[node][0] for node in G.nodes()]
                node_y = [pos[node][1] for node in G.nodes()]
                node_degrees = [G.degree(node) for node in G.nodes()]

                node_trace = go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers',
                    hoverinfo='text',
                    text=[f"{node}<br>Degree: {G.degree(node)}" for node in G.nodes()],
                    marker=dict(
                        showscale=True,
                        colorscale='Viridis',
                        size=[10 + d*2 for d in node_degrees],
                        color=node_degrees,
                        colorbar=dict(title="Degree")
                    )
                )

                fig = go.Figure(data=[edge_trace, node_trace])
                fig.update_layout(
                    title="Social Network Graph",
                    showlegend=False,
                    hovermode='closest',
                    template="plotly_white",
                    height=500,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                )
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.warning(f"Could not visualize graph: {e}")


def render_influence_tab():
    """Render influence scoring demo."""
    st.markdown("## ⭐ Influence Scoring")
    st.markdown("""
    Compute influence metrics using PageRank, HITS, and graph centrality measures.
    """)

    if 'social_graph' not in st.session_state:
        st.warning("⚠️ Build a graph first in the Graph Builder tab!")
        return

    graph = st.session_state.social_graph

    if not HAS_NETWORKX:
        st.warning("⚠️ NetworkX required for influence scoring. Install with: `pip install networkx`")
        return

    # Initialize scorer
    scorer = InfluenceScorer()

    # Compute scores
    st.markdown("### 🔍 Computing Influence Scores...")

    with st.spinner("Computing PageRank..."):
        pagerank = scorer.compute_pagerank(graph)

    with st.spinner("Computing HITS..."):
        authorities, hubs = scorer.compute_hits(graph)

    # Display top influencers
    st.markdown("### 🏆 Top Influencers")

    top_k = st.slider("Number of Top Nodes", 5, 20, 10)

    # Create comparison dataframe
    influencer_data = []
    for node_id in graph.node_ids():
        influencer_data.append({
            "Node": node_id,
            "PageRank": pagerank.get(node_id, 0),
            "Hub Score": hubs.get(node_id, 0),
            "Authority Score": authorities.get(node_id, 0),
            "In-Degree": graph.in_degree(node_id),
            "Out-Degree": graph.out_degree(node_id)
        })

    df = pd.DataFrame(influencer_data).sort_values("PageRank", ascending=False)

    # Display table
    st.dataframe(df.head(top_k), use_container_width=True)

    # Visualization
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df.head(top_k),
            x="Node",
            y="PageRank",
            color="PageRank",
            color_continuous_scale="Viridis",
            title="PageRank Scores"
        )
        fig.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df.head(top_k)["Node"],
            y=df.head(top_k)["Hub Score"],
            name="Hub",
            marker_color='#667eea'
        ))
        fig.add_trace(go.Bar(
            x=df.head(top_k)["Node"],
            y=df.head(top_k)["Authority Score"],
            name="Authority",
            marker_color='#764ba2'
        ))
        fig.update_layout(
            title="HITS Scores",
            barmode='group',
            template="plotly_white",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)


def render_decay_tab():
    """Render decay functions visualization."""
    st.markdown("## 📉 Temporal Decay Functions")
    st.markdown("""
    Compare different decay models for edge weight computation based on interaction age.
    """)

    # Decay function parameters
    col1, col2, col3 = st.columns(3)

    with col1:
        exp_half_life = st.slider("Exponential Half-life (hrs)", 1, 168, 24)
    with col2:
        power_alpha = st.slider("Power Law Alpha", 0.1, 2.0, 0.5)
    with col3:
        logistic_midpoint = st.slider("Logistic Midpoint (hrs)", 1, 100, 24)

    # Create decay functions
    decay_functions = {
        "Exponential": ExponentialDecay(half_life_hours=exp_half_life),
        "Power Law": PowerLawDecay(alpha=power_alpha),
        "Linear": LinearDecay(cutoff_hours=exp_half_life * 3),
        "Logistic": LogisticDecay(midpoint_hours=logistic_midpoint),
        "Viral": ViralDecay(
            peak_hours=exp_half_life / 4,
            spike_decay=exp_half_life / 2,
            tail_decay=exp_half_life * 2
        )
    }

    # Compute decay values
    hours = np.linspace(0, 168, 100)

    fig = go.Figure()

    colors = ['#667eea', '#764ba2', '#f093fb', '#28a745', '#ffa502']

    for (name, decay_func), color in zip(decay_functions.items(), colors):
        values = [decay_func.decay(h) for h in hours]
        fig.add_trace(go.Scatter(
            x=hours,
            y=values,
            mode='lines',
            name=name,
            line=dict(color=color, width=2)
        ))

    fig.update_layout(
        title="Decay Functions Comparison",
        xaxis_title="Age (hours)",
        yaxis_title="Decay Factor",
        template="plotly_white",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Decay characteristics table
    st.markdown("### 📊 Decay Characteristics")

    decay_data = []
    for name, func in decay_functions.items():
        decay_data.append({
            "Function": name,
            "At 1 hour": f"{func.decay(1):.3f}",
            "At 6 hours": f"{func.decay(6):.3f}",
            "At 24 hours": f"{func.decay(24):.3f}",
            "At 72 hours": f"{func.decay(72):.3f}",
            "At 168 hours": f"{func.decay(168):.3f}"
        })

    st.dataframe(pd.DataFrame(decay_data), use_container_width=True)


def render_gnn_tab():
    """Render GNN architecture visualization."""
    st.markdown("## 🧠 GNN Architecture")
    st.markdown("""
    Visualize the Graph Neural Network architecture used for virality prediction.
    """)

    try:
        from graph.gnn_model import GNNConfig, ViralityGNN
        import torch
        HAS_GNN = True
    except ImportError:
        HAS_GNN = False

    if not HAS_GNN:
        st.warning("⚠️ PyTorch and PyTorch Geometric required for GNN.")
        return

    # GNN configuration
    st.markdown("### ⚙️ Configuration")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        input_dim = st.number_input("Input Dim", 16, 256, 64)
    with col2:
        hidden_dim = st.number_input("Hidden Dim", 32, 512, 128)
    with col3:
        num_layers = st.number_input("GNN Layers", 1, 5, 3)
    with col4:
        conv_type = st.selectbox("Conv Type", ["GAT", "SAGE", "GCN"])

    # Create config
    config = GNNConfig(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=1,
        num_layers=num_layers,
        conv_type=conv_type,
        dropout=0.1,
        attention_heads=4
    )

    # Create model
    model = ViralityGNN(config)

    # Display architecture
    st.markdown("### 🏗️ Model Architecture")

    st.code(str(model), language="text")

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Parameters", f"{total_params:,}")
    with col2:
        st.metric("Trainable Parameters", f"{trainable_params:,}")
    with col3:
        st.metric("Model Size", f"{total_params * 4 / 1024:.1f} KB")

    # Layer visualization
    st.markdown("### 📊 Layer Structure")

    layer_data = []
    for name, param in model.named_parameters():
        layer_data.append({
            "Layer": name,
            "Shape": str(list(param.shape)),
            "Parameters": param.numel(),
            "Trainable": "✅" if param.requires_grad else "❌"
        })

    df = pd.DataFrame(layer_data)
    st.dataframe(df, use_container_width=True)

    # Test forward pass
    st.markdown("### 🧪 Test Forward Pass")

    if st.button("Run Test Inference"):
        # Create random graph
        n_nodes = 20
        x = torch.randn(n_nodes, input_dim)
        edge_index = torch.randint(0, n_nodes, (2, n_nodes * 3))
        batch = torch.zeros(n_nodes, dtype=torch.long)

        with torch.no_grad():
            pred, uncertainty = model(x, edge_index, batch)

        st.success(f"✅ Forward pass successful!")
        st.markdown(f"**Prediction:** {pred.item():.4f}")
        if uncertainty is not None:
            st.markdown(f"**Uncertainty:** {uncertainty.item():.4f}")
