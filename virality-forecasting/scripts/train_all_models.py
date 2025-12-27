#!/usr/bin/env python3
"""
Comprehensive training script that trains ALL models:
1. LightGBM (baseline tabular model)
2. Temporal Transformer (sequence model)
3. GNN (graph neural network)

Usage:
    # Train on real Twitter data (RECOMMENDED)
    python scripts/train_all_models.py --data-source real

    # Train specific models
    python scripts/train_all_models.py --data-source real --models lightgbm

    # Fallback to synthetic if no real data (not recommended)
    python scripts/train_all_models.py --data-source synthetic

    # With MLflow tracking URI
    python scripts/train_all_models.py --mlflow-uri http://localhost:5000
"""

import argparse
import csv
import sys
import pickle
import logging
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.mlflow_tracking import MLflowTracker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Feature names for the tabular model (must match process_data.py)
FEATURE_NAMES = [
    "text_length",
    "has_media",
    "num_hashtags",
    "num_mentions",
    "num_urls",
    "log_followers",
    "log_following",
    "follower_following_ratio",
    "log_author_tweets",
    "is_verified",
    "account_age_days",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "text_has_question",
    "text_has_exclamation",
    "text_has_numbers",
    "avg_word_length",
    "num_words",
]


def load_real_data(data_path: str = "./data/training_data.csv"):
    """Load real Twitter data from CSV."""
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {data_path}. "
            "Please collect and process data first:\n"
            "  1. python scripts/collect_twitter_data.py\n"
            "  2. python scripts/process_data.py"
        )

    logger.info(f"Loading real data from {data_path}...")

    X_list = []
    y_list = []

    with open(data_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Extract features in order
            features = []
            for feat_name in FEATURE_NAMES:
                val = row.get(feat_name, 0)
                try:
                    features.append(float(val))
                except (ValueError, TypeError):
                    features.append(0.0)

            X_list.append(features)
            y_list.append(float(row.get("target", 0)))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    logger.info(f"Loaded {len(X)} samples with {len(FEATURE_NAMES)} features")
    logger.info(f"Target stats: min={y.min():.0f}, max={y.max():.0f}, mean={y.mean():.1f}")

    return X, y


def generate_synthetic_data(n_samples: int = 10000):
    """
    Generate synthetic tabular training data (FALLBACK ONLY).

    Generates all 20 features matching FEATURE_NAMES:
    text_length, has_media, num_hashtags, num_mentions, num_urls,
    log_followers, log_following, follower_following_ratio, log_author_tweets,
    is_verified, account_age_days, hour_sin, hour_cos, day_of_week, is_weekend,
    text_has_question, text_has_exclamation, text_has_numbers, avg_word_length, num_words
    """
    logger.warning("=" * 60)
    logger.warning("USING SYNTHETIC DATA - NOT RECOMMENDED FOR PRODUCTION")
    logger.warning("For real data, run:")
    logger.warning("  1. python scripts/collect_twitter_data.py")
    logger.warning("  2. python scripts/process_data.py")
    logger.warning("=" * 60)

    np.random.seed(42)

    # === Content features ===
    text_length = np.random.randint(10, 280, n_samples)
    has_media = np.random.binomial(1, 0.3, n_samples).astype(float)
    num_hashtags = np.random.poisson(2, n_samples).astype(float)
    num_mentions = np.random.poisson(1, n_samples).astype(float)
    num_urls = np.random.binomial(1, 0.2, n_samples).astype(float)  # 20% have URLs

    # === Author features ===
    log_followers = np.random.normal(7, 2, n_samples).clip(0, 15)
    log_following = np.random.normal(6, 1.5, n_samples).clip(0, 12)

    # Follower/following ratio (derived)
    followers = np.exp(log_followers)
    following = np.exp(log_following)
    follower_following_ratio = np.clip(followers / np.maximum(following, 1), 0, 100)

    log_author_tweets = np.random.normal(6, 2, n_samples).clip(0, 12)  # Tweet count
    is_verified = np.random.binomial(1, 0.05, n_samples).astype(float)
    account_age_days = np.random.exponential(500, n_samples).clip(30, 5000)

    # === Time features ===
    hour = np.random.randint(0, 24, n_samples)
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    day_of_week = np.random.randint(0, 7, n_samples).astype(float)
    is_weekend = (day_of_week >= 5).astype(float)

    # === Text-based features ===
    text_has_question = np.random.binomial(1, 0.15, n_samples).astype(float)  # 15% have ?
    text_has_exclamation = np.random.binomial(1, 0.25, n_samples).astype(float)  # 25% have !
    text_has_numbers = np.random.binomial(1, 0.3, n_samples).astype(float)  # 30% have numbers
    avg_word_length = np.random.normal(5, 1, n_samples).clip(3, 10)
    num_words = np.random.randint(5, 50, n_samples).astype(float)

    # Stack all 20 features in FEATURE_NAMES order
    X = np.column_stack([
        text_length,              # 0
        has_media,                # 1
        num_hashtags,             # 2
        num_mentions,             # 3
        num_urls,                 # 4
        log_followers,            # 5
        log_following,            # 6
        follower_following_ratio, # 7
        log_author_tweets,        # 8
        is_verified,              # 9
        account_age_days,         # 10
        hour_sin,                 # 11
        hour_cos,                 # 12
        day_of_week,              # 13
        is_weekend,               # 14
        text_has_question,        # 15
        text_has_exclamation,     # 16
        text_has_numbers,         # 17
        avg_word_length,          # 18
        num_words,                # 19
    ])

    # Generate target (engagement score) based on realistic factors
    y = (
        50 * log_followers +
        200 * has_media +
        100 * is_verified +
        20 * num_hashtags +
        30 * follower_following_ratio.clip(0, 10) +
        10 * text_has_exclamation +
        5 * num_words / 10 +
        np.random.normal(0, 50, n_samples)
    ).clip(0, None)

    logger.info(f"Generated {n_samples} synthetic samples with {X.shape[1]} features")

    return X, y


def generate_temporal_data(n_samples: int = 5000, seq_length: int = 24, input_dim: int = 16):
    """Generate synthetic temporal sequence data."""
    np.random.seed(43)

    sequences = []
    targets = []

    for _ in range(n_samples):
        # Generate engagement trajectory
        base_engagement = np.random.exponential(10)
        growth_rate = np.random.uniform(-0.1, 0.3)
        noise_scale = np.random.uniform(1, 5)

        seq = np.zeros((seq_length, input_dim))
        cumulative = base_engagement

        for t in range(seq_length):
            # Engagement at time t
            growth = cumulative * growth_rate
            noise = np.random.normal(0, noise_scale)
            cumulative = max(0, cumulative + growth + noise)

            # Features at timestep
            seq[t, 0] = cumulative  # engagement count
            seq[t, 1] = np.log1p(cumulative)  # log engagement
            seq[t, 2] = growth if t > 0 else 0  # velocity
            seq[t, 3] = np.random.uniform(-1, 1)  # sentiment
            seq[t, 4] = np.sin(2 * np.pi * (t % 24) / 24)  # hour sin
            seq[t, 5] = np.cos(2 * np.pi * (t % 24) / 24)  # hour cos
            seq[t, 6] = (t % 7) / 7  # day of week
            seq[t, 7] = t / seq_length  # time progress
            # Fill remaining with noise
            seq[t, 8:] = np.random.randn(input_dim - 8) * 0.1

        sequences.append(seq)
        # Target: final engagement value
        targets.append(cumulative)

    return np.array(sequences), np.array(targets)


def generate_graph_data(n_graphs: int = 2000, avg_nodes: int = 20, input_dim: int = 64):
    """
    Generate realistic synthetic social network graph data for virality prediction.

    Each graph represents a content virality cascade with:
    - Node 0: Content node (the post itself)
    - Nodes 1+: User nodes who engaged with the content
    - Edges: Represent sharing/engagement relationships

    Node features (64-dim):
    - [0-15]: Content features (only meaningful for node 0)
    - [16-47]: User features (meaningful for user nodes)
    - [48-63]: Graph structure features (computed per node)

    Target: Realistic engagement score based on reach and cascade effects
    """
    np.random.seed(44)

    graphs = []
    targets = []

    for graph_idx in range(n_graphs):
        # Determine cascade size (power-law: most posts have small reach, few go viral)
        # Use a mixture: 80% small cascades, 15% medium, 5% viral
        cascade_type = np.random.choice(['small', 'medium', 'viral'], p=[0.80, 0.15, 0.05])

        if cascade_type == 'small':
            n_users = np.random.randint(3, 15)
        elif cascade_type == 'medium':
            n_users = np.random.randint(15, 50)
        else:  # viral
            n_users = np.random.randint(50, avg_nodes * 3)

        n_nodes = 1 + n_users  # 1 content node + user nodes

        # Initialize node features
        x = np.zeros((n_nodes, input_dim), dtype=np.float32)

        # === CONTENT NODE (node 0) features ===
        content_features = np.zeros(input_dim)

        # Text features [0-5]
        text_length = np.random.randint(20, 280)
        content_features[0] = text_length / 280  # normalized
        content_features[1] = float(np.random.random() < 0.35)  # has_media (35% have media)
        content_features[2] = min(np.random.poisson(2), 10) / 10  # num_hashtags normalized
        content_features[3] = min(np.random.poisson(1), 5) / 5  # num_mentions normalized
        content_features[4] = np.random.uniform(-1, 1)  # sentiment score
        content_features[5] = float(np.random.random() < 0.1)  # has_url

        # Content quality signals [6-10]
        content_quality = np.random.beta(2, 5)  # Most content is average, few are exceptional
        content_features[6] = content_quality
        content_features[7] = float('?' in str(text_length))  # has_question (proxy)
        content_features[8] = float(np.random.random() < 0.3)  # has_exclamation
        content_features[9] = np.random.uniform(4, 8) / 10  # avg word length normalized
        content_features[10] = min(np.random.randint(5, 50), 50) / 50  # num_words normalized

        # Timing features [11-15]
        hour = np.random.randint(0, 24)
        content_features[11] = np.sin(2 * np.pi * hour / 24)  # hour_sin
        content_features[12] = np.cos(2 * np.pi * hour / 24)  # hour_cos
        day_of_week = np.random.randint(0, 7)
        content_features[13] = day_of_week / 7
        content_features[14] = float(day_of_week >= 5)  # is_weekend
        content_features[15] = np.random.exponential(0.5)  # content freshness

        x[0] = content_features

        # === USER NODES (nodes 1+) features ===
        # Generate user properties with realistic distributions

        # Power-law follower distribution (most users have few, influencers have many)
        follower_counts = np.zeros(n_users)
        for i in range(n_users):
            # 90% regular users, 8% micro-influencers, 2% influencers
            user_type = np.random.choice(['regular', 'micro', 'influencer'], p=[0.90, 0.08, 0.02])
            if user_type == 'regular':
                follower_counts[i] = np.random.lognormal(5, 1.5)  # ~150 median
            elif user_type == 'micro':
                follower_counts[i] = np.random.lognormal(8, 1)  # ~3000 median
            else:
                follower_counts[i] = np.random.lognormal(11, 1)  # ~60000 median

        follower_counts = np.clip(follower_counts, 1, 10_000_000)

        for i in range(n_users):
            node_idx = i + 1
            user_features = np.zeros(input_dim)

            # User profile features [16-25]
            log_followers = np.log1p(follower_counts[i])
            user_features[16] = log_followers / 16  # normalized (max ~16 for 10M followers)

            following = follower_counts[i] * np.random.uniform(0.1, 2.0)  # following ratio varies
            user_features[17] = np.log1p(following) / 16

            # Follower/following ratio (influencers have high ratio)
            ratio = follower_counts[i] / max(following, 1)
            user_features[18] = min(ratio, 100) / 100  # capped at 100

            # Account age (days)
            account_age = np.random.exponential(500) + 30  # min 30 days
            user_features[19] = min(account_age, 4000) / 4000

            # Verified status (more likely for high follower counts)
            verified_prob = min(0.5, follower_counts[i] / 100000)
            user_features[20] = float(np.random.random() < verified_prob)

            # Engagement rate (inversely correlated with follower count)
            base_engagement = 0.05 / (1 + np.log1p(follower_counts[i]) / 10)
            user_features[21] = np.random.uniform(0.5, 1.5) * base_engagement

            # Historical viral rate
            user_features[22] = np.random.beta(1, 50)  # most users rarely go viral

            # Activity level
            user_features[23] = np.random.beta(2, 5)  # tweets per day normalized

            # Bot probability (low for most)
            user_features[24] = np.random.beta(1, 20)

            # Account credibility score
            user_features[25] = np.random.beta(5, 2)  # most are credible

            # Engagement context features [26-35]
            user_features[26] = np.random.uniform(0, 1)  # time since content posted
            user_features[27] = float(np.random.random() < 0.6)  # liked
            user_features[28] = float(np.random.random() < 0.2)  # retweeted
            user_features[29] = float(np.random.random() < 0.1)  # commented
            user_features[30] = i / n_users  # cascade order (when they engaged)

            # Fill remaining with small noise
            user_features[31:48] = np.random.randn(17) * 0.1

            x[node_idx] = user_features

        # === GRAPH STRUCTURE (edges) ===
        # Build realistic cascade structure:
        # - Original poster shared to some direct followers
        # - Those followers may reshare to their followers (cascade)

        src_list = []
        dst_list = []

        # Content node connects to early engagers (direct reach)
        n_direct = max(1, int(n_users * np.random.uniform(0.2, 0.5)))
        direct_engagers = np.random.choice(range(1, n_nodes), size=min(n_direct, n_users), replace=False)

        for user in direct_engagers:
            src_list.append(0)  # content node
            dst_list.append(user)

        # Cascade: some users reshared, others saw from reshares
        # Build a tree-like cascade structure
        remaining_users = set(range(1, n_nodes)) - set(direct_engagers)
        cascade_sources = list(direct_engagers)

        for user in remaining_users:
            # This user saw the content from someone in the cascade
            if cascade_sources:
                # Prefer high-follower users as sources (influencer effect)
                source_followers = [follower_counts[s-1] for s in cascade_sources]
                probs = np.array(source_followers) / sum(source_followers)
                source = np.random.choice(cascade_sources, p=probs)
                src_list.append(source)
                dst_list.append(user)

                # This user might become a source for others
                if np.random.random() < 0.3:  # 30% chance to reshare
                    cascade_sources.append(user)

        # Add some bidirectional edges (mutual follows)
        n_mutual = int(len(src_list) * 0.1)
        for _ in range(n_mutual):
            if src_list:
                idx = np.random.randint(0, len(src_list))
                if src_list[idx] != 0:  # don't reverse content node edges
                    src_list.append(dst_list[idx])
                    dst_list.append(src_list[idx])

        edge_index = np.stack([src_list, dst_list]) if src_list else np.zeros((2, 1), dtype=np.int64)

        # === GRAPH STRUCTURE FEATURES (add to nodes) ===
        # Compute structural features for each node [48-63]
        in_degree = np.zeros(n_nodes)
        out_degree = np.zeros(n_nodes)
        for s, d in zip(src_list, dst_list):
            out_degree[s] += 1
            in_degree[d] += 1

        for node_idx in range(n_nodes):
            x[node_idx, 48] = in_degree[node_idx] / max(n_nodes, 1)
            x[node_idx, 49] = out_degree[node_idx] / max(n_nodes, 1)
            x[node_idx, 50] = (in_degree[node_idx] + out_degree[node_idx]) / max(n_nodes * 2, 1)

            # Cascade depth (approximate via BFS from content node would be ideal)
            # Simplified: use order in cascade
            x[node_idx, 51] = node_idx / n_nodes

            # Fill remaining structure features with noise
            x[node_idx, 52:64] = np.random.randn(12) * 0.05

        # === TARGET: Realistic engagement score ===
        # Based on:
        # 1. Total reach (sum of follower counts of engagers who reshared)
        # 2. Content quality
        # 3. Influencer amplification
        # 4. Cascade depth/spread

        # Total potential reach
        total_reach = np.sum(follower_counts)

        # Actual reach (weighted by engagement probability)
        reshare_mask = x[1:, 28] > 0.5  # users who retweeted
        reshare_reach = np.sum(follower_counts[reshare_mask]) if reshare_mask.any() else 0

        # Influencer bonus (if any high-follower user reshared)
        top_influencer_reach = np.max(follower_counts[reshare_mask]) if reshare_mask.any() else 0
        influencer_bonus = np.log1p(top_influencer_reach) * 10

        # Content quality multiplier
        quality_multiplier = 1 + content_quality * 2

        # Cascade depth bonus
        cascade_depth_bonus = np.log1p(n_users) * 5

        # Media bonus
        media_bonus = 50 if content_features[1] > 0.5 else 0

        # Base engagement from direct reach
        base_engagement = np.log1p(total_reach) * 2

        # Final target with some noise
        target = (
            base_engagement * quality_multiplier +
            np.log1p(reshare_reach) * 5 +
            influencer_bonus +
            cascade_depth_bonus +
            media_bonus +
            np.random.normal(0, 10)
        )

        # Ensure non-negative and add realistic floor/ceiling
        target = np.clip(target, 0, 5000)  # reasonable engagement range

        graphs.append({
            'x': x,
            'edge_index': edge_index.astype(np.int64),
            'edge_weight': np.ones(len(src_list), dtype=np.float32),
            'n_nodes': n_nodes,
        })
        targets.append(target)

    logger.info(f"Generated {n_graphs} realistic social network graphs")
    logger.info(f"  - Small cascades (3-15 users): ~80%")
    logger.info(f"  - Medium cascades (15-50 users): ~15%")
    logger.info(f"  - Viral cascades (50+ users): ~5%")
    logger.info(f"  - Target range: {min(targets):.1f} - {max(targets):.1f}")

    return graphs, np.array(targets)


def train_lightgbm(output_dir: Path, data_source: str = "real", data_path: str = None, tracker: MLflowTracker = None):
    """Train LightGBM model with MLflow tracking."""
    logger.info("=" * 60)
    logger.info("TRAINING LIGHTGBM MODEL")
    logger.info("=" * 60)

    from models.baselines.lightgbm_model import LightGBMViralityModel, LightGBMConfig

    # Load data
    if data_source == "real":
        data_path = data_path or "./data/training_data.csv"
        logger.info(f"Loading REAL Twitter data from {data_path}...")
        X, y = load_real_data(data_path)
    else:
        logger.info("Generating synthetic training data...")
        X, y = generate_synthetic_data(n_samples=10000)

    # Split
    n_train = int(len(X) * 0.8)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}")

    # Train
    config = LightGBMConfig(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        early_stopping_rounds=50,
    )
    model = LightGBMViralityModel(config)

    # MLflow: Log parameters
    if tracker:
        tracker.log_params({
            "model_type": "lightgbm",
            "data_source": data_source,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_features": len(FEATURE_NAMES),
            "n_estimators": config.n_estimators,
            "learning_rate": config.learning_rate,
            "num_leaves": config.num_leaves,
            "early_stopping_rounds": config.early_stopping_rounds,
        })

    logger.info("Training...")
    training_info = model.fit(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        feature_names=FEATURE_NAMES,
    )

    # Evaluate
    val_pred = model.predict(X_val)
    rmse = np.sqrt(np.mean((val_pred - y_val) ** 2))
    mae = np.mean(np.abs(val_pred - y_val))
    r2 = 1 - (np.sum((y_val - val_pred) ** 2) / np.sum((y_val - np.mean(y_val)) ** 2))

    logger.info(f"Validation RMSE: {rmse:.2f}")
    logger.info(f"Validation MAE: {mae:.2f}")

    # MLflow: Log metrics
    if tracker:
        tracker.log_metrics({
            "lightgbm_rmse": rmse,
            "lightgbm_mae": mae,
            "lightgbm_r2": r2,
            "lightgbm_train_samples": len(X_train),
            "lightgbm_val_samples": len(X_val),
        })

    # Save
    model_path = output_dir / "lightgbm_model.pkl"
    model.save(model_path)
    logger.info(f"Model saved to: {model_path}")

    # MLflow: Log model artifact
    if tracker:
        tracker.log_artifact(str(model_path), "models")
        tracker.set_tag("lightgbm_model_path", str(model_path))

    return {"rmse": rmse, "mae": mae, "r2": r2, "path": str(model_path)}


def train_temporal_transformer(output_dir: Path, tracker: MLflowTracker = None):
    """Train Temporal Transformer model with MLflow tracking."""
    logger.info("=" * 60)
    logger.info("TRAINING TEMPORAL TRANSFORMER MODEL")
    logger.info("=" * 60)

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        logger.error("PyTorch not installed. Skipping Temporal Transformer.")
        return None

    from models.temporal.temporal_transformer import TemporalTransformer, TransformerConfig

    # Generate data
    logger.info("Generating temporal sequence data...")
    seq_length = 24
    input_dim = 16
    n_samples = 5000
    X, y = generate_temporal_data(n_samples=n_samples, seq_length=seq_length, input_dim=input_dim)

    # Split
    n_train = int(len(X) * 0.8)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}")

    # Create model
    config = TransformerConfig(
        input_dim=input_dim,
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
        max_seq_length=seq_length,
        output_dim=1,
    )
    model = TemporalTransformer(config)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info(f"Training on: {device}")

    # MLflow: Log parameters
    if tracker:
        tracker.log_params({
            "temporal_model_type": "transformer",
            "temporal_n_samples": n_samples,
            "temporal_seq_length": seq_length,
            "temporal_input_dim": input_dim,
            "temporal_d_model": config.d_model,
            "temporal_n_heads": config.n_heads,
            "temporal_n_layers": config.n_layers,
            "temporal_dropout": config.dropout,
            "temporal_device": str(device),
        })

    # Data loaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)

    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    logger.info("Training...")
    for epoch in range(50):
        # Train
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred, _ = model(batch_x)
            loss = criterion(pred.squeeze(), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred, _ = model(batch_x)
                val_loss += criterion(pred.squeeze(), batch_y).item()

        val_loss /= len(val_loader)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            model_path = output_dir / "temporal_transformer.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
            }, model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
            # MLflow: Log epoch metrics
            if tracker:
                tracker.log_metrics({
                    "temporal_train_loss": train_loss,
                    "temporal_val_loss": val_loss,
                }, step=epoch + 1)

    rmse = np.sqrt(best_val_loss)
    logger.info(f"Best Validation RMSE: {rmse:.2f}")
    logger.info(f"Model saved to: {model_path}")

    # MLflow: Log final metrics and artifact
    if tracker:
        tracker.log_metrics({
            "temporal_rmse": rmse,
            "temporal_best_val_loss": best_val_loss,
            "temporal_epochs_trained": epoch + 1,
        })
        tracker.log_artifact(str(model_path), "models")
        tracker.set_tag("temporal_model_path", str(model_path))

    return {"rmse": rmse, "path": str(model_path)}


def train_gnn(output_dir: Path, tracker: MLflowTracker = None):
    """Train GNN model with MLflow tracking."""
    logger.info("=" * 60)
    logger.info("TRAINING GNN MODEL")
    logger.info("=" * 60)

    try:
        import torch
        import torch.nn as nn
        from torch_geometric.data import Data, Batch
    except ImportError:
        logger.error("PyTorch or PyTorch Geometric not installed. Skipping GNN.")
        return None

    from graph.gnn_model import ViralityGNN, GNNConfig

    # Generate data
    logger.info("Generating graph data...")
    input_dim = 64
    n_graphs = 2000
    graphs, targets = generate_graph_data(n_graphs=n_graphs, input_dim=input_dim)

    # Convert to PyG format
    pyg_graphs = []
    for g, t in zip(graphs, targets):
        data = Data(
            x=torch.tensor(g['x'], dtype=torch.float32),
            edge_index=torch.tensor(g['edge_index'], dtype=torch.long),
            y=torch.tensor([t], dtype=torch.float32),
        )
        pyg_graphs.append(data)

    # Split
    n_train = int(len(pyg_graphs) * 0.8)
    train_graphs = pyg_graphs[:n_train]
    val_graphs = pyg_graphs[n_train:]
    logger.info(f"Train: {len(train_graphs)}, Validation: {len(val_graphs)}")

    # Create model
    config = GNNConfig(
        input_dim=input_dim,
        hidden_dim=64,
        output_dim=1,
        num_layers=2,
        attention_heads=2,
        dropout=0.1,
        conv_type="sage",  # Use SAGE for simplicity
    )
    model = ViralityGNN(config)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info(f"Training on: {device}")

    # MLflow: Log parameters
    if tracker:
        tracker.log_params({
            "gnn_model_type": "ViralityGNN",
            "gnn_n_graphs": n_graphs,
            "gnn_input_dim": input_dim,
            "gnn_hidden_dim": config.hidden_dim,
            "gnn_num_layers": config.num_layers,
            "gnn_attention_heads": config.attention_heads,
            "gnn_dropout": config.dropout,
            "gnn_conv_type": config.conv_type,
            "gnn_device": str(device),
        })

    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    batch_size = 32

    logger.info("Training...")
    for epoch in range(50):
        # Train
        model.train()
        train_loss = 0
        np.random.shuffle(train_graphs)

        for i in range(0, len(train_graphs), batch_size):
            batch_graphs = train_graphs[i:i+batch_size]
            batch = Batch.from_data_list(batch_graphs).to(device)

            optimizer.zero_grad()
            pred, _ = model(batch.x, batch.edge_index, batch=batch.batch)
            loss = criterion(pred.squeeze(), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= (len(train_graphs) // batch_size)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for i in range(0, len(val_graphs), batch_size):
                batch_graphs = val_graphs[i:i+batch_size]
                batch = Batch.from_data_list(batch_graphs).to(device)
                pred, _ = model(batch.x, batch.edge_index, batch=batch.batch)
                val_loss += criterion(pred.squeeze(), batch.y).item()

        val_loss /= (len(val_graphs) // batch_size)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            model_path = output_dir / "gnn_model.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
            }, model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
            # MLflow: Log epoch metrics
            if tracker:
                tracker.log_metrics({
                    "gnn_train_loss": train_loss,
                    "gnn_val_loss": val_loss,
                }, step=epoch + 1)

    rmse = np.sqrt(best_val_loss)
    logger.info(f"Best Validation RMSE: {rmse:.2f}")
    logger.info(f"Model saved to: {model_path}")

    # MLflow: Log final metrics and artifact
    if tracker:
        tracker.log_metrics({
            "gnn_rmse": rmse,
            "gnn_best_val_loss": best_val_loss,
            "gnn_epochs_trained": epoch + 1,
        })
        tracker.log_artifact(str(model_path), "models")
        tracker.set_tag("gnn_model_path", str(model_path))

    return {"rmse": rmse, "path": str(model_path)}


def main():
    parser = argparse.ArgumentParser(description="Train all virality prediction models")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lightgbm", "temporal", "gnn"],
        choices=["lightgbm", "temporal", "gnn"],
        help="Models to train",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/production",
        help="Output directory for models",
    )
    parser.add_argument(
        "--data-source",
        type=str,
        default="real",
        choices=["real", "synthetic"],
        help="Data source: 'real' for Twitter data, 'synthetic' for generated data",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="./data/training_data.csv",
        help="Path to training data CSV (for --data-source real)",
    )
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: sqlite:///mlflow.db)",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="virality-forecasting",
        help="MLflow experiment name",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize MLflow tracker
    tracker = MLflowTracker(
        tracking_uri=args.mlflow_uri,
        experiment_name=args.experiment_name,
    )

    results = {}

    print("\n" + "=" * 60)
    print("VIRALITY FORECASTING - TRAIN ALL MODELS")
    print("=" * 60)
    print(f"Data source: {args.data_source.upper()}")
    if args.data_source == "real":
        print(f"Data path: {args.data_path}")
    print(f"Output directory: {output_dir}")
    print(f"Models to train: {args.models}")
    print(f"MLflow tracking: {'Enabled' if tracker.is_enabled else 'Disabled'}")
    if tracker.is_enabled:
        print(f"MLflow experiment: {args.experiment_name}")
    print("=" * 60 + "\n")

    # Start MLflow run for the entire training session
    run_name = f"train_{'_'.join(args.models)}_{datetime.now():%Y%m%d_%H%M%S}"
    tracker.start_run(
        run_name=run_name,
        tags={
            "models": ",".join(args.models),
            "data_source": args.data_source,
            "output_dir": str(output_dir),
        }
    )

    try:
        if "lightgbm" in args.models:
            results["lightgbm"] = train_lightgbm(output_dir, args.data_source, args.data_path, tracker)

        if "temporal" in args.models:
            results["temporal"] = train_temporal_transformer(output_dir, tracker)

        if "gnn" in args.models:
            results["gnn"] = train_gnn(output_dir, tracker)

        # Log overall summary metrics
        for name, result in results.items():
            if result and "rmse" in result:
                tracker.log_metric(f"final_{name}_rmse", result["rmse"])

        tracker.end_run(status="FINISHED")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        tracker.end_run(status="FAILED")
        raise

    # Also create model.pkl as default for API (copy of lightgbm)
    if "lightgbm" in args.models:
        import shutil
        src = output_dir / "lightgbm_model.pkl"
        dst = output_dir / "model.pkl"
        shutil.copy(src, dst)
        logger.info(f"Created default model: {dst}")

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 60)

    for name, result in results.items():
        if result:
            print(f"\n{name.upper()}:")
            print(f"  RMSE: {result.get('rmse', 'N/A'):.2f}")
            print(f"  Path: {result.get('path', 'N/A')}")
        else:
            print(f"\n{name.upper()}: SKIPPED (missing dependencies)")

    print("\n" + "=" * 60)
    print("Models saved to:", output_dir)
    print("\nTo run the API with trained models:")
    print(f"  MODEL_PATH={output_dir}/model.pkl python -m inference.api")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
