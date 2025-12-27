"""
Graph Neural Network model for virality prediction.

Design Decisions:
- Uses Graph Attention Networks (GAT) for learning on graphs
- Supports heterogeneous graphs (user and content nodes)
- Integrates with PyTorch Geometric for efficient operations
- Modular architecture for experimentation
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from torch_geometric.nn import GATConv, SAGEConv, GCNConv, global_mean_pool
    from torch_geometric.data import Data, Batch
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

logger = logging.getLogger(__name__)


@dataclass
class GNNConfig:
    """Configuration for GNN model."""
    input_dim: int = 64
    hidden_dim: int = 128
    output_dim: int = 1
    num_layers: int = 3
    attention_heads: int = 4
    dropout: float = 0.1
    aggregation: str = "mean"  # mean, max, sum
    conv_type: str = "gat"  # gat, sage, gcn
    use_edge_weights: bool = True
    residual: bool = True


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer with multi-head attention.

    Learns importance weights for neighbor aggregation.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
    ):
        super().__init__()
        self.conv = GATConv(
            in_dim,
            out_dim,
            heads=heads,
            dropout=dropout,
            concat=concat,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None):
        x = self.conv(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        return x


class ViralityGNN(nn.Module):
    """
    Graph Neural Network for virality prediction.

    Architecture:
    1. Node feature encoding
    2. Multiple GNN layers with attention
    3. Graph-level pooling
    4. Prediction head with uncertainty
    """

    def __init__(self, config: GNNConfig):
        super().__init__()
        self.config = config

        # Input projection
        self.input_proj = nn.Linear(config.input_dim, config.hidden_dim)

        # GNN layers
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(config.num_layers):
            in_dim = config.hidden_dim
            out_dim = config.hidden_dim

            if config.conv_type == "gat":
                # For GAT, account for multi-head concatenation
                if i < config.num_layers - 1:
                    layer = GATConv(
                        in_dim * (config.attention_heads if i > 0 else 1),
                        out_dim,
                        heads=config.attention_heads,
                        dropout=config.dropout,
                        concat=True,
                    )
                else:
                    # Last layer: average heads instead of concat
                    layer = GATConv(
                        in_dim * config.attention_heads,
                        out_dim,
                        heads=config.attention_heads,
                        dropout=config.dropout,
                        concat=False,
                    )
            elif config.conv_type == "sage":
                layer = SAGEConv(in_dim, out_dim, aggr=config.aggregation)
            elif config.conv_type == "gcn":
                layer = GCNConv(in_dim, out_dim)
            else:
                raise ValueError(f"Unknown conv type: {config.conv_type}")

            self.layers.append(layer)

            # Layer normalization
            norm_dim = out_dim * config.attention_heads if (
                config.conv_type == "gat" and i < config.num_layers - 1
            ) else out_dim
            self.norms.append(nn.LayerNorm(norm_dim))

        # Pooling
        self.pool_type = config.aggregation

        # Prediction head
        final_dim = config.hidden_dim
        self.pred_head = nn.Sequential(
            nn.Linear(final_dim, final_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(final_dim // 2, config.output_dim),
        )

        # Uncertainty head (for MC dropout)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(final_dim, final_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(final_dim // 2, 1),
            nn.Softplus(),  # Ensure positive variance
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Node features (num_nodes, input_dim)
            edge_index: Edge indices (2, num_edges)
            edge_weight: Optional edge weights (num_edges,)
            batch: Batch assignment for nodes (num_nodes,)

        Returns:
            Tuple of (predictions, uncertainties)
        """
        # Input projection
        h = self.input_proj(x)

        # GNN layers
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h_new = layer(h, edge_index)
            h_new = norm(h_new)
            h_new = F.elu(h_new)

            # Residual connection (if dimensions match)
            if self.config.residual and h.shape == h_new.shape:
                h = h + h_new
            else:
                h = h_new

        # Graph-level pooling
        if batch is not None:
            h = global_mean_pool(h, batch)
        else:
            # Single graph - pool all nodes
            h = h.mean(dim=0, keepdim=True)

        # Predictions
        pred = self.pred_head(h)
        uncertainty = self.uncertainty_head(h)

        return pred, uncertainty

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        num_samples: int = 30,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict with MC dropout uncertainty estimation.

        Args:
            num_samples: Number of stochastic forward passes

        Returns:
            Tuple of (mean_prediction, epistemic_uncertainty, aleatoric_uncertainty)
        """
        self.train()  # Enable dropout

        predictions = []
        aleatoric = []

        with torch.no_grad():
            for _ in range(num_samples):
                pred, unc = self.forward(x, edge_index, edge_weight, batch)
                predictions.append(pred)
                aleatoric.append(unc)

        predictions = torch.stack(predictions)
        aleatoric = torch.stack(aleatoric)

        mean_pred = predictions.mean(dim=0)
        epistemic_unc = predictions.std(dim=0)
        aleatoric_unc = aleatoric.mean(dim=0)

        self.eval()
        return mean_pred, epistemic_unc, aleatoric_unc


class GraphDataProcessor:
    """
    Converts social graphs to PyTorch Geometric format.
    """

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self._node_to_idx: dict[str, int] = {}

    def process_graph(
        self,
        nodes: list[dict],
        edges: list[dict],
        target_node_id: Optional[str] = None,
    ) -> Data:
        """
        Convert graph data to PyTorch Geometric Data object.

        Args:
            nodes: List of node dicts with 'id' and 'features'
            edges: List of edge dicts with 'source', 'target', 'weight'
            target_node_id: Optional target node for prediction

        Returns:
            PyG Data object
        """
        # Build node index
        self._node_to_idx = {node["id"]: i for i, node in enumerate(nodes)}

        # Node features
        x = torch.zeros(len(nodes), self.feature_dim)
        for i, node in enumerate(nodes):
            features = node.get("features", {})
            if isinstance(features, dict):
                feat_vec = self._dict_to_vector(features)
            elif isinstance(features, (list, np.ndarray)):
                feat_vec = np.array(features)[:self.feature_dim]
            else:
                feat_vec = np.zeros(self.feature_dim)

            x[i, :len(feat_vec)] = torch.tensor(feat_vec, dtype=torch.float)

        # Edges
        edge_list = []
        edge_weights = []

        for edge in edges:
            src_idx = self._node_to_idx.get(edge["source"])
            tgt_idx = self._node_to_idx.get(edge["target"])

            if src_idx is not None and tgt_idx is not None:
                edge_list.append([src_idx, tgt_idx])
                edge_weights.append(edge.get("weight", 1.0))

        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t()
            edge_weight = torch.tensor(edge_weights, dtype=torch.float)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_weight = torch.zeros(0)

        # Target node mask
        y = None
        target_mask = None
        if target_node_id and target_node_id in self._node_to_idx:
            target_idx = self._node_to_idx[target_node_id]
            target_mask = torch.zeros(len(nodes), dtype=torch.bool)
            target_mask[target_idx] = True

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_weight.unsqueeze(-1),
            y=y,
            target_mask=target_mask,
        )

    def _dict_to_vector(self, features: dict) -> np.ndarray:
        """Convert feature dict to vector."""
        values = []
        for key in sorted(features.keys()):
            val = features[key]
            if isinstance(val, bool):
                values.append(float(val))
            elif isinstance(val, (int, float)):
                values.append(float(val))
        return np.array(values)

    def batch_graphs(self, graphs: list[Data]) -> Batch:
        """Batch multiple graphs for efficient processing."""
        return Batch.from_data_list(graphs)


def create_gnn_model(config: Optional[GNNConfig] = None) -> ViralityGNN:
    """Factory function to create GNN model."""
    if not HAS_TORCH or not HAS_PYG:
        raise ImportError(
            "PyTorch and PyTorch Geometric required. "
            "Install with: pip install torch torch-geometric"
        )

    config = config or GNNConfig()
    return ViralityGNN(config)
