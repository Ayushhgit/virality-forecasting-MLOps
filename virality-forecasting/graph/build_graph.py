"""
Graph construction for social network analysis.

Design Decisions:
- Builds interaction graphs from engagement events
- Supports both user-user and user-content graphs
- Edge weights reflect interaction strength and recency
- Incremental updates for streaming scenarios
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterator, Optional

import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

logger = logging.getLogger(__name__)


@dataclass
class Edge:
    """Represents an edge in the social graph."""
    source: str
    target: str
    weight: float
    edge_type: str  # 'follow', 'engage', 'reply', 'share'
    timestamp: datetime
    metadata: dict = field(default_factory=dict)


@dataclass
class Node:
    """Represents a node in the social graph."""
    node_id: str
    node_type: str  # 'user', 'content'
    features: dict = field(default_factory=dict)
    created_at: Optional[datetime] = None


class SocialGraph:
    """
    In-memory social graph representation.

    Optimized for:
    - Fast neighbor lookups
    - Incremental edge updates
    - Temporal filtering
    """

    def __init__(self):
        # Adjacency lists: node -> [(neighbor, weight, edge_type, timestamp)]
        self._outgoing: dict[str, list[tuple[str, float, str, datetime]]] = defaultdict(list)
        self._incoming: dict[str, list[tuple[str, float, str, datetime]]] = defaultdict(list)

        # Node storage
        self._nodes: dict[str, Node] = {}

        # Edge count for stats
        self._edge_count = 0

    def add_node(self, node: Node) -> None:
        """Add or update a node."""
        self._nodes[node.node_id] = node

    def add_edge(self, edge: Edge) -> None:
        """Add an edge to the graph."""
        # Ensure nodes exist
        if edge.source not in self._nodes:
            self._nodes[edge.source] = Node(node_id=edge.source, node_type="user")
        if edge.target not in self._nodes:
            self._nodes[edge.target] = Node(node_id=edge.target, node_type="user")

        # Add to adjacency lists
        self._outgoing[edge.source].append(
            (edge.target, edge.weight, edge.edge_type, edge.timestamp)
        )
        self._incoming[edge.target].append(
            (edge.source, edge.weight, edge.edge_type, edge.timestamp)
        )
        self._edge_count += 1

    def get_neighbors(
        self,
        node_id: str,
        direction: str = "outgoing",
        min_weight: float = 0.0,
        after: Optional[datetime] = None,
    ) -> list[tuple[str, float]]:
        """
        Get neighbors of a node.

        Args:
            node_id: Node to get neighbors for
            direction: 'outgoing', 'incoming', or 'both'
            min_weight: Minimum edge weight
            after: Only include edges after this time

        Returns:
            List of (neighbor_id, weight) tuples
        """
        neighbors = []

        if direction in ("outgoing", "both"):
            for target, weight, _, timestamp in self._outgoing.get(node_id, []):
                if weight >= min_weight and (after is None or timestamp >= after):
                    neighbors.append((target, weight))

        if direction in ("incoming", "both"):
            for source, weight, _, timestamp in self._incoming.get(node_id, []):
                if weight >= min_weight and (after is None or timestamp >= after):
                    neighbors.append((source, weight))

        return neighbors

    def get_node(self, node_id: str) -> Optional[Node]:
        """Get a node by ID."""
        return self._nodes.get(node_id)

    def has_node(self, node_id: str) -> bool:
        """Check if node exists."""
        return node_id in self._nodes

    def num_nodes(self) -> int:
        """Return number of nodes."""
        return len(self._nodes)

    def num_edges(self) -> int:
        """Return number of edges."""
        return self._edge_count

    def in_degree(self, node_id: str) -> int:
        """Get incoming edge count."""
        return len(self._incoming.get(node_id, []))

    def out_degree(self, node_id: str) -> int:
        """Get outgoing edge count."""
        return len(self._outgoing.get(node_id, []))

    def weighted_in_degree(self, node_id: str) -> float:
        """Get sum of incoming edge weights."""
        return sum(w for _, w, _, _ in self._incoming.get(node_id, []))

    def weighted_out_degree(self, node_id: str) -> float:
        """Get sum of outgoing edge weights."""
        return sum(w for _, w, _, _ in self._outgoing.get(node_id, []))

    def nodes(self) -> Iterator[Node]:
        """Iterate over all nodes."""
        return iter(self._nodes.values())

    def node_ids(self) -> list[str]:
        """Get all node IDs."""
        return list(self._nodes.keys())

    def to_networkx(self) -> "nx.DiGraph":
        """Convert to NetworkX graph for algorithm compatibility."""
        if not HAS_NETWORKX:
            raise ImportError("networkx required for this operation")

        G = nx.DiGraph()

        for node in self._nodes.values():
            G.add_node(node.node_id, **node.features, node_type=node.node_type)

        for source, edges in self._outgoing.items():
            for target, weight, edge_type, timestamp in edges:
                G.add_edge(
                    source, target,
                    weight=weight,
                    edge_type=edge_type,
                    timestamp=timestamp,
                )

        return G

    def subgraph(self, node_ids: set[str]) -> "SocialGraph":
        """Extract subgraph containing only specified nodes."""
        sub = SocialGraph()

        for node_id in node_ids:
            if node_id in self._nodes:
                sub.add_node(self._nodes[node_id])

        for source in node_ids:
            for target, weight, edge_type, timestamp in self._outgoing.get(source, []):
                if target in node_ids:
                    sub.add_edge(Edge(
                        source=source,
                        target=target,
                        weight=weight,
                        edge_type=edge_type,
                        timestamp=timestamp,
                    ))

        return sub

    def prune_old_edges(self, before: datetime) -> int:
        """Remove edges older than specified time."""
        removed = 0

        for node_id in list(self._outgoing.keys()):
            old_edges = self._outgoing[node_id]
            new_edges = [(t, w, et, ts) for t, w, et, ts in old_edges if ts >= before]
            removed += len(old_edges) - len(new_edges)
            self._outgoing[node_id] = new_edges

        for node_id in list(self._incoming.keys()):
            old_edges = self._incoming[node_id]
            new_edges = [(s, w, et, ts) for s, w, et, ts in old_edges if ts >= before]
            self._incoming[node_id] = new_edges

        self._edge_count -= removed
        return removed


class GraphBuilder:
    """
    Builds social graphs from engagement events.

    Supports multiple graph types:
    - User-User: Based on interactions (replies, mentions, follows)
    - User-Content: Based on engagement (likes, shares, comments)
    - Content-Content: Based on co-engagement patterns
    """

    def __init__(
        self,
        min_interaction_weight: float = 0.1,
        max_edges_per_node: int = 500,
        temporal_decay_hours: float = 72.0,
    ):
        """
        Initialize graph builder.

        Args:
            min_interaction_weight: Minimum weight to create an edge
            max_edges_per_node: Maximum outgoing edges per node
            temporal_decay_hours: Half-life for temporal decay
        """
        self.min_weight = min_interaction_weight
        self.max_edges = max_edges_per_node
        self.decay_hours = temporal_decay_hours

        # Interaction weights by type
        self.interaction_weights = {
            "reply": 3.0,
            "retweet": 2.5,
            "share": 2.5,
            "quote": 2.0,
            "mention": 1.5,
            "like": 1.0,
            "follow": 5.0,
        }

    def build_user_interaction_graph(
        self,
        interactions: list[dict],
        reference_time: Optional[datetime] = None,
    ) -> SocialGraph:
        """
        Build user-user interaction graph.

        Args:
            interactions: List of interaction dicts with keys:
                - source_user: User performing action
                - target_user: User receiving action
                - interaction_type: Type of interaction
                - timestamp: When interaction occurred
                - weight: Optional custom weight
            reference_time: Time for temporal decay calculation

        Returns:
            SocialGraph of user interactions
        """
        reference_time = reference_time or datetime.now(timezone.utc)
        graph = SocialGraph()

        # Aggregate interactions between user pairs
        edge_aggregates: dict[tuple[str, str], list[tuple[float, datetime, str]]] = defaultdict(list)

        for interaction in interactions:
            source = interaction["source_user"]
            target = interaction["target_user"]
            int_type = interaction.get("interaction_type", "engage")
            timestamp = interaction["timestamp"]

            # Base weight from interaction type
            base_weight = self.interaction_weights.get(int_type, 1.0)
            custom_weight = interaction.get("weight", 1.0)
            weight = base_weight * custom_weight

            # Apply temporal decay
            age_hours = (reference_time - timestamp).total_seconds() / 3600
            decay = 0.5 ** (age_hours / self.decay_hours)
            decayed_weight = weight * decay

            edge_aggregates[(source, target)].append((decayed_weight, timestamp, int_type))

        # Create edges with aggregated weights
        for (source, target), weights_list in edge_aggregates.items():
            total_weight = sum(w for w, _, _ in weights_list)

            if total_weight >= self.min_weight:
                # Use most recent timestamp
                latest_ts = max(ts for _, ts, _ in weights_list)
                # Use most common interaction type
                int_types = [it for _, _, it in weights_list]
                main_type = max(set(int_types), key=int_types.count)

                graph.add_edge(Edge(
                    source=source,
                    target=target,
                    weight=total_weight,
                    edge_type=main_type,
                    timestamp=latest_ts,
                ))

        # Prune nodes with too many edges
        self._prune_high_degree_nodes(graph)

        logger.info(f"Built user graph: {graph.num_nodes()} nodes, {graph.num_edges()} edges")
        return graph

    def build_user_content_graph(
        self,
        engagements: list[dict],
        reference_time: Optional[datetime] = None,
    ) -> SocialGraph:
        """
        Build bipartite user-content graph.

        Args:
            engagements: List of engagement dicts with keys:
                - user_id: User performing engagement
                - content_id: Content being engaged with
                - engagement_type: Type of engagement
                - timestamp: When engagement occurred

        Returns:
            SocialGraph with user and content nodes
        """
        reference_time = reference_time or datetime.now(timezone.utc)
        graph = SocialGraph()

        for engagement in engagements:
            user_id = engagement["user_id"]
            content_id = engagement["content_id"]
            eng_type = engagement.get("engagement_type", "engage")
            timestamp = engagement["timestamp"]

            # Add nodes with types
            if not graph.has_node(user_id):
                graph.add_node(Node(node_id=user_id, node_type="user"))
            if not graph.has_node(content_id):
                graph.add_node(Node(node_id=content_id, node_type="content"))

            # Weight by engagement type
            weight = self.interaction_weights.get(eng_type, 1.0)

            # Apply temporal decay
            age_hours = (reference_time - timestamp).total_seconds() / 3600
            decay = 0.5 ** (age_hours / self.decay_hours)
            decayed_weight = weight * decay

            if decayed_weight >= self.min_weight:
                graph.add_edge(Edge(
                    source=user_id,
                    target=content_id,
                    weight=decayed_weight,
                    edge_type=eng_type,
                    timestamp=timestamp,
                ))

        return graph

    def build_content_similarity_graph(
        self,
        engagements: list[dict],
        min_co_engagers: int = 3,
    ) -> SocialGraph:
        """
        Build content-content graph based on co-engagement.

        Two content items are connected if they share engagers.

        Args:
            engagements: List of user-content engagements
            min_co_engagers: Minimum shared users to create edge

        Returns:
            SocialGraph of content similarities
        """
        graph = SocialGraph()

        # Build content -> users mapping
        content_users: dict[str, set[str]] = defaultdict(set)
        for eng in engagements:
            content_users[eng["content_id"]].add(eng["user_id"])

        content_ids = list(content_users.keys())

        # Compute pairwise similarities
        for i, content_a in enumerate(content_ids):
            users_a = content_users[content_a]
            graph.add_node(Node(node_id=content_a, node_type="content"))

            for content_b in content_ids[i+1:]:
                users_b = content_users[content_b]

                # Jaccard similarity
                intersection = len(users_a & users_b)

                if intersection >= min_co_engagers:
                    union = len(users_a | users_b)
                    similarity = intersection / union if union > 0 else 0

                    if similarity >= self.min_weight:
                        # Add bidirectional edges
                        graph.add_edge(Edge(
                            source=content_a,
                            target=content_b,
                            weight=similarity,
                            edge_type="similar",
                            timestamp=datetime.now(timezone.utc),
                        ))
                        graph.add_edge(Edge(
                            source=content_b,
                            target=content_a,
                            weight=similarity,
                            edge_type="similar",
                            timestamp=datetime.now(timezone.utc),
                        ))

        return graph

    def _prune_high_degree_nodes(self, graph: SocialGraph) -> None:
        """Prune edges from nodes with too many connections."""
        for node_id in graph.node_ids():
            edges = graph._outgoing.get(node_id, [])

            if len(edges) > self.max_edges:
                # Keep highest weight edges
                edges.sort(key=lambda x: x[1], reverse=True)
                graph._outgoing[node_id] = edges[:self.max_edges]

    def update_graph_incrementally(
        self,
        graph: SocialGraph,
        new_interactions: list[dict],
        reference_time: Optional[datetime] = None,
    ) -> None:
        """
        Update existing graph with new interactions.

        More efficient than rebuilding for streaming scenarios.
        """
        reference_time = reference_time or datetime.now(timezone.utc)

        for interaction in new_interactions:
            source = interaction["source_user"]
            target = interaction["target_user"]
            int_type = interaction.get("interaction_type", "engage")
            timestamp = interaction["timestamp"]

            weight = self.interaction_weights.get(int_type, 1.0)
            age_hours = (reference_time - timestamp).total_seconds() / 3600
            decay = 0.5 ** (age_hours / self.decay_hours)
            decayed_weight = weight * decay

            if decayed_weight >= self.min_weight:
                graph.add_edge(Edge(
                    source=source,
                    target=target,
                    weight=decayed_weight,
                    edge_type=int_type,
                    timestamp=timestamp,
                ))
