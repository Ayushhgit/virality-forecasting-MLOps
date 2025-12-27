"""
Influence scoring algorithms for social graphs.

Design Decisions:
- Implements multiple influence metrics for robustness
- Supports personalized influence relative to topics/content
- Efficient incremental updates for streaming
- Handles disconnected components gracefully
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np

from graph.build_graph import SocialGraph

logger = logging.getLogger(__name__)


@dataclass
class InfluenceScores:
    """Container for computed influence metrics."""
    node_id: str

    # Core metrics
    pagerank: float = 0.0
    personalized_pagerank: float = 0.0
    authority_score: float = 0.0  # HITS authority
    hub_score: float = 0.0        # HITS hub

    # Degree-based
    in_degree: int = 0
    out_degree: int = 0
    weighted_in_degree: float = 0.0
    weighted_out_degree: float = 0.0

    # Centrality
    betweenness_centrality: float = 0.0
    closeness_centrality: float = 0.0
    eigenvector_centrality: float = 0.0

    # Clustering
    clustering_coefficient: float = 0.0

    # Derived
    influence_score: float = 0.0  # Combined score

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return {
            "pagerank": self.pagerank,
            "personalized_pagerank": self.personalized_pagerank,
            "authority_score": self.authority_score,
            "hub_score": self.hub_score,
            "in_degree": float(self.in_degree),
            "out_degree": float(self.out_degree),
            "weighted_in_degree": self.weighted_in_degree,
            "weighted_out_degree": self.weighted_out_degree,
            "betweenness_centrality": self.betweenness_centrality,
            "closeness_centrality": self.closeness_centrality,
            "eigenvector_centrality": self.eigenvector_centrality,
            "clustering_coefficient": self.clustering_coefficient,
            "influence_score": self.influence_score,
        }


class InfluenceScorer:
    """
    Computes influence scores for nodes in a social graph.

    Implements:
    - PageRank (standard and personalized)
    - HITS (Hyperlink-Induced Topic Search)
    - Various centrality measures
    """

    def __init__(
        self,
        damping_factor: float = 0.85,
        max_iterations: int = 100,
        convergence_threshold: float = 1e-6,
    ):
        """
        Initialize influence scorer.

        Args:
            damping_factor: PageRank damping factor (typical: 0.85)
            max_iterations: Maximum iterations for iterative algorithms
            convergence_threshold: Convergence criterion
        """
        self.damping = damping_factor
        self.max_iter = max_iterations
        self.threshold = convergence_threshold

        # Cached scores
        self._pagerank_cache: dict[str, float] = {}
        self._hits_cache: dict[str, tuple[float, float]] = {}

    def compute_pagerank(
        self,
        graph: SocialGraph,
        personalization: Optional[dict[str, float]] = None,
    ) -> dict[str, float]:
        """
        Compute PageRank scores for all nodes.

        Args:
            graph: The social graph
            personalization: Optional personalization vector (node_id -> weight)

        Returns:
            Dict mapping node_id to PageRank score
        """
        nodes = graph.node_ids()
        n = len(nodes)

        if n == 0:
            return {}

        node_to_idx = {node: i for i, node in enumerate(nodes)}
        idx_to_node = {i: node for i, node in enumerate(nodes)}

        # Initialize scores
        if personalization:
            # Normalize personalization vector
            total = sum(personalization.values())
            scores = np.array([
                personalization.get(node, 0.0) / total
                for node in nodes
            ])
        else:
            scores = np.ones(n) / n

        # Build transition matrix (sparse-ish)
        out_weights = np.zeros(n)
        for i, node in enumerate(nodes):
            out_weights[i] = graph.weighted_out_degree(node)

        # Power iteration
        for iteration in range(self.max_iter):
            new_scores = np.zeros(n)

            # Dangling node contribution
            dangling_sum = 0.0
            for i, node in enumerate(nodes):
                if out_weights[i] < 1e-10:
                    dangling_sum += scores[i]

            # Distribute dangling mass uniformly (or by personalization)
            if personalization:
                dangling_contrib = np.array([
                    personalization.get(nodes[i], 0.0) / sum(personalization.values())
                    for i in range(n)
                ]) * dangling_sum
            else:
                dangling_contrib = np.ones(n) * dangling_sum / n

            # PageRank update
            for i, node in enumerate(nodes):
                # Incoming contributions
                incoming = 0.0
                for source, weight in graph.get_neighbors(node, direction="incoming"):
                    if source in node_to_idx:
                        j = node_to_idx[source]
                        if out_weights[j] > 0:
                            incoming += scores[j] * weight / out_weights[j]

                # PageRank formula
                if personalization:
                    teleport = personalization.get(node, 0.0) / sum(personalization.values())
                else:
                    teleport = 1.0 / n

                new_scores[i] = (
                    (1 - self.damping) * teleport +
                    self.damping * (incoming + dangling_contrib[i])
                )

            # Check convergence
            diff = np.abs(new_scores - scores).sum()
            scores = new_scores

            if diff < self.threshold:
                logger.debug(f"PageRank converged in {iteration + 1} iterations")
                break

        # Normalize
        scores = scores / scores.sum()

        result = {nodes[i]: float(scores[i]) for i in range(n)}
        self._pagerank_cache = result
        return result

    def compute_hits(
        self,
        graph: SocialGraph,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """
        Compute HITS (Hyperlink-Induced Topic Search) scores.

        Returns:
            Tuple of (authority_scores, hub_scores)
        """
        nodes = graph.node_ids()
        n = len(nodes)

        if n == 0:
            return {}, {}

        node_to_idx = {node: i for i, node in enumerate(nodes)}

        # Initialize
        auth = np.ones(n)
        hub = np.ones(n)

        for iteration in range(self.max_iter):
            # Update authority scores
            new_auth = np.zeros(n)
            for i, node in enumerate(nodes):
                for source, weight in graph.get_neighbors(node, direction="incoming"):
                    if source in node_to_idx:
                        j = node_to_idx[source]
                        new_auth[i] += hub[j] * weight

            # Update hub scores
            new_hub = np.zeros(n)
            for i, node in enumerate(nodes):
                for target, weight in graph.get_neighbors(node, direction="outgoing"):
                    if target in node_to_idx:
                        j = node_to_idx[target]
                        new_hub[i] += auth[j] * weight

            # Normalize
            auth_norm = np.linalg.norm(new_auth)
            hub_norm = np.linalg.norm(new_hub)

            if auth_norm > 0:
                new_auth = new_auth / auth_norm
            if hub_norm > 0:
                new_hub = new_hub / hub_norm

            # Check convergence
            auth_diff = np.abs(new_auth - auth).sum()
            hub_diff = np.abs(new_hub - hub).sum()

            auth = new_auth
            hub = new_hub

            if auth_diff < self.threshold and hub_diff < self.threshold:
                logger.debug(f"HITS converged in {iteration + 1} iterations")
                break

        authority_scores = {nodes[i]: float(auth[i]) for i in range(n)}
        hub_scores = {nodes[i]: float(hub[i]) for i in range(n)}

        self._hits_cache = {
            node: (authority_scores[node], hub_scores[node])
            for node in nodes
        }

        return authority_scores, hub_scores

    def compute_clustering_coefficient(
        self,
        graph: SocialGraph,
        node_id: str,
    ) -> float:
        """
        Compute local clustering coefficient for a node.

        Measures how connected the node's neighbors are to each other.
        """
        neighbors = [n for n, _ in graph.get_neighbors(node_id, direction="both")]
        k = len(neighbors)

        if k < 2:
            return 0.0

        # Count edges between neighbors
        neighbor_set = set(neighbors)
        edges_between = 0

        for neighbor in neighbors:
            for target, _ in graph.get_neighbors(neighbor, direction="outgoing"):
                if target in neighbor_set and target != neighbor:
                    edges_between += 1

        # Maximum possible edges
        max_edges = k * (k - 1)  # Directed graph

        if max_edges == 0:
            return 0.0

        return edges_between / max_edges

    def compute_all_scores(
        self,
        graph: SocialGraph,
        personalization: Optional[dict[str, float]] = None,
    ) -> dict[str, InfluenceScores]:
        """
        Compute all influence metrics for all nodes.

        Args:
            graph: The social graph
            personalization: Optional personalization for PageRank

        Returns:
            Dict mapping node_id to InfluenceScores
        """
        nodes = graph.node_ids()

        if not nodes:
            return {}

        # Compute global metrics
        pagerank = self.compute_pagerank(graph)
        personalized_pr = self.compute_pagerank(graph, personalization) if personalization else pagerank
        auth_scores, hub_scores = self.compute_hits(graph)

        results = {}

        for node_id in nodes:
            scores = InfluenceScores(node_id=node_id)

            # PageRank
            scores.pagerank = pagerank.get(node_id, 0.0)
            scores.personalized_pagerank = personalized_pr.get(node_id, 0.0)

            # HITS
            scores.authority_score = auth_scores.get(node_id, 0.0)
            scores.hub_score = hub_scores.get(node_id, 0.0)

            # Degree
            scores.in_degree = graph.in_degree(node_id)
            scores.out_degree = graph.out_degree(node_id)
            scores.weighted_in_degree = graph.weighted_in_degree(node_id)
            scores.weighted_out_degree = graph.weighted_out_degree(node_id)

            # Clustering
            scores.clustering_coefficient = self.compute_clustering_coefficient(graph, node_id)

            # Combined influence score (weighted combination)
            scores.influence_score = self._compute_combined_score(scores)

            results[node_id] = scores

        return results

    def _compute_combined_score(self, scores: InfluenceScores) -> float:
        """
        Compute combined influence score from individual metrics.

        Uses weighted geometric mean for robustness.
        """
        components = [
            (scores.pagerank, 0.3),
            (scores.authority_score, 0.25),
            (min(scores.in_degree / 1000, 1.0), 0.2),  # Normalized degree
            (scores.hub_score, 0.15),
            (scores.clustering_coefficient, 0.1),
        ]

        # Geometric mean with small epsilon for stability
        log_sum = 0.0
        weight_sum = 0.0

        for value, weight in components:
            if value > 0:
                log_sum += weight * np.log(value + 1e-10)
                weight_sum += weight

        if weight_sum > 0:
            return np.exp(log_sum / weight_sum)
        return 0.0

    def get_top_influencers(
        self,
        graph: SocialGraph,
        top_k: int = 100,
        metric: str = "influence_score",
    ) -> list[tuple[str, float]]:
        """
        Get top K influencers by specified metric.

        Args:
            graph: The social graph
            top_k: Number of top influencers to return
            metric: Which metric to rank by

        Returns:
            List of (node_id, score) tuples, sorted descending
        """
        all_scores = self.compute_all_scores(graph)

        scored = []
        for node_id, scores in all_scores.items():
            score_dict = scores.to_dict()
            if metric in score_dict:
                scored.append((node_id, score_dict[metric]))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_node_influence(
        self,
        graph: SocialGraph,
        node_id: str,
    ) -> Optional[InfluenceScores]:
        """Get influence scores for a single node."""
        all_scores = self.compute_all_scores(graph)
        return all_scores.get(node_id)
