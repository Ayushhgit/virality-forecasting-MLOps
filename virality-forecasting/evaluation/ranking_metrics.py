"""
Ranking metrics for virality prediction evaluation.

Evaluates how well the model ranks content by predicted virality.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class RankingResult:
    """Ranking evaluation results."""
    ndcg_10: float
    ndcg_50: float
    ndcg_100: float
    map_score: float  # Mean Average Precision
    mrr: float        # Mean Reciprocal Rank
    precision_at_10: float
    precision_at_50: float
    recall_at_50: float
    lift_at_10: float


def compute_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    viral_threshold_percentile: float = 90.0,
) -> RankingResult:
    """
    Compute ranking metrics.

    Args:
        y_true: True engagement values
        y_pred: Predicted scores
        viral_threshold_percentile: Percentile for viral classification

    Returns:
        RankingResult with all metrics
    """
    n = len(y_true)

    # Guard against empty arrays
    if n == 0:
        return RankingResult(
            ndcg_10=0.0, ndcg_50=0.0, ndcg_100=0.0,
            map_score=0.0, mrr=0.0,
            precision_at_10=0.0, precision_at_50=0.0,
            recall_at_50=0.0, lift_at_10=0.0,
        )

    # Rank by prediction (descending)
    pred_ranks = np.argsort(y_pred)[::-1]
    true_ranks = np.argsort(y_true)[::-1]

    # Viral threshold
    threshold = np.percentile(y_true, viral_threshold_percentile)
    is_viral = y_true >= threshold

    # NDCG
    ndcg_10 = _ndcg(y_true, y_pred, 10)
    ndcg_50 = _ndcg(y_true, y_pred, 50)
    ndcg_100 = _ndcg(y_true, y_pred, min(100, n))

    # MAP
    map_score = _average_precision(is_viral, y_pred)

    # MRR
    mrr = _mean_reciprocal_rank(is_viral, y_pred)

    # Precision at K
    precision_10 = _precision_at_k(is_viral, y_pred, 10)
    precision_50 = _precision_at_k(is_viral, y_pred, 50)

    # Recall at 50
    top_50_idx = pred_ranks[:50]
    recall_50 = is_viral[top_50_idx].sum() / (is_viral.sum() + 1e-8)

    # Lift at 10
    top_10_idx = pred_ranks[:10]
    top_10_actual_mean = y_true[top_10_idx].mean()
    baseline_mean = y_true.mean()
    lift_10 = top_10_actual_mean / (baseline_mean + 1e-8)

    return RankingResult(
        ndcg_10=ndcg_10,
        ndcg_50=ndcg_50,
        ndcg_100=ndcg_100,
        map_score=map_score,
        mrr=mrr,
        precision_at_10=precision_10,
        precision_at_50=precision_50,
        recall_at_50=recall_50,
        lift_at_10=lift_10,
    )


def _ndcg(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Compute NDCG@k."""
    pred_order = np.argsort(y_pred)[::-1][:k]
    ideal_order = np.argsort(y_true)[::-1][:k]

    def dcg(order):
        gains = y_true[order]
        discounts = np.log2(np.arange(2, len(order) + 2))
        return np.sum(gains / discounts)

    dcg_score = dcg(pred_order)
    idcg_score = dcg(ideal_order)

    return dcg_score / (idcg_score + 1e-8)


def _average_precision(is_relevant: np.ndarray, scores: np.ndarray) -> float:
    """Compute Average Precision."""
    order = np.argsort(scores)[::-1]
    is_relevant_sorted = is_relevant[order]

    precisions = []
    relevant_count = 0

    for i, rel in enumerate(is_relevant_sorted):
        if rel:
            relevant_count += 1
            precisions.append(relevant_count / (i + 1))

    return np.mean(precisions) if precisions else 0.0


def _mean_reciprocal_rank(is_relevant: np.ndarray, scores: np.ndarray) -> float:
    """Compute Mean Reciprocal Rank."""
    order = np.argsort(scores)[::-1]

    for i, idx in enumerate(order):
        if is_relevant[idx]:
            return 1.0 / (i + 1)

    return 0.0


def _precision_at_k(is_relevant: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Compute Precision@k."""
    top_k = np.argsort(scores)[::-1][:k]
    return is_relevant[top_k].mean()
