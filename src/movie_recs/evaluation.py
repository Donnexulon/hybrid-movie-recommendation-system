from __future__ import annotations

import math

import pandas as pd

from .metrics import catalog_coverage, ranking_metrics
from .model import HybridRecommender


def evaluate(model: HybridRecommender, held_out: pd.DataFrame, k: int = 10) -> dict[str, float | int]:
    targets = {int(row.user_id): int(row.movie_id) for row in held_out.itertuples(index=False)}
    recommendations = {user_id: model.recommend_for_user(user_id, k=k) for user_id in targets}
    metrics = ranking_metrics(recommendations, targets, k=k)
    metrics["catalog_coverage"] = catalog_coverage(recommendations.values(), len(model.movie_ids))
    total_positive_events = float(model.item_counts.sum())
    positive_counts = {int(movie_id): float(count) for movie_id, count in zip(model.movie_ids, model.item_counts)}
    novelty_values = [
        -math.log2(max(positive_counts.get(movie_id, 0.0) / total_positive_events, 1e-8))
        for ranked in recommendations.values()
        for movie_id in ranked
    ]
    metrics["mean_novelty"] = float(sum(novelty_values) / len(novelty_values)) if novelty_values else 0.0
    metrics["users_evaluated"] = len(targets)
    return metrics
