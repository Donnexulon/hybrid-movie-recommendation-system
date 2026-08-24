from __future__ import annotations

import math
from collections.abc import Iterable


def ranking_metrics(recommendations: dict[int, list[int]], held_out: dict[int, int], k: int) -> dict[str, float]:
    """Compute metrics for one held-out item per eligible user."""
    if not held_out:
        raise ValueError("No held-out interactions supplied")
    hits = 0
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    for user_id, target in held_out.items():
        ranked = recommendations.get(user_id, [])[:k]
        if target in ranked:
            position = ranked.index(target) + 1
            hits += 1
            reciprocal_ranks.append(1 / position)
            ndcgs.append(1 / math.log2(position + 1))
        else:
            reciprocal_ranks.append(0.0)
            ndcgs.append(0.0)
    return {f"recall_at_{k}": hits / len(held_out), f"ndcg_at_{k}": sum(ndcgs) / len(ndcgs), f"mrr_at_{k}": sum(reciprocal_ranks) / len(reciprocal_ranks)}


def catalog_coverage(recommendations: Iterable[list[int]], catalog_size: int) -> float:
    surfaced = {movie_id for ranked in recommendations for movie_id in ranked}
    return len(surfaced) / catalog_size if catalog_size else 0.0

