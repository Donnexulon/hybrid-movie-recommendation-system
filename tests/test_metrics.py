from movie_recs.metrics import catalog_coverage, ranking_metrics


def test_ranking_metrics_with_one_target_per_user():
    metrics = ranking_metrics({1: [3, 2], 2: [4, 5]}, {1: 2, 2: 6}, k=2)
    assert metrics["recall_at_2"] == 0.5
    assert metrics["mrr_at_2"] == 0.25
    assert round(metrics["ndcg_at_2"], 4) == 0.3155


def test_catalog_coverage():
    assert catalog_coverage([[1, 2], [2, 3]], catalog_size=6) == 0.5

