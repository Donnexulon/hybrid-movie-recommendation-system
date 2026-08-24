# Release report: v1

## Protocol

- Dataset: MovieLens 1M.
- Split: for each user, final interaction = locked test; previous interaction = validation; all earlier interactions = train.
- Selection: popularity, Item-KNN, and the configured hybrid scorer were compared using validation NDCG@10 only.
- Refit: the validation-selected Item-KNN policy was refit on train plus validation before one locked-test evaluation.

## Validation selection

| Candidate | Recall@10 | NDCG@10 | MRR@10 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0422 | 0.0207 | 0.0143 | 4.61% |
| Item-KNN | 0.0565 | 0.0281 | 0.0196 | 9.61% |
| Hybrid | 0.0551 | 0.0274 | 0.0191 | 13.98% |

Item-KNN was selected because it had the highest validation NDCG@10.

## Locked temporal test

| Metric | Result |
| --- | ---: |
| Users evaluated | 6,040 |
| Recall@10 | 0.0470 |
| NDCG@10 | 0.0243 |
| MRR@10 | 0.0175 |
| Catalog coverage | 9.48% |
| Mean novelty | 8.45 bits |

The refit used 994,169 development interactions and the test split remained untouched until this evaluation. The exact source is [results/release.json](../results/release.json).

## Interpretation and limits

The recommendation task is intentionally strict: one chronological future interaction is relevant for each user. A hit means that this one item was included in the top ten recommendations. These offline metrics estimate historical relevance only; they do not demonstrate user satisfaction, engagement, or production impact.

