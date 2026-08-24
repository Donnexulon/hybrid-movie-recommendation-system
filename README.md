# Hybrid Movie Recommendation System

A reproducible local recommender-system experiment that combines item-item collaborative filtering, genre affinity, and a popularity fallback. It uses validation data to choose a ranking policy, then evaluates that fixed policy once on a locked temporal test split.

The Streamlit interface is a local demonstration: chosen films are kept only in the browser session and outputs are recommendations, not claims about a real user's satisfaction.

## Verified release result

The validation-selected Item-KNN policy was refit on 994,169 development interactions and evaluated once on 6,040 chronologically held-out interactions:

| Locked-test metric | Result |
| --- | ---: |
| Recall@10 | 0.0470 |
| NDCG@10 | 0.0243 |
| MRR@10 | 0.0175 |
| Catalog coverage | 9.48% |
| Mean novelty | 8.45 bits |

The selected policy was Item-KNN: it won validation NDCG@10 (0.0281) against popularity (0.0207) and the configured hybrid scorer (0.0274). These are deliberately strict offline results with one future interaction held out per user; they are not production or satisfaction claims. Full machine-readable report: [results/release.json](results/release.json).

## What it demonstrates

- Temporal, per-user leave-last-two-out splitting to prevent future-interaction leakage.
- Three ranking candidates: popularity, item-item collaborative filtering, and a hybrid scorer.
- Validation-only model selection by NDCG@10.
- Locked-test Recall@10, NDCG@10, MRR@10, catalog coverage, and novelty.
- A small explanation layer based on shared genres.

## Architecture

```text
ratings + movie genres -> temporal split -> candidate ranking policies
                                           |
                                     validation NDCG@10
                                           |
                                refit train + validation
                                           |
                                  locked test + local app
```

More detail: [architecture](docs/architecture.md).

## Local demo

Choose a small set of films you enjoyed; the app excludes those choices and returns ranked recommendations with a concise genre-overlap explanation. These two example sessions show distinct preference profiles using the same locally trained release artifact.

| Action / science-fiction profile | Family / animation profile |
| --- | --- |
| ![Action and science-fiction recommendations](docs/images/action-recommendations.png) | ![Family and animation recommendations](docs/images/family-recommendations.png) |

The recommendations reflect historical MovieLens 1M interactions, whose films date no later than 2000.

## Setup

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

## Reproduce a release

```powershell
movie-recs download-data --output data\raw
movie-recs prepare-data --raw data\raw\ml-1m --output data\prepared-v1
movie-recs train --data data\prepared-v1 --output models\selection-v1
movie-recs release --data data\prepared-v1 --selection models\selection-v1\selection.json --model models\release-v1\model.pkl --report results\release.json
movie-recs app --model models\release-v1\model.pkl
```

The last command opens the local Streamlit application.

## Evaluation protocol

For every user, their final historical interaction becomes the locked test target and the preceding interaction becomes the validation target. Training interactions always happen earlier in time. Candidate selection uses only validation NDCG@10; final test results must not affect the choice.

Each user has one relevant held-out film, so Recall@10 is the fraction of users whose target appears in the top ten. Coverage measures how much of the catalog is surfaced; novelty rewards recommendations that are not solely the most popular items. These are offline proxies, not evidence of production impact or user satisfaction.

## Data, license, and citation

This project downloads but does not redistribute MovieLens 1M. The stable dataset contains one million ratings from 6,000 users and approximately 4,000 movies. Review the dataset README and terms before use. [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

Suggested citation:

> Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS, 5(4).

## Development checks

```powershell
ruff check src tests
pytest -q
movie-recs --help
```

## Limitations

- MovieLens ratings are historical and may not represent current taste.
- Genre-only content signals are intentionally simple; this is not a production retrieval stack.
- Offline ranking metrics do not measure engagement, satisfaction, or business impact.
- The app does not implement authentication, persistence, or online learning.
