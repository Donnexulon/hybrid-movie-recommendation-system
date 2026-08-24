from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass(frozen=True)
class Candidate:
    name: str
    collaborative_weight: float
    content_weight: float
    popularity_weight: float


CANDIDATES = (
    Candidate("popularity", 0.0, 0.0, 1.0),
    Candidate("item_knn", 1.0, 0.0, 0.0),
    Candidate("hybrid", 0.65, 0.25, 0.10),
)


class HybridRecommender:
    """Item-item collaborative filtering, genre affinity, and popularity fallback."""

    def __init__(self, candidate: Candidate) -> None:
        self.candidate = candidate

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> HybridRecommender:
        required = {"user_id", "movie_id", "rating"}
        if not required.issubset(ratings.columns):
            raise ValueError(f"Ratings need columns: {sorted(required)}")
        self.movie_ids = np.sort(movies["movie_id"].unique())
        self.user_ids = np.sort(ratings["user_id"].unique())
        self.movie_to_index = {int(movie_id): index for index, movie_id in enumerate(self.movie_ids)}
        self.user_to_index = {int(user_id): index for index, user_id in enumerate(self.user_ids)}
        self.movies = movies.drop_duplicates("movie_id").set_index("movie_id").reindex(self.movie_ids).reset_index()

        positive = ratings.loc[ratings["rating"] >= 4.0, ["user_id", "movie_id"]]
        row = positive["user_id"].map(self.user_to_index).to_numpy()
        col = positive["movie_id"].map(self.movie_to_index).to_numpy()
        values = np.ones(len(positive), dtype=np.float32)
        self.positive_matrix = sparse.csr_matrix((values, (row, col)), shape=(len(self.user_ids), len(self.movie_ids)))
        self.seen_by_user = {
            int(user): set(group["movie_id"].astype(int)) for user, group in ratings.groupby("user_id")
        }

        self.item_counts = np.asarray(self.positive_matrix.sum(axis=0)).ravel()
        self.popularity = np.log1p(self.item_counts)
        self.popularity = self._normalise(self.popularity)

        genres = self.movies["genres"].fillna("(no genres listed)").str.split("|")
        self.genre_binarizer = MultiLabelBinarizer()
        self.genre_matrix = self.genre_binarizer.fit_transform(genres).astype(np.float32)
        self.genre_matrix = self._row_normalise(self.genre_matrix)

        # MovieLens 1M has roughly 4k items, so this dense 4k x 4k matrix is deliberate and inspectable.
        self.item_similarity = cosine_similarity(self.positive_matrix.T, dense_output=True).astype(np.float32)
        np.fill_diagonal(self.item_similarity, 0.0)
        return self

    @staticmethod
    def _normalise(values: np.ndarray) -> np.ndarray:
        maximum = float(np.max(values)) if len(values) else 0.0
        return values / maximum if maximum else np.zeros_like(values, dtype=np.float32)

    @staticmethod
    def _row_normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def _profile_from_movies(self, liked_movie_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        known_indices = [self.movie_to_index[movie_id] for movie_id in liked_movie_ids if movie_id in self.movie_to_index]
        preference = np.zeros(len(self.movie_ids), dtype=np.float32)
        if not known_indices:
            return preference, np.zeros(len(self.genre_binarizer.classes_), dtype=np.float32)
        preference[known_indices] = 1.0
        genre_profile = self.genre_matrix[known_indices].mean(axis=0)
        norm = np.linalg.norm(genre_profile)
        return preference, genre_profile / norm if norm else genre_profile

    def scores_for_liked_movies(self, liked_movie_ids: list[int]) -> np.ndarray:
        preference, genre_profile = self._profile_from_movies(liked_movie_ids)
        collaborative = self._normalise(self.item_similarity @ preference)
        content = self._normalise(self.genre_matrix @ genre_profile)
        return (
            self.candidate.collaborative_weight * collaborative
            + self.candidate.content_weight * content
            + self.candidate.popularity_weight * self.popularity
        )

    def recommend_from_liked_movies(self, liked_movie_ids: list[int], k: int = 10) -> list[int]:
        scores = self.scores_for_liked_movies(liked_movie_ids).copy()
        for movie_id in liked_movie_ids:
            index = self.movie_to_index.get(int(movie_id))
            if index is not None:
                scores[index] = -np.inf
        ranked = np.argsort(-scores)[:k]
        return [int(self.movie_ids[index]) for index in ranked if np.isfinite(scores[index])]

    def recommend_for_user(self, user_id: int, k: int = 10) -> list[int]:
        seen = list(self.seen_by_user.get(int(user_id), set()))
        return self.recommend_from_liked_movies(seen, k=k)

    def movie_rows(self, movie_ids: list[int]) -> pd.DataFrame:
        order = {movie_id: rank for rank, movie_id in enumerate(movie_ids)}
        rows = self.movies.loc[self.movies["movie_id"].isin(movie_ids)].copy()
        return rows.sort_values("movie_id", key=lambda series: series.map(order))

    def explanation(self, liked_movie_ids: list[int], recommended_movie_id: int) -> str:
        row = self.movies.loc[self.movies["movie_id"] == recommended_movie_id].iloc[0]
        shared = set(row["genres"].split("|"))
        liked = self.movie_rows(liked_movie_ids)
        liked_genres = set("|".join(liked["genres"].fillna("")).split("|"))
        overlap = sorted(shared & liked_genres)
        if overlap:
            return f"Matches genres you liked: {', '.join(overlap[:2])}."
        return "Recommended from collaborative patterns and catalog popularity."
