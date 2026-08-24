from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_movielens_1m(output: str | Path) -> Path:
    """Download and safely extract the stable MovieLens 1M distribution."""
    import urllib.request

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "ml-1m.zip"
    if not archive.exists():
        print(f"Downloading {MOVIELENS_1M_URL}")
        urllib.request.urlretrieve(MOVIELENS_1M_URL, archive)
    with zipfile.ZipFile(archive) as zipped:
        root = destination.resolve()
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zipped.extractall(destination)
    extracted = destination / "ml-1m"
    if not (extracted / "ratings.dat").exists():
        raise FileNotFoundError("MovieLens extraction did not produce ratings.dat")
    return extracted


def load_movielens_1m(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = Path(raw_dir)
    ratings = pd.read_csv(
        raw / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        raw / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    return ratings, movies


def temporal_leave_last_out(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reserve each user's final two events for validation and locked test."""
    required = {"user_id", "movie_id", "rating", "timestamp"}
    if not required.issubset(ratings.columns):
        raise ValueError(f"Ratings need columns: {sorted(required)}")
    ordered = ratings.sort_values(["user_id", "timestamp", "movie_id"], kind="stable").copy()
    sizes = ordered.groupby("user_id")["movie_id"].transform("size")
    if (sizes < 3).any():
        raise ValueError("Every user needs at least three interactions for train/validation/test splitting")
    rank_from_end = sizes - ordered.groupby("user_id").cumcount() - 1
    test = ordered.loc[rank_from_end == 0].copy()
    validation = ordered.loc[rank_from_end == 1].copy()
    train = ordered.loc[rank_from_end >= 2].copy()
    return train, validation, test


def prepare_dataset(raw_dir: str | Path, output_dir: str | Path) -> dict[str, int]:
    ratings, movies = load_movielens_1m(raw_dir)
    train, validation, test = temporal_leave_last_out(ratings)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("validation", validation), ("test", test), ("movies", movies)):
        frame.to_csv(output / f"{name}.csv", index=False)
    summary = {"train": len(train), "validation": len(validation), "test": len(test), "movies": len(movies)}
    (output / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_prepared_dataset(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    base = Path(data_dir)
    frames = {name: pd.read_csv(base / f"{name}.csv") for name in ("train", "validation", "test", "movies")}
    return frames
