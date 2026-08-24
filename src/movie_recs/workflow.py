from __future__ import annotations

import json
import pickle
import platform
from pathlib import Path

import pandas as pd

from .data import load_prepared_dataset
from .evaluation import evaluate
from .model import CANDIDATES, Candidate, HybridRecommender


def _write_json(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")


def _candidate_from_name(name: str) -> Candidate:
    for candidate in CANDIDATES:
        if candidate.name == name:
            return candidate
    raise ValueError(f"Unknown candidate: {name}")


def select_model(data_dir: str | Path, output_dir: str | Path, k: int = 10) -> dict:
    """Evaluate candidate scoring policies on validation only."""
    data = load_prepared_dataset(data_dir)
    model = HybridRecommender(CANDIDATES[0]).fit(data["train"], data["movies"])
    candidates: dict[str, dict] = {}
    for candidate in CANDIDATES:
        model.candidate = candidate
        candidates[candidate.name] = evaluate(model, data["validation"], k=k)
    selected_name = max(candidates, key=lambda name: candidates[name][f"ndcg_at_{k}"])
    report = {
        "split": "validation only",
        "selection_metric": f"ndcg_at_{k}",
        "selected_model": selected_name,
        "candidates": candidates,
        "train_rows": len(data["train"]),
        "validation_rows": len(data["validation"]),
    }
    _write_json(Path(output_dir) / "selection.json", report)
    return report


def build_release(data_dir: str | Path, selection_path: str | Path, model_output: str | Path, report_path: str | Path, k: int = 10) -> dict:
    """Refit the validation-selected policy on train+validation and evaluate once on locked test."""
    data = load_prepared_dataset(data_dir)
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    candidate = _candidate_from_name(selection["selected_model"])
    development = pd.concat([data["train"], data["validation"]], ignore_index=True)
    model = HybridRecommender(candidate).fit(development, data["movies"])
    test_metrics = evaluate(model, data["test"], k=k)

    model_path = Path(model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as stream:
        pickle.dump(model, stream)

    report = {
        "split": "locked temporal test",
        "selected_model": candidate.name,
        "threshold_or_ranking_policy_selected_on": "validation split only",
        "selection": selection,
        "test_metrics": test_metrics,
        "train_rows_after_refit": len(development),
        "test_rows": len(data["test"]),
        "dataset": "MovieLens 1M",
        "metadata": {"python": platform.python_version(), "ranking_cutoff": k},
        "interpretation": "Offline ranking metrics estimate relevance for held-out historical interactions; they do not measure user satisfaction or production impact.",
    }
    _write_json(Path(report_path), report)
    return report


def load_model(path: str | Path) -> HybridRecommender:
    with Path(path).open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, HybridRecommender):
        raise TypeError("Unexpected model artifact")
    return model
