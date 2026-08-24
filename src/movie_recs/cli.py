from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .data import download_movielens_1m, prepare_dataset
from .workflow import build_release, select_model


def _print(body: dict) -> None:
    print(json.dumps(body, indent=2))


def download(args: argparse.Namespace) -> int:
    _print({"raw_directory": str(download_movielens_1m(args.output))})
    return 0


def prepare(args: argparse.Namespace) -> int:
    _print(prepare_dataset(args.raw, args.output))
    return 0


def train(args: argparse.Namespace) -> int:
    _print(select_model(args.data, args.output, args.k))
    return 0


def release(args: argparse.Namespace) -> int:
    _print(build_release(args.data, args.selection, args.model, args.report, args.k))
    return 0


def app(args: argparse.Namespace) -> int:
    target = Path(__file__).with_name("app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(target), "--", "--model", args.model]
    return subprocess.call(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="movie-recs")
    commands = parser.add_subparsers(dest="command", required=True)
    download_parser = commands.add_parser("download-data", help="Download the stable MovieLens 1M archive")
    download_parser.add_argument("--output", default="data/raw")
    download_parser.set_defaults(func=download)

    prepare_parser = commands.add_parser("prepare-data", help="Create temporal train/validation/test splits")
    prepare_parser.add_argument("--raw", required=True)
    prepare_parser.add_argument("--output", default="data/prepared-v1")
    prepare_parser.set_defaults(func=prepare)

    train_parser = commands.add_parser("train", help="Select a ranking policy using validation only")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--output", default="models/selection-v1")
    train_parser.add_argument("--k", type=int, default=10)
    train_parser.set_defaults(func=train)

    release_parser = commands.add_parser("release", help="Refit selected policy and evaluate the locked test split")
    release_parser.add_argument("--data", required=True)
    release_parser.add_argument("--selection", required=True)
    release_parser.add_argument("--model", default="models/release-v1/model.pkl")
    release_parser.add_argument("--report", default="results/release.json")
    release_parser.add_argument("--k", type=int, default=10)
    release_parser.set_defaults(func=release)

    app_parser = commands.add_parser("app", help="Open the local recommendation demo")
    app_parser.add_argument("--model", default="models/release-v1/model.pkl")
    app_parser.set_defaults(func=app)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

