from __future__ import annotations

import argparse

import streamlit as st

from movie_recs.workflow import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")
    st.title("Hybrid Movie Recommendation System")
    st.caption("A local demonstration using collaborative signals, genres, and popularity. Recommendations are illustrative.")
    model = load_model(args.model)
    catalog = model.movies[["movie_id", "title", "genres"]].copy()
    catalog["label"] = catalog["title"] + " — " + catalog["genres"]
    lookup = dict(zip(catalog["label"], catalog["movie_id"], strict=True))

    selected = st.multiselect(
        "Choose films you liked",
        options=catalog["label"].tolist(),
        help="Choose at least one. These selections are not saved.",
    )
    amount = st.slider("Recommendations", min_value=5, max_value=20, value=10, step=1)
    if st.button("Recommend films", type="primary", disabled=not selected):
        liked_ids = [int(lookup[label]) for label in selected]
        recommendations = model.movie_rows(model.recommend_from_liked_movies(liked_ids, k=amount))
        st.subheader("Recommendations")
        for _, movie in recommendations.iterrows():
            st.markdown(f"**{movie['title']}**  ")
            st.caption(f"{movie['genres']} · {model.explanation(liked_ids, int(movie['movie_id']))}")


if __name__ == "__main__":
    main()
