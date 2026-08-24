import pandas as pd

from movie_recs.data import temporal_leave_last_out


def test_temporal_split_reserves_final_two_interactions_per_user():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2],
            "movie_id": [10, 11, 12, 20, 21, 22],
            "rating": [4, 5, 3, 5, 3, 4],
            "timestamp": [1, 2, 3, 4, 5, 6],
        }
    )
    train, validation, test = temporal_leave_last_out(ratings)
    assert train["movie_id"].tolist() == [10, 20]
    assert validation["movie_id"].tolist() == [11, 21]
    assert test["movie_id"].tolist() == [12, 22]

