"""Loading, de-duplication, the fixed train/test split and the feature groups.

Data: "IMDB 5000 Movie Dataset" (movie_metadata.csv, 5,043 rows scraped from IMDb in 2016).
Download it from Kaggle (carolzhangdc/imdb-5000-movie-dataset) into data/movie_metadata.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[2] / "data" / "movie_metadata.csv"
TARGET = "imdb_score"
SEED = 42

# What is known about a film before it is released.
METADATA = ["title_year", "duration", "budget", "aspect_ratio", "facenumber_in_poster", "color", "language",
            "country", "content_rating", "genres", "plot_keywords", "director_name", "actor_1_name",
            "actor_2_name", "actor_3_name", "movie_title"]
# Facebook likes of the director and cast, scraped in 2016: a proxy for star power.
PEOPLE_POPULARITY = ["director_facebook_likes", "actor_1_facebook_likes", "actor_2_facebook_likes",
                     "actor_3_facebook_likes", "cast_total_facebook_likes"]
# Only known after the film is out: how many people voted, reviewed, paid for or liked it.
AUDIENCE_RESPONSE = ["num_voted_users", "num_user_for_reviews", "num_critic_for_reviews", "gross",
                     "movie_facebook_likes"]


# The 2024 notebook dropped films with any of these missing; all experiments use the same films.
REQUIRED = ["director_name", "num_critic_for_reviews", "actor_1_name", "actor_2_name", "actor_3_name",
            "movie_title", "num_voted_users", "plot_keywords", "duration", "num_user_for_reviews", "country"]


def load(path: Path = DATA) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it with\n"
            "  kaggle datasets download -d carolzhangdc/imdb-5000-movie-dataset -p data --unzip")
    df = pd.read_csv(path)
    df["imdb_id"] = df["movie_imdb_link"].str.extract(r"(tt\d+)")
    # 124 rows are repeated titles (45 exact copies, the rest differ only in like counts).
    df = df.drop_duplicates("imdb_id").drop(columns="movie_imdb_link").reset_index(drop=True)
    df["movie_title"] = df["movie_title"].str.replace("\xa0", " ").str.strip()
    df = df.dropna(subset=REQUIRED).reset_index(drop=True)
    df["genres"] = df["genres"].fillna("")
    return df


def split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One fixed, stratified-by-score-bin hold-out set; everything else uses 5-fold CV on train."""
    bins = pd.cut(df[TARGET], [0, 5, 6, 6.5, 7, 7.5, 10], labels=False)
    tr, te = train_test_split(df, test_size=test_size, random_state=SEED, stratify=bins)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    ss_res, ss_tot = (err ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - ss_res / ss_tot), "within_0_5": float((np.abs(err) <= 0.5).mean()),
            "within_1_0": float((np.abs(err) <= 1.0).mean())}
