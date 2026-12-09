"""Feature groups for the rebuilt model.

Every statistic that uses the target (people encodings, retrieved neighbours' scores) is fitted on
the training rows of the current fold only. For the training rows themselves the values are
computed out of fold, so no film ever sees its own score.

Groups:
  metadata     year, runtime, budget, format, language, country, content rating, genres
  people       smoothed mean score of the director's and actors' other films, and how many there are
  content      bge-small embedding of genres + plot keywords (PCA 16) and the scores of the
               20 most similar training films (retrieval)
  popularity   Facebook likes of director and cast
  audience     votes, user and critic reviews, gross, film page likes (post-release)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

from .data import TARGET

ACTORS = ["actor_1_name", "actor_2_name", "actor_3_name"]
RATINGS = ["R", "PG-13", "PG", "G", "Not Rated", "Unrated", "Approved"]
GROUPS = ["metadata", "people", "content", "popularity", "audience"]


def metadata(df: pd.DataFrame, genres: list[str], countries: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["year"] = df["title_year"]
    out["duration"] = df["duration"]
    out["log_budget"] = np.log1p(df["budget"])
    out["aspect_ratio"] = df["aspect_ratio"]
    out["faces_in_poster"] = df["facenumber_in_poster"]
    out["black_and_white"] = (df["color"].str.strip() == "Black and White").astype(float)
    out["english"] = (df["language"] == "English").astype(float)
    out["country"] = pd.Categorical(df["country"].where(df["country"].isin(countries), "other"),
                                    categories=countries + ["other"]).codes
    out["content_rating"] = pd.Categorical(df["content_rating"].where(df["content_rating"].isin(RATINGS), "other"),
                                           categories=RATINGS + ["other"]).codes
    g = df["genres"].str.split("|")
    out["n_genres"] = g.str.len()
    out["n_keywords"] = df["plot_keywords"].str.count(r"\|") + (df["plot_keywords"] != "")
    for name in genres:
        out[f"genre_{name}"] = g.map(lambda xs, n=name: float(n in xs))
    return out


def popularity(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["director_facebook_likes", "actor_1_facebook_likes", "actor_2_facebook_likes",
            "actor_3_facebook_likes", "cast_total_facebook_likes"]
    return np.log1p(df[cols]).add_prefix("log_")


def audience(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in ["num_voted_users", "num_user_for_reviews", "num_critic_for_reviews", "gross", "movie_facebook_likes"]:
        out[f"log_{c}"] = np.log1p(df[c])
    out["log_votes_per_year"] = np.log1p(df["num_voted_users"] / (2017 - df["title_year"]).clip(lower=1))
    out["critic_user_review_ratio"] = df["num_critic_for_reviews"] / df["num_user_for_reviews"]
    return out


class PeopleEncoder:
    """Smoothed mean score of each director / actor, pooled over the three actor slots."""

    def __init__(self, m: float = 5.0):
        self.m = m

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "PeopleEncoder":
        self.g = float(np.mean(y))
        d = pd.DataFrame({"p": df["director_name"].to_numpy(), "y": y}).dropna()
        self.dir = d.groupby("p")["y"].agg(["sum", "count"])
        a = pd.concat([pd.DataFrame({"p": df[c].to_numpy(), "y": y}) for c in ACTORS]).dropna()
        self.act = a.groupby("p")["y"].agg(["sum", "count"])
        return self

    def _enc(self, names: pd.Series, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        s = names.map(table["sum"]).fillna(0).to_numpy()
        n = names.map(table["count"]).fillna(0).to_numpy()
        return (s + self.m * self.g) / (n + self.m), n

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["te_director"], out["n_director_films"] = self._enc(df["director_name"], self.dir)
        enc = [self._enc(df[c], self.act) for c in ACTORS]
        out["te_actor_1"], out["n_actor_1_films"] = enc[0]
        te = np.stack([e[0] for e in enc], axis=1)
        out["te_actor_mean"] = te.mean(1)
        out["te_actor_max"] = te.max(1)
        return out


def knn_scores(e_query: np.ndarray, e_ref: np.ndarray, y_ref: np.ndarray) -> pd.DataFrame:
    """Scores of the 20 reference films closest to each query film (cosine similarity)."""
    sims = e_query @ e_ref.T
    idx = np.argsort(-sims, axis=1)[:, :20]
    top_sim = np.take_along_axis(sims, idx, 1)
    top_y = y_ref[idx]
    w = np.exp(top_sim * 20)
    return pd.DataFrame({"knn_mean_5": top_y[:, :5].mean(1), "knn_mean_20": top_y.mean(1),
                         "knn_weighted_20": (w * top_y).sum(1) / w.sum(1), "knn_top_similarity": top_sim[:, 0]})


class FeatureBuilder:
    def __init__(self, groups: list[str], seed: int = 0):
        self.groups, self.seed = groups, seed

    def fit(self, df: pd.DataFrame, emb: np.ndarray) -> "FeatureBuilder":
        self.y = df[TARGET].to_numpy()
        self.genres = sorted({g for gs in df["genres"].str.split("|") for g in gs if g})
        self.countries = df["country"].value_counts().index[:10].tolist()
        self.people = PeopleEncoder().fit(df, self.y)
        self.emb = emb
        self.pca = PCA(16, random_state=self.seed).fit(emb)
        return self

    def _target_features(self, df: pd.DataFrame, emb: np.ndarray, is_fit_rows: bool) -> pd.DataFrame:
        if not is_fit_rows:
            parts = []
            if "people" in self.groups:
                parts.append(self.people.transform(df))
            if "content" in self.groups:
                parts.append(knn_scores(emb, self.emb, self.y).set_index(df.index))
            return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
        # Out of fold for the training rows themselves.
        out = []
        for a, b in KFold(5, shuffle=True, random_state=self.seed).split(df):
            fa, fb = df.iloc[a], df.iloc[b]
            parts = []
            if "people" in self.groups:
                parts.append(PeopleEncoder().fit(fa, self.y[a]).transform(fb))
            if "content" in self.groups:
                parts.append(knn_scores(emb[b], emb[a], self.y[a]).set_index(fb.index))
            out.append(pd.concat(parts, axis=1) if parts else pd.DataFrame(index=fb.index))
        return pd.concat(out).loc[df.index]

    def transform(self, df: pd.DataFrame, emb: np.ndarray, is_fit_rows: bool = False) -> pd.DataFrame:
        parts = []
        if "metadata" in self.groups:
            parts.append(metadata(df, self.genres, self.countries))
        if "popularity" in self.groups:
            parts.append(popularity(df))
        if "audience" in self.groups:
            parts.append(audience(df))
        if "content" in self.groups:
            parts.append(pd.DataFrame(self.pca.transform(emb), index=df.index,
                                      columns=[f"content_pc{i}" for i in range(16)]))
        parts.append(self._target_features(df, emb, is_fit_rows))
        return pd.concat(parts, axis=1)
