"""The 2024 pipeline, reproduced on the common split.

Same steps as the original notebook: drop columns, impute content rating / aspect ratio /
budget, keep the two largest countries, critic-to-user review ratio, BERT [CLS] vectors of plot
keywords, title and genres (3 x 768), Word2Vec vectors of director and actor names (4 x 100),
one-hot country and content rating, standardised numeric columns, XGBoost with 72 trees,
learning rate 0.1, depth 10.

Differences: it runs on the common train/test split (the original trained on 60% of the data),
and statistics (medians, top countries) are taken from the training split only.
"""

from __future__ import annotations

import numpy as np
import torch
import pandas as pd
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .data import TARGET
from .embeddings import bert_cls

NAMES = ["director_name", "actor_1_name", "actor_2_name", "actor_3_name"]
NUMERIC = ["duration", "num_voted_users", "cast_total_facebook_likes", "budget", "title_year", "aspect_ratio",
           "critic_review_ratio"]


def _prepare(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["content_rating"] = df["content_rating"].fillna("R")
    df["aspect_ratio"] = df["aspect_ratio"].fillna(ref["aspect_ratio"].median())
    df["budget"] = df["budget"].fillna(ref["budget"].median())
    top2 = ref["country"].value_counts().index[:2]
    df["country"] = df["country"].where(df["country"].isin(top2), "other")
    df["critic_review_ratio"] = df["num_critic_for_reviews"] / df["num_user_for_reviews"]
    return df


def _name_vectors(w2v: Word2Vec, df: pd.DataFrame) -> np.ndarray:
    blocks = []
    for col in NAMES:
        rows = []
        for tokens in df[col].fillna("").map(lambda s: simple_preprocess(s, deacc=True)):
            vecs = [w2v.wv[t] for t in tokens if t in w2v.wv]
            rows.append(np.mean(vecs, axis=0) if vecs else np.zeros(w2v.vector_size, np.float32))
        blocks.append(np.array(rows))
    return np.hstack(blocks)


def run(train: pd.DataFrame, test: pd.DataFrame, drop: tuple[str, ...] = (), seed: int = 0) -> np.ndarray:
    """Fit on `train`, return predictions for `test`. `drop` removes numeric columns (ablation)."""
    tr, te = _prepare(train, train), _prepare(test, train)
    numeric = [c for c in NUMERIC if c not in drop]

    sentences = [simple_preprocess(s, deacc=True) for col in NAMES for s in tr[col].fillna("")]
    w2v = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=1, workers=1, seed=seed)
    ohe = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore").fit(tr[["country", "content_rating"]])
    scaler = StandardScaler().fit(tr[numeric])

    def features(df: pd.DataFrame) -> np.ndarray:
        return np.hstack([bert_cls(df, "plot_keywords"), bert_cls(df, "movie_title"), bert_cls(df, "genres"),
                          _name_vectors(w2v, df), ohe.transform(df[["country", "content_rating"]]),
                          scaler.transform(df[numeric])])

    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.empty_cache()  # release memory left by the embedding models
    # max_bin 128 instead of the default 256: depth-10 trees on ~2,700 columns need ~10 GB of GPU
    # histogram memory at 256 bins, more than a 16 GB T4 has free. With ~3,700 rows the effect is negligible.
    model = XGBRegressor(objective="reg:squarederror", n_estimators=72, learning_rate=0.1, max_depth=10,
                         max_bin=128, random_state=seed, n_jobs=-1, device="cuda" if gpu else "cpu")
    model.fit(features(tr), tr[TARGET].to_numpy())
    return model.predict(features(te))
