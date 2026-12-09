"""Text embeddings, computed once for every film and cached by IMDb id.

* `bert_cls`  - [CLS] vector of bert-base-uncased, as in the 2024 notebook.
* `bge`       - BAAI/bge-small-en-v1.5, a sentence-embedding model trained for retrieval
                (normalised [CLS] vector, 384 dims). Used for the content embedding and for
                retrieving similar films.

Embeddings do not use the target, so computing them on all films is not leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

CACHE = Path(__file__).resolve().parents[2] / "data" / "processed"
BERT = "google-bert/bert-base-uncased"
BGE = "BAAI/bge-small-en-v1.5"


@torch.no_grad()
def _encode(texts: list[str], model_name: str, normalise: bool, batch: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
        cls = model(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state[:, 0]
        if normalise:
            cls = torch.nn.functional.normalize(cls, dim=-1)
        out.append(cls.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def _cached(df: pd.DataFrame, name: str, texts: list[str], model_name: str, normalise: bool) -> np.ndarray:
    f = CACHE / f"{name}.parquet"
    if f.exists():
        emb = pd.read_parquet(f)
        if set(df["imdb_id"]) <= set(emb.index):
            return emb.loc[df["imdb_id"]].to_numpy(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"  encoding {len(texts)} texts for {name} with {model_name}", flush=True)
    vec = _encode(texts, model_name, normalise)
    pd.DataFrame(vec, index=df["imdb_id"].to_numpy(), columns=[f"{name}_{i}" for i in range(vec.shape[1])]
                 ).to_parquet(f)
    return vec


def bert_cls(df: pd.DataFrame, column: str) -> np.ndarray:
    """2024 setup: '|' separators replaced by spaces, raw text into BERT."""
    texts = df[column].fillna("").astype(str).str.replace("|", " ", regex=False).tolist()
    return _cached(df, f"bert_{column}", texts, BERT, normalise=False)


def content_text(df: pd.DataFrame) -> list[str]:
    genres = df["genres"].str.replace("|", ", ", regex=False)
    keywords = df["plot_keywords"].str.replace("|", ", ", regex=False)
    return (genres + ". Plot keywords: " + keywords + ".").tolist()


def bge(df: pd.DataFrame) -> np.ndarray:
    return _cached(df, "bge_content", content_text(df), BGE, normalise=True)
