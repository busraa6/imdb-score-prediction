"""Part 2: loading the Spark output, the time-based split, text and tabular features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ["director", "writer", "cast"]
CAREER_STATS = ["count", "prior_mean", "prior_best_mean", "prior_max", "prior_n", "prior_n_max", "prior_log_votes"]
SPLITS = {"train": (1960, 2017), "valid": (2018, 2020), "test": (2021, 2025)}
SHRINK = 5.0


def find_data(root: str | Path) -> Path:
    root = Path(root)
    if (root / "films.parquet").exists():
        return root
    return next(p.parent for p in root.rglob("films.parquet"))


def load(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = find_data(root)
    films = pd.read_parquet(d / "films.parquet")
    people = pd.read_parquet(d / "people.parquet")
    films = films.dropna(subset=["rating", "year"]).reset_index(drop=True)
    for col in ("overview", "tagline", "keywords", "genres", "primaryTitle"):
        if col not in films:
            films[col] = ""
        films[col] = films[col].fillna("").astype(str)
    films["genres"] = films["genres"].replace(r"\N", "")
    return films, people


def split_index(films: pd.DataFrame) -> dict[str, np.ndarray]:
    return {k: np.flatnonzero(films["year"].between(a, b).to_numpy()) for k, (a, b) in SPLITS.items()}


def genres_text(g: str) -> str:
    return ", ".join(x for x in g.split(",") if x)


def web_text(genres: str, overview: str) -> str:
    """The text the website embeds: only what a user types (genres and a plot description)."""
    return f"Genres: {genres_text(genres)}. {overview.strip()}"


def full_text(r: pd.Series) -> str:
    """Richer text for the main models: genres, plot, tagline, keywords (never the title)."""
    s = web_text(r["genres"], r["overview"])
    if r["tagline"]:
        s += f" Tagline: {r['tagline'].strip()}"
    if r["keywords"]:
        s += " Keywords: " + ", ".join(k.strip() for k in r["keywords"].split("|") if k.strip()) + "."
    return s


def career_columns() -> list[str]:
    return [f"{r}_{s}" for r in ROLES for s in CAREER_STATS]


class Tabular:
    """Metadata and career features. Category vocabularies and the shrinkage target come from train."""

    def fit(self, train: pd.DataFrame) -> "Tabular":
        self.mean = float(train["rating"].mean())
        self.genres = sorted({g for gs in train["genres"] for g in gs.split(",") if g})
        self.cats = {}
        for col, k in (("original_language", 20), ("certification", 12), ("country", 20)):
            vals = self._cat(train, col)
            self.cats[col] = vals.value_counts().index[:k].tolist() if vals is not None else []
        return self

    @staticmethod
    def _cat(df: pd.DataFrame, col: str) -> pd.Series | None:
        if col == "country":
            if "production_countries" not in df:
                return None
            return df["production_countries"].fillna("").astype(str).str.split(",").str[0].str.strip(" []'\"")
        return df[col].fillna("").astype(str).str.strip() if col in df else None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["year"] = df["year"].astype(float)
        out["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
        g = df["genres"].str.split(",")
        out["n_genres"] = g.map(lambda xs: sum(1 for x in xs if x))
        for name in self.genres:
            out[f"genre_{name}"] = g.map(lambda xs, n=name: float(n in xs))
        if "budget" in df:
            b = pd.to_numeric(df["budget"], errors="coerce")
            out["log_budget"] = np.log1p(b.where(b > 1000))
        for col, vocab in self.cats.items():
            vals = self._cat(df, col)
            if vals is not None and vocab:
                out[col] = pd.Categorical(vals.where(vals.isin(vocab), "other"), categories=vocab + ["other"]).codes
        for c in career_columns() + [f"{r}_prior_credits_max" for r in ROLES]:
            out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
        for r in ROLES:
            n = out[f"{r}_prior_n"].fillna(0)
            out[f"{r}_prior_shrunk"] = (out[f"{r}_prior_mean"].fillna(self.mean) * n + self.mean * SHRINK) / (n + SHRINK)
        return out
