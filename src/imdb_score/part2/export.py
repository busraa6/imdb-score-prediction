"""Train the small model that runs in the browser and export everything the website needs.

The website only knows what a visitor types: title (not used by the model), year, runtime, genres,
a plot description, and optionally director / writer / actor names. So its model uses exactly that:

  inputs   bge-small embedding of "Genres: ... <plot>" (384 numbers, computed in the browser with
           transformers.js), year, runtime, genre flags, and for director / writer / cast the
           shrunk average rating and number of their earlier rated films (looked up by name)
  model    a two-layer MLP (PyTorch), early stopping on the validation years
  also     a text-only ridge on the same embedding, so the page can show "plot alone" vs "with people"

Files written to <out>/web (copied to docs/model/ for GitHub Pages):
  model.json       MLP and ridge weights, feature scaling, genre list, test metrics
  people.json      {role: {name: [number of rated films, mean rating]}} for people with >= 2 rated films
  ref_films.json   title, year, rating, genres of the reference films shown as "most similar"
  ref_emb.bin      their bge-small embeddings, int8 (row-major, 384 per film)

    python -m imdb_score.part2.export --data /kaggle/input --out /kaggle/working/p2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from ..data import regression_metrics
from .data import ROLES, SHRINK, load, split_index

REF_MIN_VOTES = 25_000
REF_MAX = 12_000
PEOPLE_MIN_FILMS = 2
PEOPLE_MIN_VOTES = {"director": 1000, "writer": 2000, "cast": 5000}


class Web:
    """Tabular part of the web model's input, computed the same way the browser computes it."""

    def fit(self, train: pd.DataFrame) -> "Web":
        self.mean_rating = float(train["rating"].mean())
        self.genres = sorted({g for gs in train["genres"] for g in gs.split(",") if g})
        self.runtime_median = float(pd.to_numeric(train["runtime"], errors="coerce").median())
        raw = self.raw(train)
        self.mu, self.sd = raw.mean(0), raw.std(0) + 1e-6
        return self

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        cols = [df["year"].astype(float).to_numpy(),
                pd.to_numeric(df["runtime"], errors="coerce").fillna(self.runtime_median).clip(40, 240).to_numpy()]
        g = df["genres"].str.split(",")
        cols += [g.map(lambda xs, n=name: float(n in xs)).to_numpy() for name in self.genres]
        for r in ROLES:
            n = pd.to_numeric(df.get(f"{r}_prior_n"), errors="coerce").fillna(0).to_numpy()
            m = pd.to_numeric(df.get(f"{r}_prior_mean"), errors="coerce").fillna(self.mean_rating).to_numpy()
            cols += [(m * n + self.mean_rating * SHRINK) / (n + SHRINK), np.log1p(n), (n > 0).astype(float)]
        return np.column_stack(cols).astype(np.float32)

    def names(self) -> list[str]:
        out = ["year", "runtime"] + [f"genre:{g}" for g in self.genres]
        for r in ROLES:
            out += [f"{r}:shrunk_mean", f"{r}:log_n", f"{r}:known"]
        return out

    def transform(self, df: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
        return np.hstack([emb.astype(np.float32), (self.raw(df) - self.mu) / self.sd])


def train_mlp(xtr, ytr, xva, yva, hidden=(128, 32), epochs=200, seed=0):
    torch.manual_seed(seed)
    layers, d = [], xtr.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.2)]
        d = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))
    mu = float(ytr.mean())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    xt, yt = torch.tensor(xtr), torch.tensor(ytr - mu, dtype=torch.float32)
    xv = torch.tensor(xva)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(xt)).split(256):
            loss = torch.nn.functional.mse_loss(net(xt[b]).squeeze(-1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            rmse = float(np.sqrt(np.mean((net(xv).squeeze(-1).numpy() + mu - yva) ** 2)))
        if rmse < best - 1e-4:
            best, best_state, wait = rmse, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 15:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, mu


def mlp_predict(net, mu, x) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(x)).squeeze(-1).numpy() + mu


def rounded(a, digits=5) -> list:
    return np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def people_lookup(people: pd.DataFrame) -> dict:
    out = {}
    for role in ROLES:
        p = people[(people["role"] == role) & (people["n_films"] >= PEOPLE_MIN_FILMS)
                   & (people["max_votes"] >= PEOPLE_MIN_VOTES[role])].dropna(subset=["primaryName"])
        p = p.sort_values("max_votes", ascending=False).drop_duplicates("primaryName")  # same name: most-voted person
        out[role] = {n: [int(k), round(float(m), 2)] for n, k, m in zip(p["primaryName"], p["n_films"], p["mean_rating"])}
        print(f"people.json {role}: {len(out[role])} names", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/p2")
    args = ap.parse_args()
    out = Path(args.out)
    web = out / "web"
    web.mkdir(parents=True, exist_ok=True)
    films, people = load(args.data)
    sp = split_index(films)
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    y = films["rating"].to_numpy(np.float32)
    emb = np.load(out / "emb_bge-small-web.npy").astype(np.float32)

    f = Web().fit(films.iloc[tr])
    X = {k: f.transform(films.iloc[v], emb[v]) for k, v in sp.items()}
    net, mu = train_mlp(X["train"], y[tr], X["valid"], y[va])
    alphas = [1, 3, 10, 30, 100]
    a = min(alphas, key=lambda a: np.mean((Ridge(alpha=a).fit(emb[tr], y[tr]).predict(emb[va]) - y[va]) ** 2))
    ridge = Ridge(alpha=a).fit(emb[tr], y[tr])
    metrics = {"web model (MLP)": regression_metrics(y[te], mlp_predict(net, mu, X["test"])),
               "plot only (ridge)": regression_metrics(y[te], ridge.predict(emb[te])),
               "predict the training mean": regression_metrics(y[te], np.full(len(te), y[tr].mean()))}
    print(json.dumps(metrics, indent=1), flush=True)

    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    model = {
        "embedding_model": "Xenova/bge-small-en-v1.5", "pooling": "cls", "text_format": "Genres: {genres}. {plot}",
        "features": f.names(), "genres": f.genres, "mean_rating": f.mean_rating, "shrink": SHRINK,
        "runtime_median": f.runtime_median, "scale_mu": rounded(f.mu), "scale_sd": rounded(f.sd),
        "mlp": {"activation": "gelu", "output_offset": mu,
                "layers": [{"w": rounded(m.weight.detach().numpy()), "b": rounded(m.bias.detach().numpy())} for m in linear]},
        "ridge": {"w": rounded(ridge.coef_), "b": float(ridge.intercept_), "alpha": a},
        "test_metrics": metrics, "split": {"train": "1960-2017", "valid": "2018-2020", "test": "2021-2025"},
        "n_films": {k: int(len(v)) for k, v in sp.items()},
    }
    # A few test films with the expected outputs, so the browser implementation can be checked.
    ex = te[:3]
    model["self_test"] = [{"raw": rounded(f.raw(films.iloc[[i]])[0]), "embedding": rounded(emb[i]),
                           "mlp": float(mlp_predict(net, mu, X["test"][[k]])[0]), "ridge": float(ridge.predict(emb[[i]])[0])}
                          for k, i in enumerate(ex)]
    (web / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    (web / "people.json").write_text(json.dumps(people_lookup(people), separators=(",", ":"), ensure_ascii=False),
                                     encoding="utf-8")

    ref = films[films["votes"] >= REF_MIN_VOTES].sort_values("votes", ascending=False).head(REF_MAX)
    q = np.clip(np.round(emb[ref.index.to_numpy()] * 127), -127, 127).astype(np.int8)
    q.tofile(web / "ref_emb.bin")
    (web / "ref_films.json").write_text(json.dumps(
        [[t, int(yr), round(float(r), 1), g] for t, yr, r, g in zip(ref["primaryTitle"], ref["year"], ref["rating"], ref["genres"])],
        separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    for p in sorted(web.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
