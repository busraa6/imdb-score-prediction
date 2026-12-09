"""Part 2 experiments. Train on 1960-2017, choose settings on 2018-2020, report on 2021-2025.

    python -m imdb_score.part2.models --data /kaggle/input --out /kaggle/working/p2

Text only     TF-IDF + ridge; ridge on each sentence embedding; fine-tuned ModernBERT
Tabular       LightGBM on metadata; + career records of director, writers and cast
Combined      LightGBM on metadata + careers + 32 principal components of the best embedding
              + ratings of the 20 most similar training films (retrieval)
Blend         non-negative linear blend of the strongest models, weights fitted on validation only
Learning curve  test RMSE when training on 5% to 100% of the training films
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge

from ..data import regression_metrics
from .data import Tabular, full_text, load, split_index

ALPHAS = [0.3, 1, 3, 10, 30, 100, 300]


def knn_features(q: np.ndarray, ref: np.ndarray, y_ref: np.ndarray, same: bool, k: int = 20) -> pd.DataFrame:
    """Ratings of the k most similar reference films (cosine). `same`: q is ref, skip each film itself."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    k = min(k, len(ref) - 1)
    r = torch.from_numpy(ref.astype(np.float32)).to(dev)
    yr = torch.from_numpy(y_ref.astype(np.float32)).to(dev)
    rows = []
    for i in range(0, len(q), 2048):
        s = torch.from_numpy(q[i:i + 2048].astype(np.float32)).to(dev) @ r.T
        if same:
            s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        sim, idx = s.topk(k, dim=1)
        yy = yr[idx]
        w = torch.softmax(sim * 20, dim=1)
        rows.append(torch.stack([yy[:, :5].mean(1), yy.mean(1), (w * yy).sum(1), yy.std(1), sim[:, 0], sim.mean(1)], 1).cpu())
    cols = ["knn_mean_5", "knn_mean_20", "knn_weighted_20", "knn_std_20", "knn_top_sim", "knn_mean_sim"]
    return pd.DataFrame(torch.cat(rows).numpy(), columns=cols)


def ridge(xtr, ytr, xva, yva):
    best = min(ALPHAS, key=lambda a: np.mean((Ridge(alpha=a).fit(xtr, ytr).predict(xva) - yva) ** 2))
    return Ridge(alpha=best).fit(xtr, ytr), best


def gbm(xtr, ytr, xva, yva, seed=0):
    m = lgb.LGBMRegressor(n_estimators=5000, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                          random_state=seed, verbose=-1)
    m.fit(xtr, ytr, eval_set=[(xva, yva)], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m


def combined_features(tab_x, emb_tr, emb_x, y_tr, pca, same):
    pcs = pd.DataFrame(pca.transform(emb_x.astype(np.float32)), columns=[f"text_pc{i}" for i in range(pca.n_components_)])
    knn = knn_features(emb_x, emb_tr, y_tr, same)
    return pd.concat([tab_x.reset_index(drop=True), pcs, knn], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/p2")
    args = ap.parse_args()
    out = Path(args.out)
    films, _ = load(args.data)
    sp = split_index(films)
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    y = films["rating"].to_numpy(float)
    print({k: len(v) for k, v in sp.items()}, flush=True)

    res, pv, pt = {}, {}, {}

    def record(name, p_valid, p_test, **extra):
        pv[name], pt[name] = p_valid, p_test
        res[name] = {"valid": regression_metrics(y[va], p_valid), "test": regression_metrics(y[te], p_test), **extra}
        print(f"{name:45s} valid RMSE {res[name]['valid']['rmse']:.4f}  test RMSE {res[name]['test']['rmse']:.4f}"
              f"  R2 {res[name]['test']['r2']:.3f}", flush=True)

    record("predict the training mean", np.full(len(va), y[tr].mean()), np.full(len(te), y[tr].mean()))

    # --- text only -------------------------------------------------------------------------------
    texts = np.array([full_text(r) for _, r in films.iterrows()], dtype=object)
    tfidf = TfidfVectorizer(min_df=3, max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    xt = tfidf.fit_transform(texts[tr])
    m, a = ridge(xt, y[tr], tfidf.transform(texts[va]), y[va])
    record("text: TF-IDF + ridge", m.predict(tfidf.transform(texts[va])), m.predict(tfidf.transform(texts[te])), alpha=a)

    embs = {}
    for f in sorted(out.glob("emb_*.npy")):
        key = f.stem[4:]
        if key.endswith("-web"):
            continue
        e = np.load(f).astype(np.float32)
        embs[key] = e
        m, a = ridge(e[tr], y[tr], e[va], y[va])
        record(f"text: {key} embedding + ridge", m.predict(e[va]), m.predict(e[te]), alpha=a, dims=e.shape[1])
    if (out / "finetune_pred.npz").exists():
        d = np.load(out / "finetune_pred.npz")
        record("text: fine-tuned ModernBERT", d["valid"], d["test"])
    best_emb = min(embs, key=lambda k: res[f"text: {k} embedding + ridge"]["valid"]["rmse"])
    print("best embedding on validation:", best_emb, flush=True)

    # --- tabular and combined --------------------------------------------------------------------
    tab = Tabular().fit(films.iloc[tr])
    T = {k: tab.transform(films.iloc[v]).reset_index(drop=True) for k, v in sp.items()}
    career = [c for c in T["train"].columns if c.split("_")[0] in ("director", "writer", "cast")]
    meta = [c for c in T["train"].columns if c not in career]

    m = gbm(T["train"][meta], y[tr], T["valid"][meta], y[va])
    record("metadata (LightGBM)", m.predict(T["valid"][meta]), m.predict(T["test"][meta]))
    m = gbm(T["train"], y[tr], T["valid"], y[va])
    record("metadata + careers (LightGBM)", m.predict(T["valid"]), m.predict(T["test"]))

    e = embs[best_emb]
    pca = PCA(32, random_state=0).fit(e[tr])
    X = {"train": combined_features(T["train"], e[tr], e[tr], y[tr], pca, same=True),
         "valid": combined_features(T["valid"], e[tr], e[va], y[tr], pca, same=False),
         "test": combined_features(T["test"], e[tr], e[te], y[tr], pca, same=False)}
    m = gbm(X["train"], y[tr], X["valid"], y[va])
    record(f"metadata + careers + {best_emb} text + retrieval (LightGBM)", m.predict(X["valid"]), m.predict(X["test"]))
    imp = pd.Series(m.booster_.feature_importance("gain"), index=X["train"].columns)
    group = lambda c: ("retrieval" if c.startswith("knn") else "text" if c.startswith("text_pc")  # noqa: E731
                       else "careers" if c in career else "metadata")
    imp_df = pd.DataFrame({"gain": imp / imp.sum() * 100, "group": [group(c) for c in imp.index]})
    imp_df.sort_values("gain", ascending=False).to_csv(out / "importance.csv")

    # --- blend (weights fitted on validation only) -----------------------------------------------
    parts = [f"metadata + careers + {best_emb} text + retrieval (LightGBM)", f"text: {best_emb} embedding + ridge",
             "text: TF-IDF + ridge"] + (["text: fine-tuned ModernBERT"] if "text: fine-tuned ModernBERT" in pv else [])
    lr = LinearRegression(positive=True).fit(np.column_stack([pv[p] for p in parts]), y[va])
    record("blend (weights fitted on validation)", lr.predict(np.column_stack([pv[p] for p in parts])),
           lr.predict(np.column_stack([pt[p] for p in parts])),
           weights={p: round(float(w), 3) for p, w in zip(parts, lr.coef_)}, intercept=float(lr.intercept_))

    # --- learning curve --------------------------------------------------------------------------
    curve = []
    rng = np.random.default_rng(0)
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        sub = np.sort(rng.choice(len(tr), int(frac * len(tr)), replace=False)) if frac < 1 else np.arange(len(tr))
        t_idx = tr[sub]
        mr, _ = ridge(e[t_idx], y[t_idx], e[va], y[va])
        p_sub = PCA(min(32, len(t_idx) - 1), random_state=0).fit(e[t_idx])
        xs = combined_features(T["train"].iloc[sub], e[t_idx], e[t_idx], y[t_idx], p_sub, same=True)
        xv = combined_features(T["valid"], e[t_idx], e[va], y[t_idx], p_sub, same=False)
        xe = combined_features(T["test"], e[t_idx], e[te], y[t_idx], p_sub, same=False)
        mg = gbm(xs, y[t_idx], xv, y[va])
        curve.append({"fraction": frac, "train_films": int(len(t_idx)),
                      "text_ridge_test_rmse": regression_metrics(y[te], mr.predict(e[te]))["rmse"],
                      "combined_test_rmse": regression_metrics(y[te], mg.predict(xe))["rmse"]})
        print(curve[-1], flush=True)

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "learning_curve.json").write_text(json.dumps(curve, indent=2))
    keep = films.iloc[te][["tconst", "primaryTitle", "year", "rating", "votes", "genres"]].reset_index(drop=True)
    pd.concat([keep, pd.DataFrame(pt)], axis=1).to_parquet(out / "test_predictions.parquet", index=False)
    print("split sizes:", {k: int(len(v)) for k, v in sp.items()})


if __name__ == "__main__":
    main()
