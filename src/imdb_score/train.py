"""Run every experiment: the 2024 baseline with and without the audience-response columns, and the
rebuilt model with feature groups added one at a time.

    python -m imdb_score.train

Rebuilt models report 5-fold CV on the training split and one evaluation on the hold-out test split;
the 2024 baselines only the hold-out test split. Writes results/metrics.json, results/test_predictions.csv, results/importance.csv.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold

from . import baseline
from .data import TARGET, load, regression_metrics, split
from .embeddings import bert_cls, bge
from .features import FeatureBuilder

OUT = Path(__file__).resolve().parents[2] / "results"

BASELINES = {
    "2024 pipeline": (),
    "2024 pipeline, no num_voted_users": ("num_voted_users",),
    "2024 pipeline, pre-release": ("num_voted_users", "critic_review_ratio"),
}
REBUILT = {
    "metadata": ["metadata"],
    "+ people": ["metadata", "people"],
    "+ content and retrieval": ["metadata", "people", "content"],
    "+ Facebook likes (pre-release model)": ["metadata", "people", "content", "popularity"],
    "+ audience response (full model)": ["metadata", "people", "content", "popularity", "audience"],
}


def gbm_predict(xtr: pd.DataFrame, ytr: np.ndarray, xte: pd.DataFrame, seed: int) -> tuple[np.ndarray, pd.Series]:
    lgbm = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=15, min_child_samples=20,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                             random_state=seed, verbose=-1).fit(xtr, ytr)
    cat = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6, random_seed=seed, verbose=0,
                            thread_count=-1).fit(xtr, ytr)
    imp = pd.Series(cat.get_feature_importance(), index=xtr.columns)
    return 0.5 * lgbm.predict(xte) + 0.5 * cat.predict(xte), imp


def rebuilt_fit_predict(tr: pd.DataFrame, te: pd.DataFrame, emb_tr, emb_te, groups, seed=0):
    fb = FeatureBuilder(groups, seed).fit(tr, emb_tr)
    xtr = fb.transform(tr, emb_tr, is_fit_rows=True)
    xte = fb.transform(te, emb_te)
    return gbm_predict(xtr, tr[TARGET].to_numpy(), xte[xtr.columns], seed)


def cv_and_test(fit_predict, train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, np.ndarray]:
    oof = np.zeros(len(train))
    for a, b in KFold(5, shuffle=True, random_state=0).split(train):
        oof[b] = fit_predict(train.iloc[a].reset_index(drop=True), train.iloc[b].reset_index(drop=True), a, b)
    pred = fit_predict(train, test, None, None)
    return {"cv": regression_metrics(train[TARGET], oof), "test": regression_metrics(test[TARGET], pred)}, pred


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load()
    train, test = split(df)
    print(f"{len(df)} films: {len(train)} train / {len(test)} test")
    for col in ("plot_keywords", "movie_title", "genres"):
        bert_cls(df, col)
    emb = bge(df)
    pos = pd.Series(np.arange(len(df)), index=df["imdb_id"])
    emb_train, emb_test = emb[pos[train["imdb_id"]].to_numpy()], emb[pos[test["imdb_id"]].to_numpy()]

    results, preds = {}, {"imdb_id": test["imdb_id"], "title": test["movie_title"], "year": test["title_year"],
                          "imdb_score": test[TARGET]}
    mean_pred = np.full(len(test), train[TARGET].mean())
    results["predict the training mean"] = {"test": regression_metrics(test[TARGET], mean_pred)}

    for name, drop in BASELINES.items():
        t0 = time.time()
        # The 2024 XGBoost (depth 10 on ~2,700 dense columns) takes minutes per fit on a CPU, so the
        # baselines are evaluated on the hold-out split only.
        pred = baseline.run(train, test, drop=drop)
        results[name], preds[name] = {"test": regression_metrics(test[TARGET], pred)}, pred
        print(f"{name:45s} test RMSE {results[name]['test']['rmse']:.4f}  R2 {results[name]['test']['r2']:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    importance = {}
    for name, groups in REBUILT.items():
        t0 = time.time()

        def fp(tr, te, a, b, g=groups):
            et = emb_train if a is None else emb_train[a]
            ee = emb_test if a is None else emb_train[b]
            p, imp = rebuilt_fit_predict(tr, te, et, ee, g)
            if a is None:
                importance[name] = imp
            return p

        res, pred = cv_and_test(fp, train, test)
        results[name], preds[name] = res, pred
        print(f"{name:45s} CV RMSE {res['cv']['rmse']:.4f}  test RMSE {res['test']['rmse']:.4f}  "
              f"R2 {res['test']['r2']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(preds).to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame(importance).to_csv(OUT / "importance.csv")


if __name__ == "__main__":
    main()
