"""README figures.  python -m imdb_score.plots"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import TARGET, load, regression_metrics, split  # noqa: E402
from .train import OUT  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "docs" / "figures"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def correlations(df: pd.DataFrame) -> None:
    cols = ["num_voted_users", "num_user_for_reviews", "num_critic_for_reviews", "duration", "movie_facebook_likes",
            "gross", "director_facebook_likes", "cast_total_facebook_likes", "budget", "facenumber_in_poster",
            "title_year"]
    post = {"num_voted_users", "num_user_for_reviews", "num_critic_for_reviews", "movie_facebook_likes", "gross"}
    r = df[cols + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(r))
    colors = [ORANGE if c in post else BLUE for c in r.index]
    ax.hlines(y, 0, r.values, color=GRID, lw=2)
    ax.scatter(r.values, y, c=colors, s=60, edgecolors="white", linewidths=1.2, zorder=3)
    for yi, v in zip(y, r.values):
        ax.annotate(f"{v:+.2f}", (v, yi), xytext=(8 if v >= 0 else -8, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, r.index)
    ax.set_xlim(-0.35, 0.55)
    ax.set_xlabel("Spearman correlation with IMDb score")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], c=ORANGE, s=50, label="known only after release")
    ax.scatter([], [], c=BLUE, s=50, label="known before release")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Which numeric columns move with the score", loc="left")
    fig.savefig(FIG / "correlations.png")
    plt.close(fig)


def ablation(metrics: dict) -> None:
    rows = [(k, v["test"]["rmse"], v.get("cv", {}).get("rmse")) for k, v in metrics.items()]
    labels = [r[0] for r in rows][::-1]
    test = [r[1] for r in rows][::-1]
    cv = [r[2] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(rows))
    color = [GRAY if "mean" in lbl else ORANGE if "2024" in lbl else BLUE for lbl in labels]
    ax.scatter(test, y, c=color, s=70, edgecolors="white", linewidths=1.2, zorder=3, label="hold-out test")
    ax.scatter([c if c is not None else np.nan for c in cv], y, facecolors="none", edgecolors=color, s=50,
               linewidths=1.5, zorder=3, label="5-fold CV")
    for yi, v, c in zip(y, test, cv):
        ax.annotate(f"{v:.3f}", (max(v, c or v), yi), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=INK2)
    ax.set_yticks(y, labels)
    ax.set_xlabel("RMSE (IMDb score points, lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5)
    ax.set_title("2024 pipeline vs rebuilt model, feature groups added in order", loc="left")
    fig.savefig(FIG / "ablation.png")
    plt.close(fig)


def predicted_vs_actual(pred: pd.DataFrame) -> None:
    cols = [("+ Facebook likes (pre-release model)", "Pre-release model", BLUE),
            ("+ audience response (full model)", "Full model (with votes and reviews)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for ax, (col, title, c) in zip(axes, cols):
        m = regression_metrics(pred[TARGET], pred[col])
        ax.scatter(pred[TARGET], pred[col], s=9, color=c, alpha=0.45, edgecolors="none")
        ax.plot([1.5, 9.5], [1.5, 9.5], color=INK2, lw=1, ls="--")
        ax.set(xlim=(1.5, 9.5), ylim=(1.5, 9.5), xlabel="Actual IMDb score")
        ax.set_title(f"{title}\nRMSE {m['rmse']:.3f}, R² {m['r2']:.2f}", loc="left", fontsize=10.5)
    axes[0].set_ylabel("Predicted")
    fig.tight_layout()
    fig.savefig(FIG / "predicted_vs_actual.png")
    plt.close(fig)


def importance(imp: pd.DataFrame) -> None:
    s = imp["+ Facebook likes (pre-release model)"].dropna().sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = np.arange(len(s))
    ax.barh(y, s.values, color=BLUE, height=0.6)
    ax.set_yticks(y, s.index)
    ax.set_xlabel("CatBoost importance (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Pre-release model: 15 most used features", loc="left")
    fig.savefig(FIG / "importance.png")
    plt.close(fig)


def llm_memorisation(llm: pd.DataFrame, pred: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Rank correlation with the true score per popularity quintile. Correlation, not error, because
    the LLM's answers are biased upwards: errors shrink for popular films simply because those
    films are rated higher, closer to what the LLM answers anyway."""
    d = llm.merge(pred[["imdb_id", "+ Facebook likes (pre-release model)"]], on="imdb_id")
    d = d.merge(test[["imdb_id", "num_voted_users"]], on="imdb_id")
    d["popularity_q"] = pd.qcut(d["num_voted_users"], 5, labels=False)
    series = [("named", "LLM, named film", ORANGE, "o"), ("anonymous", "LLM, anonymous", GRAY, "s"),
              ("rag", "LLM, anonymous + 5 retrieved films", AQUA, "D"),
              ("+ Facebook likes (pre-release model)", "Pre-release GBM", BLUE, "^")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    summary = {}
    for col, label, c, mk in series:
        if col not in d:
            continue
        ok = d[col].notna()
        g = d[ok]
        rho = g.groupby("popularity_q").apply(lambda x, cc=col: x[cc].corr(x[TARGET], method="spearman"))
        summary[label] = {**regression_metrics(g[TARGET], g[col]), "parsed": float(ok.mean()),
                          "mean_prediction": float(g[col].mean()), "std_prediction": float(g[col].std()),
                          "spearman": float(g[col].corr(g[TARGET], method="spearman")),
                          "spearman_by_popularity_quintile": [round(float(r), 3) for r in rho.values]}
        ax.plot(rho.index, rho.values, color=c, lw=2, marker=mk, ms=7, mec="white", label=label)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(5), ["least voted\n20%", "2nd", "3rd", "4th", "most voted\n20%"])
    ax.set_xlabel("Test films grouped by number of IMDb votes")
    ax.set_ylabel("Spearman correlation with true score")
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Naming the film helps the LLM only for well-known films", loc="left")
    fig.savefig(FIG / "llm_by_popularity.png")
    plt.close(fig)
    return summary


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    _, test = split(df)
    metrics = json.loads((OUT / "metrics.json").read_text())
    pred = pd.read_csv(OUT / "test_predictions.csv")
    correlations(df)
    ablation(metrics)
    predicted_vs_actual(pred)
    importance(pd.read_csv(OUT / "importance.csv", index_col=0))
    if (OUT / "llm_predictions.csv").exists():
        summary = llm_memorisation(pd.read_csv(OUT / "llm_predictions.csv"), pred, test)
        (OUT / "llm_metrics.json").write_text(json.dumps(summary, indent=2))
        for k, v in summary.items():
            print(f"{k:40s} RMSE {v['rmse']:.3f}  MAE {v['mae']:.3f}  R2 {v['r2']:.3f}  parsed {v['parsed']:.1%}")


if __name__ == "__main__":
    main()
