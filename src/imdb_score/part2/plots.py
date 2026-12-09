"""Part 2 figures.  python -m imdb_score.part2.plots --out /kaggle/working/p2"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def family(name: str) -> tuple[str, str]:
    if name.startswith("text:"):
        return "plot text only", BLUE
    if "mean" in name:
        return "baseline", GRAY
    if name.startswith("metadata") and "text" not in name:
        return "no text", ORANGE
    return "text + people + metadata", AQUA


def models(metrics: dict, fig_dir: Path) -> None:
    items = sorted(metrics.items(), key=lambda kv: -kv[1]["test"]["rmse"])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1.2))
    y = np.arange(len(items))
    seen = set()
    for i, (name, m) in enumerate(items):
        fam, c = family(name)
        ax.barh(i, m["test"]["rmse"], color=c, height=0.62, label=None if fam in seen else fam)
        seen.add(fam)
        ax.text(m["test"]["rmse"] + 0.01, i, f"{m['test']['rmse']:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [n.replace(" (LightGBM)", "") for n, _ in items], fontsize=8.5)
    lo = min(m["test"]["rmse"] for _, m in items)
    ax.set_xlim(lo - 0.15, max(m["test"]["rmse"] for _, m in items) + 0.08)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test RMSE on films from 2021-2025 (lower is better)")
    ax.set_title("What predicts an IMDb rating of a future film", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    fig.savefig(fig_dir / "part2_models.png")
    plt.close(fig)


def learning_curve(curve: list, fig_dir: Path) -> None:
    c = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for col, color, label in (("text_ridge_test_rmse", BLUE, "plot text only"),
                              ("combined_test_rmse", AQUA, "text + people + metadata")):
        ax.plot(c["train_films"], c[col], color=color, lw=2, marker="o", ms=7, mec="white")
        ax.annotate(label, (c["train_films"].iloc[-1], c[col].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("training films (log scale)")
    ax.set_ylabel("test RMSE")
    ax.set_title("Test RMSE as the training set grows", loc="left")
    ax.set_xlim(c["train_films"].min() / 1.4, c["train_films"].max() * 4)
    fig.savefig(fig_dir / "part2_learning_curve.png")
    plt.close(fig)


def llm(llm_metrics: dict, fig_dir: Path) -> None:
    res = llm_metrics["results"]
    periods = list(res)
    cols = [("llm_named", "LLM, title given", ORANGE), ("llm_anonymous", "LLM, no title", GRAY),
            ("llm_rag", "LLM + retrieved facts (RAG)", BLUE), ("combined_model", "trained model", AQUA)]
    cols = [c for c in cols if any(c[0] in res[p] for p in periods)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / len(cols)
    for k, (col, label, color) in enumerate(cols):
        vals = [res[p].get(col, {}).get("spearman", np.nan) for p in periods]
        xs = np.arange(len(periods)) + (k - (len(cols) - 1) / 2) * w
        ax.bar(xs, vals, width=w * 0.92, color=color, label=label)
        for x, v in zip(xs, vals):
            if np.isnan(v):
                continue
            ax.text(x, v + 0.01 if v >= 0 else v - 0.01, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(np.arange(len(periods)), [f"{p}\nn = {llm_metrics['n'][p]}" for p in periods])
    ax.set_ylabel("Spearman correlation with the real rating")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    ax.set_title("Local LLM vs trained model, before and after the LLM's release", loc="left")
    ax.legend(fontsize=8.5, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(fig_dir / "part2_llm.png")
    plt.close(fig)


def importance(imp: pd.DataFrame, fig_dir: Path) -> None:
    g = imp.groupby("group")["gain"].sum().sort_values()
    colors = {"retrieval": BLUE, "text": BLUE, "careers": AQUA, "metadata": ORANGE}
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.barh(g.index, g.values, color=[colors.get(i, GRAY) for i in g.index], height=0.6)
    for i, v in enumerate(g.values):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of LightGBM split gain (%)")
    ax.set_title("Where the combined model's information comes from", loc="left")
    fig.savefig(fig_dir / "part2_importance.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/p2")
    args = ap.parse_args()
    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models(json.loads((out / "metrics.json").read_text()), fig_dir)
    learning_curve(json.loads((out / "learning_curve.json").read_text()), fig_dir)
    importance(pd.read_csv(out / "importance.csv", index_col=0), fig_dir)
    if (out / "llm_metrics.json").exists():
        llm(json.loads((out / "llm_metrics.json").read_text()), fig_dir)
    print(sorted(p.name for p in fig_dir.iterdir()))


if __name__ == "__main__":
    main()
