"""Can a local LLM rate films it has never seen? A clean memorisation test.

Qwen2.5-3B-Instruct was released in September 2024. Test films from 2021-2022 existed (with their
IMDb ratings) in its training data; films from 2025 did not. Three prompts per film:

  named      title + year + genres + plot          (the model may simply remember the rating)
  anonymous  year + genres + plot, no title        (it has to judge the plot)
  rag        anonymous + retrieved facts: the 8 most similar TRAINING films (by plot embedding) with
             their ratings, and the director's record before this film (from the Spark career table)

If the named prompt is much better than the anonymous one on 2021-2022 films but not on 2025 films,
the gap is memorisation, not understanding.

    python -m imdb_score.part2.llm --data /kaggle/input --out /kaggle/working/p2
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..data import regression_metrics
from .data import genres_text, load, split_index

MODEL = "Qwen/Qwen2.5-3B-Instruct"
PERIODS = {"2021-2022 (seen in training)": (2021, 2022), "2025 (after the model's release)": (2025, 2025)}
SYSTEM = "You are a film critic. Answer with a single IMDb rating between 1.0 and 10.0 and nothing else."


def plot(r: pd.Series, n: int = 600) -> str:
    o = r["overview"].strip()
    return o if len(o) <= n else o[:n].rsplit(" ", 1)[0] + "..."


def prompt_named(r: pd.Series) -> str:
    return (f"Film: {r['primaryTitle']} ({int(r['year'])})\nGenres: {genres_text(r['genres'])}\n"
            f"Plot: {plot(r)}\nWhat is this film's IMDb rating?")


def prompt_anonymous(r: pd.Series) -> str:
    return (f"An unnamed film from {int(r['year'])}.\nGenres: {genres_text(r['genres'])}\n"
            f"Plot: {plot(r)}\nWhat IMDb rating would this film get?")


def prompt_rag(r: pd.Series, neighbours: pd.DataFrame) -> str:
    lines = [f"- {genres_text(n['genres'])}; {plot(n, 160)} -> rated {n['rating']:.1f}" for _, n in neighbours.iterrows()]
    if r.get("director_prior_n", 0) and r["director_prior_n"] > 0:
        career = (f"The director's {int(r['director_prior_n'])} earlier rated films averaged "
                  f"{r['director_prior_mean']:.1f}.")
    else:
        career = "The director has no earlier rated films."
    return (prompt_anonymous(r).rsplit("\n", 1)[0]
            + f"\n\nFacts retrieved from a film database:\n{career}\nFilms with the most similar plots:\n"
            + "\n".join(lines) + "\nWhat IMDb rating would this film get?")


def ask(prompts: list[str], model_name: str, batch: int = 8) -> list[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    order = np.argsort([len(t) for t in texts])
    answers = [""] * len(texts)
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, seq in zip(idx, out[:, enc["input_ids"].shape[1]:]):
            answers[j] = tok.decode(seq, skip_special_tokens=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return answers


def parse(answer: str) -> float:
    m = re.search(r"\d+(\.\d+)?", answer)
    return float(np.clip(float(m.group()), 1, 10)) if m else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/p2")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--per-period", type=int, default=500)
    ap.add_argument("--embedding", default="bge-large")
    args = ap.parse_args()
    out = Path(args.out)
    films, _ = load(args.data)
    sp = split_index(films)
    tr = sp["train"]
    f = out / f"emb_{args.embedding}.npy"
    emb = np.load(f if f.exists() else sorted(out.glob("emb_*.npy"))[0]).astype(np.float32)

    rng = np.random.default_rng(0)
    rows = []
    for name, (a, b) in PERIODS.items():
        idx = np.flatnonzero(films["year"].between(a, b).to_numpy())
        idx = np.sort(rng.choice(idx, min(args.per_period, len(idx)), replace=False))
        rows += [(i, name) for i in idx]
    sample = films.iloc[[i for i, _ in rows]].copy()
    sample["period"] = [p for _, p in rows]
    sample["row"] = [i for i, _ in rows]

    sims = emb[sample["row"].to_numpy()] @ emb[tr].T
    nn = np.argsort(-sims, axis=1)[:, :8]
    prompts = {
        "named": [prompt_named(r) for _, r in sample.iterrows()],
        "anonymous": [prompt_anonymous(r) for _, r in sample.iterrows()],
        "rag": [prompt_rag(r, films.iloc[tr[nn[k]]]) for k, (_, r) in enumerate(sample.iterrows())],
    }
    print(prompts["rag"][0], "\n", flush=True)
    t0 = time.time()
    for key, ps in prompts.items():
        sample[f"llm_{key}"] = [parse(a) for a in ask(ps, args.model)]
        print(f"{key}: {time.time() - t0:.0f}s, unparsed {sample[f'llm_{key}'].isna().sum()}", flush=True)

    preds = out / "test_predictions.parquet"
    gbm_col = None
    if preds.exists():
        tp = pd.read_parquet(preds)
        gbm_col = next((c for c in tp.columns if c.startswith("metadata + careers +")), None)
        if gbm_col:
            sample = sample.merge(tp[["tconst", gbm_col]].rename(columns={gbm_col: "combined_model"}), on="tconst", how="left")

    metrics = {"model": args.model, "n": {}, "results": {}}
    cols = [f"llm_{k}" for k in prompts] + (["combined_model"] if gbm_col else [])
    for period, g in sample.groupby("period"):
        metrics["n"][period] = len(g)
        for c in cols:
            ok = g[c].notna()
            if ok.sum() < 3:
                continue
            m =regression_metrics(g.loc[ok, "rating"].to_numpy(), g.loc[ok, c].to_numpy())
            m["spearman"] = float(spearmanr(g.loc[ok, "rating"], g.loc[ok, c]).statistic)
            m["mean_prediction"] = float(g.loc[ok, c].mean())
            m["share_most_common_answer"] = float(g.loc[ok, c].value_counts(normalize=True).iloc[0])
            metrics["results"].setdefault(period, {})[c] = m
    metrics["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "llm_metrics.json").write_text(json.dumps(metrics, indent=2))
    keep = ["tconst", "primaryTitle", "year", "period", "rating"] + cols
    sample[keep].to_csv(out / "llm_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
