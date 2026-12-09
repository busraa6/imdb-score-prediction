"""Ask a local instruction-tuned LLM (Qwen2.5-1.5B-Instruct, runs on CPU) for each test film's rating.

Three prompts:
  named      title, year, director and stars. The model may simply remember the film's rating
             from its training data, so this measures recall, not prediction.
  anonymous  only what describes the film without naming it: year, country, runtime, content
             rating, budget, genres, plot keywords.
  rag        the anonymous prompt plus the five most similar training films (bge-small retrieval
             on genres and plot keywords) and their ratings.

    python -m imdb_score.llm            # a few minutes on a GPU; too heavy for a laptop CPU
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import TARGET, load, split
from .embeddings import bge
from .train import OUT

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "You are a film expert. Answer with a single number between 1.0 and 10.0 and nothing else."
QUESTION = "What is this film's IMDb user rating? Answer with one number with one decimal, for example 6.4."


def _money(x: float) -> str:
    return "unknown" if pd.isna(x) else f"${x / 1e6:,.1f} million"


def describe(r: pd.Series) -> str:
    year = "unknown year" if pd.isna(r["title_year"]) else int(r["title_year"])
    lang = r["language"] if isinstance(r["language"], str) else "unknown"
    rating = r["content_rating"] if isinstance(r["content_rating"], str) else "unknown"
    return (f"Film from {r['country']} ({year}), language {lang}, {int(r['duration'])} minutes, "
            f"content rating {rating}, budget {_money(r['budget'])}.\nGenres: {r['genres'].replace('|', ', ')}.\n"
            f"Plot keywords: {r['plot_keywords'].replace('|', ', ')}.")


def prompt_named(r: pd.Series) -> str:
    year = "" if pd.isna(r["title_year"]) else f" ({int(r['title_year'])})"
    return (f"Film: {r['movie_title']}{year}, directed by {r['director_name']}, starring {r['actor_1_name']}, "
            f"{r['actor_2_name']} and {r['actor_3_name']}.\n{QUESTION}")


def prompt_anonymous(r: pd.Series) -> str:
    return f"{describe(r)}\n{QUESTION}"


def prompt_rag(r: pd.Series, neighbours: pd.DataFrame) -> str:
    lines = [f"{i + 1}. {describe(n)}\n   IMDb rating: {n[TARGET]:.1f}" for i, (_, n) in enumerate(neighbours.iterrows())]
    return ("The five most similar films in our database, with their ratings:\n" + "\n".join(lines) +
            f"\n\nNew film:\n{describe(r)}\n{QUESTION}")


@torch.no_grad()
def ask(prompts: list[str], batch: int = 16) -> list[str]:
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    answers, t0 = [], time.time()
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
        answers += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if (i // batch) % 20 == 0:
            print(f"    {i + len(enc['input_ids'])}/{len(texts)}  ({time.time() - t0:.0f}s)", flush=True)
    return answers


def parse(answer: str) -> float:
    m = re.search(r"\d+(\.\d+)?", answer)
    return float(np.clip(float(m.group()), 1, 10)) if m else np.nan


def main() -> None:
    df = load()
    train, test = split(df)
    emb = bge(df)
    pos = pd.Series(np.arange(len(df)), index=df["imdb_id"])
    e_tr, e_te = emb[pos[train["imdb_id"]].to_numpy()], emb[pos[test["imdb_id"]].to_numpy()]
    nearest = np.argsort(-(e_te @ e_tr.T), axis=1)[:, :5]

    variants = {
        "named": [prompt_named(r) for _, r in test.iterrows()],
        "anonymous": [prompt_anonymous(r) for _, r in test.iterrows()],
        "rag": [prompt_rag(r, train.iloc[nearest[i]]) for i, (_, r) in enumerate(test.iterrows())],
    }
    out = pd.DataFrame({"imdb_id": test["imdb_id"], "imdb_score": test[TARGET]})
    f = OUT / "llm_predictions.csv"
    if f.exists():
        out = pd.read_csv(f)
    for name, prompts in variants.items():
        if name in out:
            continue
        print(f"{name}: {len(prompts)} prompts, e.g.\n{prompts[0]}\n", flush=True)
        answers = ask(prompts)
        out[f"{name}_raw"] = answers
        out[name] = [parse(a) for a in answers]
        out.to_csv(f, index=False)
        print(f"  {name}: parsed {out[name].notna().mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
