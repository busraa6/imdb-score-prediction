"""Sentence embeddings of the plot text with three models of increasing size.

    bge-small   BAAI/bge-small-en-v1.5      33 M params, 384 dims, [CLS] pooling  (also runs in the browser)
    bge-large   BAAI/bge-large-en-v1.5     335 M params, 1024 dims, [CLS] pooling
    qwen3-0.6b  Qwen/Qwen3-Embedding-0.6B  600 M params, 1024 dims, last-token pooling (LLM-based, 2025)

Vectors are L2-normalised and cached as float16 .npy files in the order of films.parquet.

    python -m imdb_score.part2.embed --data /kaggle/input --out /kaggle/working/p2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .data import full_text, load, web_text

MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", "cls"),
    "bge-large": ("BAAI/bge-large-en-v1.5", "cls"),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last"),
}


@torch.no_grad()
def encode(texts: list[str], model_name: str, pooling: str, batch: int = 64, max_len: int = 256) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left" if pooling == "last" else "right")
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()
    order = np.argsort([len(t) for t in texts])  # similar lengths per batch: less padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        v = h[:, 0] if pooling == "cls" else h[:, -1]
        out[idx] = torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy().astype(np.float16)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/p2")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    films, _ = load(args.data)
    texts = [full_text(r) for _, r in films.iterrows()]
    print(f"{len(texts)} films; example text:\n{texts[0][:400]}\n", flush=True)
    for key in args.models:
        f = out / f"emb_{key}.npy"
        if f.exists():
            continue
        t0 = time.time()
        np.save(f, encode(texts, *MODELS[key]))
        print(f"{key}: {time.time() - t0:.0f}s", flush=True)
    # The website only has genres + a plot description, so its model uses that text alone.
    f = out / "emb_bge-small-web.npy"
    if not f.exists():
        np.save(f, encode([web_text(g, o) for g, o in zip(films["genres"], films["overview"])], *MODELS["bge-small"]))


if __name__ == "__main__":
    main()
