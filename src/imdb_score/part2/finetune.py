"""Fine-tune ModernBERT-base (2024) to predict the rating directly from the plot text.

Trained on the train years, best epoch chosen on the validation years, predictions saved for
validation and test (the final blend is fitted on validation only).

    python -m imdb_score.part2.finetune --data /kaggle/input --out /kaggle/working/p2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import full_text, load, split_index

MODEL = "answerdotai/ModernBERT-base"


def batches(enc: dict, y: np.ndarray | None, idx: np.ndarray, size: int, tok, device):
    for i in range(0, len(idx), size):
        b = idx[i:i + size]
        feats = tok.pad({"input_ids": [enc["input_ids"][j] for j in b],
                         "attention_mask": [enc["attention_mask"][j] for j in b]}, return_tensors="pt")
        feats = {k: v.to(device) for k, v in feats.items()}
        yield feats, (torch.tensor(y[b], dtype=torch.float32, device=device) if y is not None else None)


@torch.no_grad()
def predict(model, enc, idx, tok, device, size: int = 128) -> np.ndarray:
    model.eval()
    order = idx[np.argsort([len(enc["input_ids"][j]) for j in idx])]
    out, pos = {}, 0
    for feats, _ in batches(enc, None, order, size, tok, device):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = model(**feats).logits.float().squeeze(-1).cpu().numpy()
        out.update(zip(order[pos:pos + len(p)], p))
        pos += len(p)
    return np.array([out[j] for j in idx])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/p2")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="use only N training films (smoke tests)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finetune_pred.npz").exists():
        print("fine-tuning already done")
        return
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    films, _ = load(args.data)
    sp = split_index(films)
    tr = sp["train"][:args.limit] if args.limit else sp["train"]
    y = films["rating"].to_numpy(np.float32)
    mu, sd = y[tr].mean(), y[tr].std()
    ys = (y - mu) / sd

    tok = AutoTokenizer.from_pretrained(args.model)
    enc = tok([full_text(r) for _, r in films.iterrows()], truncation=True, max_length=args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    rng = np.random.default_rng(0)

    history, best, best_state = [], np.inf, None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        # shuffle, then sort within chunks by length for speed
        perm = rng.permutation(tr)
        chunks = [sorted(perm[i:i + args.batch * 50], key=lambda j: len(enc["input_ids"][j]))
                  for i in range(0, len(perm), args.batch * 50)]
        order = np.concatenate([np.array(c) for c in chunks])
        total, n = 0.0, 0
        for feats, yb in batches(enc, ys, order, args.batch, tok, device):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                pred = model(**feats).logits.float().squeeze(-1)
            loss = torch.nn.functional.mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(yb), n + len(yb)
        pv = predict(model, enc, sp["valid"], tok, device) * sd + mu
        rmse = float(np.sqrt(np.mean((pv - y[sp["valid"]]) ** 2)))
        history.append({"epoch": epoch + 1, "train_mse_std": total / n, "valid_rmse": rmse,
                        "minutes": round((time.time() - t0) / 60, 1)})
        print(history[-1], flush=True)
        if rmse < best:
            best, best_state = rmse, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pv = predict(model, enc, sp["valid"], tok, device) * sd + mu
    pt = predict(model, enc, sp["test"], tok, device) * sd + mu
    np.savez(out / "finetune_pred.npz", valid=pv, test=pt)
    (out / "finetune_history.json").write_text(json.dumps({"model": args.model, "history": history}, indent=1))


if __name__ == "__main__":
    main()
