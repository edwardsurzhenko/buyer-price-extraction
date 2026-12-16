"""Запуск эксперимента с сохранением оценок для повторного выбора порога."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from encoder import MODEL, train_bert
from spans import chats, score
from trees import train_trees


def report(dev, probs):
    it = iter(probs)
    ans = []
    for row, _, spans in dev:
        best = max([(next(it), c.price) for c in spans] + [(0.45, "NONE")])
        ans.append(best[1])
    print("Macro F1:", score([r for r, _, _ in dev], ans), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("scores.npz"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    train, val, test = [
        list(chats(args.data / (name + ".csv"))) for name in ("train", "val", "test")
    ]
    results = {}
    for seed in (42, 123, 907):
        print("RuBERT seed", seed, flush=True)
        preds = list(train_bert(train, val + test, args.model, seed=seed, device=args.device))
        results["bert" + str(seed)] = np.mean(preds[-2:], axis=0)
        report(val, results["bert" + str(seed)])
        np.savez(args.out, **results)
    print("CatBoost", flush=True)
    results["trees"] = train_trees(train, val + test)
    report(val, results["trees"])
    np.savez(args.out, **results)


if __name__ == "__main__":
    main()
