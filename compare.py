"""Оценка изменений на уровне диалогов, стратифицированная по категориям."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from predict import predict
from spans import VERTICALS, score
from split_data import get_data, template


def paired(data, old, new, draws=5000):
    # Перевыбираем группы похожих диалогов в каждой категории целиком.
    rng = np.random.default_rng(17)
    deltas = []
    for v in VERTICALS:
        groups = {}
        for (r, m, _), o, n in zip(data, old, new, strict=True):
            if r["vertical"] != v:
                continue
            t = r["target"]
            key = template(m)
            groups.setdefault(key, np.zeros(5, dtype=np.int64))[:] += [
                t != "NONE",
                o != "NONE",
                o == t != "NONE",
                n != "NONE",
                n == t != "NONE",
            ]
        table = Counter(map(tuple, groups.values()))
        freq = np.asarray(list(table.values()))
        counts = rng.multinomial(freq.sum(), freq / freq.sum(), size=draws)
        t, p, c, q, d = (counts @ np.asarray(list(table), dtype=np.int64)).T
        deltas.append(2 * d / np.maximum(t + q, 1) - 2 * c / np.maximum(t + p, 1))
    return np.quantile(np.mean(deltas, axis=0), [0.025, 0.975])


def compare(data, old, new):
    rows = [r for r, _, _ in data]
    a = score(rows, old)
    b = score(rows, new)
    print(
        f"old={a:.5f}, new={b:.5f}, delta={b - a:+.5f}, paired bootstrap 95% {paired(data, old, new)}"
    )
    print("changed", sum(i != j for i, j in zip(old, new, strict=True)))


def original(path):
    with np.load(path) as z:
        return (z["trees"] + np.mean([z["bert" + str(k)] for k in (42, 123, 907)], axis=0)) / 2


def combine(base, ranks):
    return np.mean([base] + [r.mean(axis=0) for r in ranks], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--scores", type=Path, default=Path("scores.npz"))
    p.add_argument("--folder", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("answer.csv"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--models", nargs="+", choices=["base", "large"], default=["large"])
    args = p.parse_args()
    _, val, test = get_data(args.data, args.check)
    prefix = "check_" if args.check else "full_"
    base = np.load(args.folder / "check_baseline42.npy")[0] if args.check else original(args.scores)
    ranks = []
    for model in args.models:
        rank = np.load(args.folder / (prefix + model + "42.npy"))
        if not np.isfinite(rank).all() or rank.shape != (2, len(base)):
            raise ValueError("Неверный массив оценок")
        ranks.append(rank)
        print(
            model,
            score(
                [r for r, _, _ in val],
                list(predict(val + test, rank.mean(axis=0)))[: len(val)],
                verbose=False,
            ),
        )
    a = list(predict(val + test, base))
    b = list(predict(val + test, combine(base, ranks)))
    compare(val, a[: len(val)], b[: len(val)])
    if args.check:
        return
    ids = [r["chat_id"] for r, _, _ in test]
    assert len(set(ids)) == len(ids) and all(ids)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        w.writerows(zip(ids, b[len(val) :], strict=True))


if __name__ == "__main__":
    main()
