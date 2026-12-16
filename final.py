"""Сборка итогового CSV из четырёх источников оценок. Без обучения."""

import argparse
import csv
from pathlib import Path

import numpy as np

from compare import original, paired
from predict import choose, predict
from spans import VERTICALS, score
from split_data import get_data


def cutoffs(data, predictions):
    """Половина F1 опорной модели в каждой категории на контроле внутри train."""
    cut = {}
    for v in VERTICALS:
        pairs = [
            (r["target"], p)
            for (r, _, _), p in zip(data, predictions, strict=True)
            if r["vertical"] == v
        ]
        t = sum(g != "NONE" for g, p in pairs)
        n = sum(p != "NONE" for g, p in pairs)
        c = sum(g == p != "NONE" for g, p in pairs)
        cut[v] = c / max(1, t + n)
    return cut


def rank_scores(name, size):
    scores = np.load(name)
    if scores.shape != (2, size) or not np.isfinite(scores).all():
        raise ValueError(f"Проверьте оценки в {name}")
    return scores.mean(0)


def reference(data, check):
    mode = "check" if check else "full"
    base = np.load("check_baseline42.npy")[0] if check else original("scores.npz")
    size = sum(len(cs) for _, _, cs in data)
    if base.shape != (size,) or not np.isfinite(base).all():
        raise ValueError("Оценки не соответствуют числу кандидатов")
    rank = rank_scores(mode + "_large42.npy", size)
    return base, rank, list(predict(data, (base + rank) / 2))


def blend(data, base, rank, cut, check):
    mode = "check" if check else "full"
    rel = rank_scores(mode + "_relations.npy", len(base))
    extended = rank_scores(mode + "_extended137.npy", len(base))
    scores = np.stack([base, rank, rel, extended])
    k = 0
    for row, msgs, cs in data:
        p = scores[:, k : k + len(cs)].mean(0)
        price = choose(cs, p, threshold=cut[row["vertical"]])
        if not price or (
            price != "NONE" and not any(price in m["text"] for m in msgs if not m["side"])
        ):
            raise ValueError("Ответ не найден у покупателя")
        yield price
        k += len(cs)


def report(data, old, new):
    rows = [r for r, _, _ in data]
    print("Reference", score(rows, old, False))
    print("Final", score(rows, new))
    print("Paired 95% CI for delta", paired(data, old, new))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--check", action="store_true", help="Также оценить на контроле внутри train"
    )
    args = parser.parse_args()
    _, control, _ = get_data(args.data, True)
    b, r, ref = reference(control, True)
    cut = cutoffs(control, ref)
    print("Thresholds", cut)
    if args.check:
        report(control, ref, list(blend(control, b, r, cut, True)))
    _, val, test = get_data(args.data, False)
    b, r, ref = reference(val + test, False)
    ans = list(blend(val + test, b, r, cut, False))
    report(val, ref[: len(val)], ans[: len(val)])
    ids = [row["chat_id"] for row, _, _ in test]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Пустой или повторный идентификатор")
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ids, ans[len(val) :], strict=True))
    print("Rows", len(ids))


if __name__ == "__main__":
    main()
