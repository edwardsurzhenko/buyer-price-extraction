"""Выбор ответа из оценок моделей, проверка метрики и запись CSV."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from spans import chats, score

REJECT = re.compile(
    r"(?:не готов[аы]?\b(?!.*\?)|не потяну|дорого\b|очень дорого|слишком дорого|"
    r"доплат(?:ить|ы)|наш[её]л\b|уже купил|уступите на |это дорого)"
)
PAST = re.compile(
    r"(?:продан[аоы]?|продал[иа]?|продаю|купил[аи]?|уехал[аои]?|брал[аи]?)\s+за$|"
    r"(?:скинете|скиньте|доплата|доплачу|сверху|скидку)\s*(?:на|в размере)?$"
)
LIMIT = re.compile(
    r"(?:мой максимум|бюджет(?:ом)?|потолок|на руках|рассчитываю|уложиться|"
    r"у меня только|могу предложить|готов дать|могу дать)\s*(?:это|в|на|до|за)?\s*[:—-]?$"
)


def magnitude(c):
    """Сравниваем только простые числа. Неявные разряды остаются неоднозначными."""
    s = re.sub(r"[\s’']", "", c.num)
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", s):
        return 0
    if re.fullmatch(r"\d+[.,]\d{1,2}", s):
        n = float(s.replace(",", "."))
    else:
        n = float(re.sub(r"[.,]", "", s)[:15])
    unit = c.unit.lower()
    if unit.startswith(("м", "лям")):
        n *= 1e6
    elif unit.startswith(("т", "к", "k")):
        n *= 1e3
    return n


def choose(spans, probs, threshold=0.45, adjust=True):
    ranked = []
    for i, (c, p) in enumerate(zip(spans, probs, strict=True)):
        price = c.price
        if adjust:
            left, right = c.left.strip().lower(), c.right.strip().lower()
            if PAST.search(left) or REJECT.match(right):
                continue
            if LIMIT.search(left) or re.match(
                r"^(?:могу (?:дать|предложить)|на руках|наличка\b)", right
            ):
                p += 0.25
            if c.upper:
                p += 0.12
            if c.lower:
                p *= 0.5
            # Сохраняем исходные пробелы при обратном порядке единицы и числа.
            prefix = re.search(r"\b(?:тысяч|тыщ|миллионов)\s+$", c.left, re.I)
            if prefix and c.num.isdigit() and not c.unit:
                price = prefix[0] + price
            suffix = re.match(r"/(?:мес(?:яц)?|час)\b|\s*\+\s*ку\b", c.right, re.I)
            if suffix:
                price += suffix[0]
        ranked.append((p, i, price, magnitude(c)))
    if not ranked:
        return "NONE"
    best = max(ranked)
    if best[0] < threshold:
        return "NONE"
    if adjust and best[3] > 0:
        # При близких оценках предпочитаем более высокое сопоставимое предложение.
        viable = [
            a
            for a in ranked
            if a[0] >= max(threshold - 0.05, best[0] - 0.27) and best[3] <= a[3] <= best[3] * 1.5
        ]
        best = max(viable, key=lambda a: (a[3], a[0], a[1]))
    return best[2]


def predict(data, probs, **kwargs):
    offset = 0
    for row, msgs, spans in data:
        end = offset + len(spans)
        price = choose(spans, probs[offset:end], **kwargs)
        if not price or (
            price != "NONE" and not any(price in m["text"] for m in msgs if not m["side"])
        ):
            raise ValueError("Ответ не найден в репликах покупателя")
        yield price
        offset = end
    if offset != len(probs):
        raise ValueError("Число кандидатов не совпадает с файлом оценок")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--scores", type=Path, default=Path("scores.npz"))
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    val, test = [list(chats(args.data / (n + ".csv"))) for n in ("val", "test")]
    with np.load(args.scores) as z:
        bert = np.mean([z["bert" + str(s)] for s in (42, 123, 907)], axis=0)
        trees = z["trees"]
    blend = (bert + trees) / 2
    for name, probs, adjust in [
        ("RuBERT", bert, False),
        ("CatBoost", trees, False),
        ("Blend", blend, False),
        ("Final", blend, True),
    ]:
        answers = list(predict(val + test, probs, adjust=adjust))
        print(name, score([r for r, _, _ in val], answers[: len(val)], verbose=adjust))
    ids = [r["chat_id"] for r, _, _ in test]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Пустой или повторный chat_id")
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ids, answers[len(val) :], strict=True))


if __name__ == "__main__":
    main()
