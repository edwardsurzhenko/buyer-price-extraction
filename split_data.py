"""Разбиение по шаблону диалога без зависимости от GPU."""

import hashlib
import re

from spans import MASK, chats


def template(messages):
    # Диалоги, совпадающие после нормализации регистра, пробелов и чисел,
    # всегда попадают в одну и ту же часть выборки.
    key = "|".join(
        str(int(m["side"]))
        + re.sub(r"\s+", " ", re.sub(r"\d+", "#", MASK.sub("", m["text"]).lower())).strip()
        for m in messages
    )
    return hashlib.sha256(key.encode()).hexdigest()


def holdout(messages):
    return int(template(messages), 16) % 5 == 0


def get_data(path, check):
    train = list(chats(path / "train.csv"))
    if check:
        select = [holdout(m) for r, m, c in train]
        return (
            [d for d, s in zip(train, select) if not s],
            [d for d, s in zip(train, select) if s],
            [],
        )
    return train, list(chats(path / "val.csv")), list(chats(path / "test.csv"))
