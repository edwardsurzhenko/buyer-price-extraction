"""Отдельная модель для числовых признаков, слов и контекста торга."""

import re
from functools import lru_cache

import numpy as np
from catboost import CatBoostClassifier

from spans import MASK, VERTICALS

BUY = r"заб[еи]|беру|брать|куп[ил]|куплю|покуп|возьм|готов|взял|приобрет|забрал|заберу|забрать"
SELL = r"отда|прода|уступ|соглас|отпуст|отдат|отдад|рассмотр|интерес|устро|отд[ае]ш|пойдет|договор|потян|реальн|можно|сможете|сдела"
OFFER = r"предлаг|предлож|даю|дам\b|дава[ий]|да[ею]м|дал бы|готов|выкуп|рассмотр|вариант|могу|прошу|хочу|хотел|оцени|рассчит"
LIMIT = r"бюдж|макс|предел|потолок|рассчит|расчет|рассчи|на руках|есть|налич|нал\b|деньг|денег|край|больше|располага|вложи|уложи|ориентир|в район|финанс|устрои|смож[уе]"
MONEY = r"цен[аеуыой]|торг|стоим|дешев|дорог|за сколько|скид|скин|сколько|стоит|оплат|запла|платить"
OTHER = r"скин|скид|сброс|сбить|минус|доплат|обмен|достав|пересыл|аванс|залог|рынк|стоят|стоит|объявлен|видел|продают|купил|предлагают|брали|брал|продаю"
REPLY = r"нет|не |отда|прода|мало|смеш|хорош|низк|предлож|соглас|цен|дорог|торг|интерес|дава|край|готов|миним|подума|берите|забира|устро|за такую|дешев"
ASK = r"сколько|почем|стоим|какая|какой|какую|скок|целесообр"
NONPRICE = r"^\s*(?:шт|кг|человек|дн|сут|час|год|лет|месяц|км|см|кв|метр|соток|литр|тон|м2|м²|куб|спал|комн|этаж|минут|%|раз|ноч|дня|день|размер|года|взрос|реб|мест|машин|г\.|:\d|/\d)"
PATTERNS = (BUY, SELL, OFFER, LIMIT, MONEY, OTHER, ASK)


@lru_cache(maxsize=256)
def regex(p):
    return re.compile(p)


def has(p, s):
    return int(bool(regex(p).search(s)))


def norm(s):
    return s.lower().replace("ё", "е").strip()


def amount(c):
    digits = re.sub(r"\D", "", c.num)
    n = float(digits[:12] or 0)
    if re.fullmatch(r"\d+[.,]\d{1,2}", c.num):
        n = float(c.num[:20].replace(",", "."))
    unit = norm(c.unit)
    if unit.startswith(("м", "лям")):
        n *= 1e6
    elif unit.startswith(("т", "к", "k")):
        n *= 1e3
    return n


def features(row, messages, cs):
    vals = [amount(c) for c in cs]
    sellers = [norm(MASK.sub(" ", m["text"])) for m in messages if m["side"]]
    numbers = [float(x) for s in sellers for x in re.findall(r"\d{1,10}", s)]
    for j, c in enumerate(cs):
        i = c.index
        n = vals[j]
        left, right = norm(c.left), norm(c.right)
        prev, following = norm(c.prev), norm(c.following)
        before = norm(messages[i - 1]["text"]) if i else ""
        after = norm(messages[i + 1]["text"]) if i + 1 < len(messages) else ""
        unit = norm(c.unit)
        digits = re.sub(r"\D", "", c.num)
        near = left[-42:] + " # " + right[:42]
        # Формат и величина, место среди других сумм, похожие числа у продавца.
        x = [row["vertical"] == v for v in VERTICALS]
        x += [
            len(digits),
            len(digits.rstrip("0")),
            len(digits) - len(digits.rstrip("0")),
            n,
            n % 10,
            n % 50,
            n % 100,
            n % 1000,
            1900 <= n <= 2030,
            n <= 24,
            n == max(vals),
            n == min(vals),
            sum(a > n for a in vals),
            vals.count(n),
            n in numbers,
            min([abs(a / (n + 1e-5) - 1) for a in numbers] + [10]),
            any(0.99 * n < a < 1.55 * n for a in numbers),
            any(0.5 * n < a < n for a in numbers),
            len(unit),
            bool(unit),
            has(r"[р₽$€]", unit),
            has(r"ты|мл|мил|лям|к|^т", unit),
            unit == "м",
            "." in c.num,
            "," in c.num,
            " " in c.num,
            c.lower,
            c.upper,
        ]
        x += [
            len(cs),
            j,
            len(cs) - j - 1,
            c.count,
            c.pos,
            c.count - c.pos - 1,
            len(messages),
            len(sellers),
            i,
            len(messages) - i - 1,
            i / len(messages),
            i > 0 and messages[i - 1]["side"],
            i + 1 < len(messages) and messages[i + 1]["side"],
            len(left),
            len(right),
            len(left) + len(right),
            len(before),
            len(after),
            len(prev),
            len(following),
            len(re.sub(r"[^а-я]", "", left + right)),
        ]
        x += [
            has(p, left)
            for p in (
                r"\bза$",
                r"\bдо$",
                r"\bпо$",
                r"\bна$",
                r"\b(от|в|из|с|после|к|про|на|около|более)$",
                r"\bза\b.{0,14}$",
                r"\bза\b",
                r"\bдо\b",
                r"\d\s*[-:./]$",
                r"\d",
                r"\?",
            )
        ]
        x += [
            has(p, right)
            for p in (
                NONPRICE,
                r"^\?",
                r"\?",
                r"^за\b",
                r"^по\b",
                r"\d",
                r"^[-:./]\s*\d",
                r"^на\b",
                r"^и\b",
                r"^\W*$",
                r"^(?:будет|стоит|это|получается|правильно)",
            )
        ]
        for s in (left[-18:], right[:18], near, left + " " + right, prev, following, before, after):
            x.extend(has(p, s) for p in PATTERNS)
        for s in (after, following):
            x.extend(
                has(p, s)
                for p in (
                    REPLY,
                    r"\bнет\b",
                    r"не ",
                    r"\d",
                    r"\bда\b",
                    r"\?",
                    r"торг|предлож|мало|смеш|отда|забир",
                )
            )
        x += [
            has(
                r"бюдж|за сколько|ваш[аиу] (?:цен|предлож)|на какую|сколько (?:да|готов)|предлаг|хотите|планиру",
                prev,
            ),
            has(r"бюдж|макс|потолок|предел|на руках|налич|нал\b", near),
            has(r"скин|доплат|достав|скидк|обмен", near),
            has(r"за\s*$", left) and has(BUY + "|" + SELL, near),
        ]
        yield x


def matrix(data):
    return np.asarray([x for row, m, cs in data for x in features(row, m, cs)], dtype=np.float32)


def train_trees(train, dev):
    x, z = matrix(train), matrix(dev)
    y = [int(c.price == right["target"]) for right, m, cs in train for c in cs]
    predictions = []
    for depth, seed in [(6, 11), (7, 31), (6, 88)]:
        clf = CatBoostClassifier(
            iterations=530,
            depth=depth,
            learning_rate=0.08,
            l2_leaf_reg=2,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
        )
        clf.fit(x, y)
        predictions.append(clf.predict_proba(z)[:, 1])
    return np.mean(predictions, axis=0)
