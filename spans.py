"""Генерация кандидатов. Значения для ответа всегда берутся из исходной строки."""

import csv
import json
import re
from dataclasses import dataclass

VERTICALS = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "недвижимость",
    "Services": "услуги",
}
MASK = re.compile(r"<[^<>\n]{1,55}>|\\u[0-9a-fA-F]{4}")
DIGITS = r"\d+(?:(?:[.,’']\d+)|(?:[ \xa0\u202f]\d{3}(?!\d)))*"
SCALE = r"(?:тысяч(?:у|и|а)?|тысч?|тыщ|тыр|тисяч|миллион(?:а|ов)?|милион|мил|млн|мл|лям(?:а|ов)?|лимона?|кк?|kk?|т|м)"
CASH = r"(?:руб(?:лей|ля|ль)?|р|₽|\$|€|доллар(?:ов|а)?)"
WORDS = (
    r"один|одну|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|"
    r"(?:пять|шесть|семь|восемь)десят|девяносто|сто|двести|триста|четыреста|"
    r"(?:пять|шесть|семь|восемь|девять)сот|полтора|сотку|полтинник|десятку|"
    r"тр[её]хсот|тысяч[иуа]?|полмиллиона|миллион(?:а|ов)?|лям(?:а|ов)?"
)
PATTERN = re.compile(
    rf"(?P<num>(?:{DIGITS}\s*(?:млн|мил|м|миллиона?)|\bмиллион)\s*\d{{2,3}}(?!\d)|{DIGITS}|\b(?:{WORDS})(?:\s+(?:{WORDS})){{0,6}}\b)"
    rf"(?P<unit>\s*(?:т\.\s*р\.|[₽$€]|{SCALE}\.?\s*{CASH}|{SCALE}|{CASH})(?![а-яёa-z]))?",
    re.I,
)
RANGE = re.compile(r"\s*(?:[-–—]|до)\s*", re.I)


@dataclass
class Candidate:
    index: int
    price: str
    num: str
    unit: str
    left: str
    right: str
    prev: str
    following: str
    pos: int
    count: int
    upper: bool
    lower: bool


def extract(messages):
    # Замена той же длины сохраняет смещения и убирает номера из обезличенных полей.
    texts = [MASK.sub(lambda m: "_" * len(m[0]), m["text"]) for m in messages]
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        text = texts[i]
        matches = list(PATTERN.finditer(text))
        if not matches:
            continue
        prev = " ".join(texts[max(0, i - 3) : i])[-220:]
        following = " ".join(texts[i + 1 : i + 4])[:220]
        for j, m in enumerate(matches):
            left, right = text[: m.start()], text[m.end() :]
            upper = j > 0 and bool(RANGE.fullmatch(text[matches[j - 1].end() : m.start()]))
            lower = j + 1 < len(matches) and bool(
                RANGE.fullmatch(text[m.end() : matches[j + 1].start()])
            )
            yield Candidate(
                i,
                msg["text"][m.start() : m.end()],
                m["num"],
                (m["unit"] or "").strip(),
                left,
                right,
                prev,
                following,
                j,
                len(matches),
                upper,
                lower,
            )


def chats(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            messages = json.loads(row["payload"])
            yield row, messages, list(extract(messages))


def score(rows, predictions, verbose=True):
    scores = []
    for v in VERTICALS:
        pairs = [
            (r["target"], p) for r, p in zip(rows, predictions, strict=True) if r["vertical"] == v
        ]
        t = sum(t != "NONE" for t, p in pairs)
        n = sum(p != "NONE" for t, p in pairs)
        c = sum(p == t != "NONE" for t, p in pairs)
        f = 2 * c / max(t + n, 1)
        scores.append(f)
        if verbose:
            print(f"{v:10} T={t:4} P={n:4} C={c:4} F1={f:.5f}")
    return sum(scores) / len(scores)
