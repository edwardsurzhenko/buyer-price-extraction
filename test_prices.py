"""Синтетические примеры без переписок из датасета."""

import unittest

from predict import choose
from spans import VERTICALS, extract, score


def candidates(*texts):
    return list(extract([{"side": bool(i % 2), "text": t} for i, t in enumerate(texts)]))


class TestPrices(unittest.TestCase):
    def test_buyer_only(self):
        self.assertEqual(candidates("Дешевле?", "За 8000 отдам", "Дорого"), [])
        self.assertEqual(choose([], []), "NONE")

    def test_format(self):
        for price in ("12,5К", "1\xa0200\xa0₽", "25 т.р.", "три миллиона", "11 000 рублей"):
            cs = candidates(f"<PERSON_NAME-#0> за {price}?")
            self.assertEqual([c.price for c in cs], [price])

    def test_range(self):
        self.assertEqual(choose(candidates("В пределах 15–17 тыс"), [0.6, 0.6]), "17 тыс")

    def test_counteroffer(self):
        cs = candidates("Дам 16 тысяч", "А за 18?", "Тогда 17 тысяч")
        self.assertEqual(choose(cs, [0.85, 0.70]), "17 тысяч")

    def test_rejection(self):
        cs = candidates("За 750 не готов", "Сколько дадите?", "Дам 680")
        self.assertEqual(choose(cs, [0.8, 0.6]), "680")

    def test_macro(self):
        rows = [{"vertical": v, "target": "12к"} for v in VERTICALS]
        rows.append({"vertical": "Goods", "target": "NONE"})
        self.assertEqual(score(rows, ["12к", "12к", "12000", "NONE", "NONE"], False), 0.5)


if __name__ == "__main__":
    unittest.main()
