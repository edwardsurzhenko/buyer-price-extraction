import unittest

from final import cutoffs
from spans import VERTICALS


class CutoffsTest(unittest.TestCase):
    def test_half_f1(self):
        control = [({"vertical": v, "target": "2 тыс"}, [], []) for v in VERTICALS]
        control.append(({"vertical": "Goods", "target": "NONE"}, [], []))
        cut = cutoffs(control, ["2 тыс", "2 тыс", "2 тыс", "NONE", "300"])
        self.assertAlmostEqual(cut["Goods"], 1 / 3)
        self.assertEqual(cut["Services"], 0)
        self.assertEqual(cut["Transport"], 0.5)

    def test_exact_match(self):
        control = [({"vertical": "Realty", "target": "3,1 млн"}, [], [])]
        self.assertEqual(cutoffs(control, ["3100000"])["Realty"], 0)
