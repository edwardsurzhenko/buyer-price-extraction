import unittest

import numpy as np

from compare import combine, paired
from spans import VERTICALS
from split_data import template


class Checks(unittest.TestCase):
    def test_grouping(self):
        def group(text, side=False):
            return template([{"text": text, "side": side}])

        self.assertEqual(group("За 870 заберу"), group("за  1300   заберу"))
        self.assertNotEqual(group("550"), group("550", True))

    def test_average(self):
        joint = np.array([[0.1, 0.5], [0.3, 0.7]])
        first = np.array([0.8, 0.6])
        np.testing.assert_allclose(combine(first, [joint]), [0.5, 0.6])

    def test_paired(self):
        data = [({"vertical": v, "target": "250"}, [], []) for v in VERTICALS]
        yes = ["250"] * 4
        no = ["NONE"] * 4
        np.testing.assert_allclose(paired(data, yes, yes), [0, 0])
        np.testing.assert_allclose(paired(data, no, yes), [1, 1])
