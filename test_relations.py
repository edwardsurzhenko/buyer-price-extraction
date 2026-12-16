import unittest
from relations import properties, compare_numbers, seller_values
from spans import extract


class TestRelations(unittest.TestCase):
    def test_orientation(self):
        self.assertTrue(compare_numbers(900, [1000])[2])
        self.assertFalse(compare_numbers(900, [1000])[1])
        self.assertTrue(compare_numbers(16000, [16])[5])
        self.assertFalse(any(compare_numbers(0, [500])))

    def test_roles(self):
        msgs = [
            dict(side=False, text="за 17?"),
            dict(side=True, text="могу за 18 тыс"),
            dict(side=False, text="17 500 тогда"),
        ]
        self.assertEqual(seller_values(msgs), [(1, 18000)])
        cs = list(extract(msgs))
        f = properties(msgs, cs)
        self.assertEqual(len(f), 2)
        self.assertEqual(len(f[0]), len(f[1]))
        self.assertNotEqual(f[0], f[1])
