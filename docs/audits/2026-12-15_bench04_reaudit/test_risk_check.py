import unittest

from risk_check import check


class RiskCheckTest(unittest.TestCase):
    def test_three_states_and_endpoints(self):
        labels = check([("ok", 0, 1000), ("bad", 100, 100), ("uncertain", 11, 300)], .04, .95)
        self.assertEqual([r[-1] for r in labels], ["WITHIN", "BREACH", "UNRESOLVED"])
        self.assertEqual(labels[0][3], 0)
        self.assertEqual(labels[1][4], 1)

    def test_no_pass_from_too_few_null_draws(self):
        self.assertEqual(check([("small", 0, 20)], .04, .95)[0][-1], "UNRESOLVED")

    def test_family_and_single(self):
        cases = [("ties", 76, 1200), ("flat", 79, 1200)]
        both = check(cases, .04, .95)
        one = check(cases[:1], .04, .95)
        self.assertLess(both[0][3], one[0][3])
        self.assertGreater(both[0][4], one[0][4])
        self.assertEqual([r[-1] for r in both], ["BREACH", "BREACH"])

    def test_bad_inputs(self):
        for rows in ([], [("x", 0, 0)], [("x", 1, 1)]*2, [("x", -1, 3)], [("x", 4, 3)]):
            with self.assertRaises(ValueError):
                check(rows, .04, .95)


if __name__ == "__main__":
    unittest.main()
