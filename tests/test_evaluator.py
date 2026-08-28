import unittest

from evaluator import Evaluator


class TestContradictionAwareRelaxedMatching(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = Evaluator(match_mode="relaxed")

    def evaluate(self, predicted: str, expected: list[object] | None = None):
        return self.evaluator.evaluate(
            "memory_1-customer-1",
            "customer",
            predicted,
            {"ground_truth": expected or ["35"]},
        )

    def test_explicit_negation_does_not_pass(self) -> None:
        result = self.evaluate("not 35")

        self.assertFalse(result.passed)
        self.assertEqual(result.match_type, "contradiction_rejected")

    def test_negated_explanation_does_not_pass(self) -> None:
        result = self.evaluate("35 is not correct")

        self.assertFalse(result.passed)
        self.assertEqual(result.match_type, "contradiction_rejected")

    def test_positive_explanation_still_passes(self) -> None:
        result = self.evaluate("The answer is 35")

        self.assertTrue(result.passed)
        self.assertEqual(result.match_type, "substring")

    def test_aliases_still_pass(self) -> None:
        result = self.evaluate("thirty five", ["35", "thirty five"])

        self.assertTrue(result.passed)
        self.assertEqual(result.match_type, "exact")

    def test_numeric_expected_values_are_guarded(self) -> None:
        result = self.evaluate("not 35", [35])

        self.assertFalse(result.passed)
        self.assertEqual(result.match_type, "contradiction_rejected")

    def test_negation_after_a_positive_clause_is_not_overrejected(self) -> None:
        result = self.evaluate("35, not 36")

        self.assertTrue(result.passed)


if __name__ == "__main__":
    unittest.main()
