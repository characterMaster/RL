import unittest
from fractions import Fraction
from src.expressions import InvalidExpression, parse_expression, structure_id, verify_response


class ExpressionTests(unittest.TestCase):
    def sid(self, expression):
        return structure_id(parse_expression(expression)[2])

    def test_commutativity_and_associativity(self):
        self.assertEqual(self.sid("(1+3)*(2+4)"), self.sid("(4+2)*(3+1)"))
        self.assertEqual(self.sid("((1*2)*3)*4"), self.sid("(4*3)*(2*1)"))
        self.assertEqual(self.sid("(1+2)+(3+4)"), self.sid("4+(3+(2+1))"))

    def test_equal_value_is_not_equal_structure(self):
        self.assertNotEqual(self.sid("(1+3)*(2+4)"), self.sid("(1*2)*(3*4)"))
        self.assertNotEqual(self.sid("(8-3)-1"), self.sid("8-(3+1)"))
        self.assertNotEqual(self.sid("8/(3/2)"), self.sid("(8/3)/2"))

    def test_exact_fraction_and_repeated_numbers(self):
        value, leaves, _ = parse_expression("8/(3-8/3)")
        self.assertEqual(value, Fraction(24))
        self.assertEqual(leaves[8], 2)
        self.assertTrue(verify_response("<answer>8/(3-8/3)</answer>", [3, 3, 8, 8], 24)["correct"])

    def test_equation_and_unicode_operators(self):
        result = verify_response("reasoning\n<answer>(1+3) × (2+4) = 24</answer>", [1, 2, 3, 4], 24)
        self.assertTrue(result["correct"])
        result = verify_response("<answer>(1+3)*(2+4) = 25</answer>", [1, 2, 3, 4], 24)
        self.assertEqual(result["reason"], "wrong_equation_target")

    def test_wrong_multiplicity(self):
        result = verify_response("<answer>1*2*3*4</answer>", [1, 1, 6, 4], 24)
        self.assertEqual(result["reason"], "wrong_numbers")

    def test_line_wrapping_does_not_change_math_or_concatenate_numbers(self):
        self.assertTrue(verify_response("<answer>1 +\n2 + 3 + 4</answer>", [1, 2, 3, 4], 10)["correct"])
        with self.assertRaises(InvalidExpression):
            parse_expression("1\n2+3")

    def test_truncation_is_a_failure_even_with_answer(self):
        result = verify_response("<answer>1*2*3*4</answer>", [1, 2, 3, 4], 24, "length")
        self.assertEqual(result["reason"], "truncated")
        self.assertIsNone(result["structure"])

    def test_missing_or_ambiguous_answer_tags(self):
        for text in ("1*2*3*4", "<answer>1*2*3*4", "</answer><answer>",
                     "<answer>1*2*3*4</answer><answer>24</answer>"):
            with self.subTest(text=text):
                self.assertFalse(verify_response(text, [1, 2, 3, 4], 24)["correct"])

    def test_rejects_code_and_unsupported_math(self):
        for expression in ("__import__('os').system('echo bad')", "2**3", "8//2", "8%3",
                           "1.0+2", "True+2", "-1+2", "2(3+4)", "0x10", "9999999"):
            with self.subTest(expression=expression), self.assertRaises(InvalidExpression):
                parse_expression(expression)

    def test_zero_division_and_negative_intermediate(self):
        with self.assertRaisesRegex(InvalidExpression, "division_by_zero"):
            parse_expression("8/(3-3)")
        self.assertEqual(parse_expression("(1-3)*2")[0], -4)


if __name__ == "__main__":
    unittest.main()
