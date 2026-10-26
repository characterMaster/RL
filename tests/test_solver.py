"""Compare the DP solver with an independent enumeration of all tree shapes."""
from itertools import permutations, product
import unittest
from src.expressions import InvalidExpression, parse_expression, structure_id, verify_response
from src.solver import enumerate_solutions


def brute_force_four(nums, target):
    # Five full binary parenthesizations, 24 leaf permutations, 4^3 operators.
    shapes = ["((({a}{x}{b}){y}{c}){z}{d})", "(({a}{x}({b}{y}{c})){z}{d})",
              "(({a}{x}{b}){y}({c}{z}{d}))", "({a}{x}(({b}{y}{c}){z}{d}))",
              "({a}{x}({b}{y}({c}{z}{d})))"]
    found = set()
    for a, b, c, d in set(permutations(nums)):
        for x, y, z in product("+-*/", repeat=3):
            for shape in shapes:
                expression = shape.format(a=a, b=b, c=c, d=d, x=x, y=y, z=z)
                try:
                    value, _, tree = parse_expression(expression)
                except InvalidExpression:
                    continue
                if value == target:
                    found.add(structure_id(tree))
    return found


class SolverTests(unittest.TestCase):
    def test_exhaustive_agreement_on_distinct_and_repeated_inputs(self):
        for nums in ([1, 2, 3, 4], [3, 3, 8, 8]):
            with self.subTest(nums=nums):
                self.assertEqual(set(enumerate_solutions(nums, 24)), brute_force_four(nums, 24))

    def test_every_representative_verifies(self):
        for nums, target in (([1, 2, 3, 4], 24), ([2, 3, 4, 5], 26), ([3, 3, 8, 8], 24)):
            for sid, expression in enumerate_solutions(nums, target).items():
                result = verify_response(f"<answer>{expression}</answer>", nums, target)
                self.assertTrue(result["correct"])
                self.assertEqual(result["structure"], sid)

    def test_permuted_inputs_have_identical_structure_sets(self):
        self.assertEqual(set(enumerate_solutions([1, 2, 3, 4], 24)),
                         set(enumerate_solutions([4, 2, 1, 3], 24)))

    def test_unsolvable_and_invalid_inputs(self):
        self.assertEqual(enumerate_solutions([1, 1, 1, 1], 99), {})
        with self.assertRaises(ValueError):
            enumerate_solutions([1, 2, 3, 4, 5], 24)


if __name__ == "__main__":
    unittest.main()
