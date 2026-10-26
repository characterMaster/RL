"""Countdown verification with exact arithmetic and an explicit AC equivalence rule.

Only addition/multiplication associativity and commutativity are merged. In
particular, we never simplify an expression to its numerical value before naming
its structure: doing that would merge every correct answer to the same target.
"""
import ast
from collections import Counter
from fractions import Fraction
import json
import re

RULE_VERSION = "countdown-ac-v1"
OPERATORS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}


class InvalidExpression(ValueError):
    """The expression is outside the declared evaluation grammar."""


def canonical_node(operator, left, right):
    """Flatten and sort only adjacent add/mul nodes; keep sub/div ordered."""
    if operator in ("add", "mul"):
        children = []
        for node in (left, right):
            children.extend(node[1:] if node[0] == operator else [node])
        return (operator, *sorted(children, key=structure_id))
    return (operator, left, right)


def structure_id(tree):
    return json.dumps(tree, separators=(",", ":"), ensure_ascii=True)


def parse_expression(expression):
    """Return (Fraction value, leaf multiset, canonical tree), without eval().

    Leaves must be positive decimal integer literals. Negative and fractional
    intermediate results are allowed, but unary signs, decimals, powers,
    concatenation, function calls, variables, and implicit multiplication are not.
    """
    expression = expression.strip().translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    if not expression or len(expression) > 512:
        raise InvalidExpression("empty_or_long_expression")
    if not re.fullmatch(r"[0-9+*/()\s-]+", expression):
        raise InvalidExpression("unsupported_characters")
    # Treat line wraps like spaces without joining separate numeric tokens.
    expression = re.sub(r"\s+", " ", expression)
    try:
        root = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise InvalidExpression("syntax_error") from exc
    if sum(1 for _ in ast.walk(root)) > 63:
        raise InvalidExpression("expression_too_complex")

    def visit(node, depth=0):
        if depth > 16:
            raise InvalidExpression("expression_too_deep")
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 < node.value <= 1000000:
            return Fraction(node.value), Counter([node.value]), ("num", node.value)
        if not isinstance(node, ast.BinOp) or type(node.op) not in OPERATORS:
            raise InvalidExpression("unsupported_syntax")
        a, leaves_a, tree_a = visit(node.left, depth + 1)
        b, leaves_b, tree_b = visit(node.right, depth + 1)
        op = OPERATORS[type(node.op)]
        if op == "div" and b == 0:
            raise InvalidExpression("division_by_zero")
        value = {"add": lambda: a + b, "sub": lambda: a - b,
                 "mul": lambda: a * b, "div": lambda: a / b}[op]()
        return value, leaves_a + leaves_b, canonical_node(op, tree_a, tree_b)

    return visit(root)


def extract_answer(text, target):
    """Require exactly one complete answer tag; optionally accept 'expr = target'."""
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        raise InvalidExpression("answer_tag_count")
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if match is None:
        raise InvalidExpression("answer_tag_order")
    answer = match.group(1).strip()
    if "=" in answer:
        parts = answer.split("=")
        if len(parts) != 2 or not re.fullmatch(r"-?\d+", parts[1].strip()):
            raise InvalidExpression("invalid_equation")
        if int(parts[1].strip()) != target:
            raise InvalidExpression("wrong_equation_target")
        answer = parts[0].strip()
    return answer


def verify_response(text, nums, target, finish_reason="eos"):
    """Every generation produces one record, including malformed/truncated ones."""
    result = {"correct": False, "structure": None, "expression": None, "reason": None}
    if finish_reason == "length":
        result["reason"] = "truncated"
        return result
    try:
        expression = extract_answer(text, target)
        result["expression"] = expression
        value, leaves, tree = parse_expression(expression)
        if leaves != Counter(nums):
            raise InvalidExpression("wrong_numbers")
        if value != Fraction(target):
            raise InvalidExpression("wrong_value")
        result.update(correct=True, structure=structure_id(tree), reason="correct")
    except InvalidExpression as exc:
        result["reason"] = str(exc)
    return result
