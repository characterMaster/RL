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


SIGNED_RULE_VERSION = "countdown-signed-v1"


def signed_tree(tree):
    """Coarser sensitivity rule built on top of an AC tree.

    Adjacent +/- nodes become one signed sum and adjacent *// nodes become one
    numerator/denominator product, so 8+5-3 ~ 8-3+5 and 8*6/4 ~ 8/4*6. Values
    are still never simplified, so different groupings across the two
    families, such as (8-4)*2 versus 8*2-4*2, stay distinct.
    """
    op = tree[0]
    if op == "num":
        return ("num", tree[1])
    family = {"add": ("add", "sub", "sum"), "sub": ("add", "sub", "sum"),
              "mul": ("mul", "div", "prod"), "div": ("mul", "div", "prod")}[op]
    plus, minus = [], []

    def collect(node, positive):
        if node[0] == family[0]:
            for child in node[1:]:
                collect(child, positive)
        elif node[0] == family[1]:
            collect(node[1], positive)
            collect(node[2], not positive)
        else:
            (plus if positive else minus).append(signed_tree(node))

    collect(tree, True)
    return (family[2], sorted(plus, key=structure_id), sorted(minus, key=structure_id))


def signed_structure_id(ac_structure_id):
    """Map a stored AC structure ID to its coarser signed-rule ID."""
    return structure_id(signed_tree(json.loads(ac_structure_id)))


# Pairs shown in reports to make the equivalence rules concrete.
EQUIVALENCE_EXAMPLES = [
    ("(1+2)*3*4", "4*(3*(2+1))", "+/* commutativity and associativity"),
    ("8+5+3+2", "(2+3)+(5+8)", "+ associativity"),
    ("(8-4)*(5+1)", "(5+1)*(8-4)", "* commutativity at the top level"),
    ("8-4", "4-8", "operand order of -"),
    ("8+5-3", "8-3+5", "reordering a mixed +/- chain"),
    ("8*6/4", "8/4*6", "reordering a mixed *// chain"),
    ("8-(5-3)", "8-5+3", "removing parentheses after -"),
    ("8/(4/2)", "8/4*2", "removing parentheses after /"),
    ("(8-4)*2", "8*2-4*2", "distributivity"),
]


def equivalence_examples():
    rows = []
    for left, right, note in EQUIVALENCE_EXAMPLES:
        a, b = structure_id(parse_expression(left)[2]), structure_id(parse_expression(right)[2])
        rows.append({"expression_1": left, "expression_2": right, "what_changes": note,
                     RULE_VERSION: "same" if a == b else "different",
                     SIGNED_RULE_VERSION: "same" if signed_structure_id(a) == signed_structure_id(b) else "different"})
    return rows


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
