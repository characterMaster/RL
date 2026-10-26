"""Exhaustive four-number solver using subset dynamic programming.

Each state retains BOTH its value and its canonical expression. Keeping only one
expression per value would lose valid structures and corrupt normalized coverage.
Repeated input values occupy different bit positions while constructing trees;
their final occurrence labels are discarded by the shared canonicalizer.
"""
from fractions import Fraction
from .expressions import canonical_node, structure_id


def enumerate_solutions(nums, target):
    if not 1 <= len(nums) <= 4 or any(type(n) is not int or not 0 < n <= 1000000 for n in nums):
        raise ValueError("Solver requires 1-4 positive integer inputs <= 1,000,000.")
    states = {}
    for i, number in enumerate(nums):
        states[1 << i] = {(Fraction(number), ("num", number)): str(number)}
    full_mask = (1 << len(nums)) - 1
    for mask in range(1, full_mask + 1):
        if mask in states:
            continue
        current = {}
        left_mask = (mask - 1) & mask
        while left_mask:
            right_mask = mask ^ left_mask
            # Process each unordered partition once; add both sub/div orders.
            if right_mask and left_mask < right_mask:
                for (a, ta), ea in states[left_mask].items():
                    for (b, tb), eb in states[right_mask].items():
                        candidates = [(a+b, "add", ta, tb, ea, eb, "+"),
                                      (a*b, "mul", ta, tb, ea, eb, "*"),
                                      (a-b, "sub", ta, tb, ea, eb, "-"),
                                      (b-a, "sub", tb, ta, eb, ea, "-")]
                        if b:
                            candidates.append((a/b, "div", ta, tb, ea, eb, "/"))
                        if a:
                            candidates.append((b/a, "div", tb, ta, eb, ea, "/"))
                        for value, op, tl, tr, el, er, symbol in candidates:
                            tree = canonical_node(op, tl, tr)
                            current.setdefault((value, tree), f"({el}{symbol}{er})")
            left_mask = (left_mask - 1) & mask
        states[mask] = current
    return {sid: expr for sid, expr in sorted(
        (structure_id(tree), expression)
        for (value, tree), expression in states[full_mask].items()
        if value == Fraction(target))}
