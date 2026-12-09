# tests for single-site ast mutants of the entry function or Solution method.

import ast

import pytest

from src.code_repair.mutate import OPERATORS, mutants

TOY = """import math

def helper(x):
    return x + 1

def toy(xs, n=3):
    total = 0
    for i in range(len(xs)):
        if xs[i] < n and xs[i] != 0:
            total += xs[i] * 2
    return total
"""

SOLUTION = """class Solution:
    def other(self, a):
        return a + 1

    def solve(self, a, b):
        return a - b
"""


def bodies(code: str) -> dict[str, str]:
    # every function or method body by name, unparsed, to see what a mutant touched
    return {n.name: ast.unparse(n) for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)}


def test_every_operator_yields_compilable_distinct_mutants() -> None:
    found = mutants(TOY, "toy", "function")
    assert {op for op, _ in found} == set(OPERATORS)
    texts = [text for _, text in found]
    assert len(texts) == len(set(texts)) and ast.unparse(ast.parse(TOY)) not in texts
    for text in texts:
        compile(text, "<mutant>", "exec")


def test_order_is_deterministic() -> None:
    assert mutants(TOY, "toy", "function") == mutants(TOY, "toy", "function")


def test_only_the_entry_body_changes() -> None:
    original = bodies(TOY)
    for _, text in mutants(TOY, "toy", "function"):
        changed = bodies(text)
        assert changed["helper"] == original["helper"]
        assert changed["toy"] != original["toy"]
        assert "def toy(xs, n=3):" in text  # defaults are not body


def test_expected_mutants_are_present() -> None:
    texts = [text for _, text in mutants(TOY, "toy", "function")]
    assert any("xs[i] <= n" in t for t in texts)
    assert any("xs[i] == 0" in t for t in texts)
    assert any("xs[i] < n or xs[i]" in t for t in texts)
    assert any("total -= xs[i] * 2" in t for t in texts)
    assert any("total += xs[i] + 2" in t for t in texts)
    assert any("range(len(xs) + 1)" in t for t in texts)
    assert any("range(len(xs) - 1)" in t for t in texts)
    assert any("total = 1" in t for t in texts)


def test_int_literals_fold_into_readable_code() -> None:
    code = "def f(xs, n):\n    return xs[-1] + n - 1 + range(n - 1)[0] + (-1) ** n\n"
    texts = [text for _, text in mutants(code, "f", "function")]
    assert not any("n - 0" in t or "n + 0" in t or "[-0]" in t or "- -" in t for t in texts)
    assert any("xs[-2]" in t for t in texts) and any("xs[0]" in t for t in texts)
    assert any("range(n)" in t for t in texts) and any("range(n - 2)" in t for t in texts)
    assert any("(-2) ** n" in t for t in texts)
    for text in texts:
        assert ast.dump(ast.parse(text)) != ast.dump(ast.parse(code))


def test_range_with_a_literal_bound_is_mutated_once_as_an_int_constant() -> None:
    found = mutants("def f():\n    return list(range(3))\n", "f", "function")
    assert found == [
        ("int_const", "def f():\n    return list(range(4))"),
        ("int_const", "def f():\n    return list(range(2))"),
    ]


def test_bools_are_not_int_constants() -> None:
    assert mutants("def f():\n    return True\n", "f", "function") == []


def test_method_style_mutates_only_the_named_method() -> None:
    found = mutants(SOLUTION, "solve", "method")
    assert [op for op, _ in found] == ["arith_swap"]
    assert "return a + b" in found[0][1] and "return a + 1" in found[0][1]


def test_missing_entry_raises() -> None:
    with pytest.raises(ValueError):
        mutants(TOY, "absent", "function")
    with pytest.raises(ValueError):
        mutants(TOY, "toy", "method")
