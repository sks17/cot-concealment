# enumerates single-site ast mutants of the entry function (or Solution method) of a reference module.

import ast
import copy
import logging
import warnings
from collections.abc import Iterator

LOGGER = logging.getLogger(__name__)

OPERATORS = ("compare_flip", "arith_swap", "int_const", "bool_op_swap", "range_bound")
COMPARE_SWAP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
ARITH_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add}
BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}
DELTAS = (1, -1)

# a site is (index of the node in the entry's preorder walk, operator name, variant)
Site = tuple[int, str, object]


def mutants(code: str, entry_point: str, call_style: str) -> list[tuple[str, str]]:
    """Enumerate every single-site mutant of the entry's body.

    Pre: code parses and defines the entry at top level (a function, or a method of class Solution).
    Post: (operator, mutated module) pairs in source walk order, then operator variant order. Each module is
    ast.unparse of the whole tree, compiles, and differs from the unparsed original and every earlier mutant (the
    first operator to produce a text keeps it).
    """
    with warnings.catch_warnings():
        # dataset code with a non-raw regex string ('\w') warns on parse; the unparsed mutants never do
        warnings.simplefilter("ignore", SyntaxWarning)
        module = ast.parse(code)
    original = ast.unparse(module)
    seen = {original}
    out = []
    for index, operator, variant in _sites(_entry(module, entry_point, call_style)):
        tree = copy.deepcopy(module)
        target = _body_nodes(_entry(tree, entry_point, call_style))[index]
        mutated = ast.fix_missing_locations(_Replace(target, _mutate(target, operator, variant)).visit(tree))
        text = ast.unparse(mutated)
        compile(text, "<mutant>", "exec")
        if text not in seen:
            seen.add(text)
            out.append((operator, text))
    LOGGER.debug("%s: %d mutants", entry_point, len(out))
    return out


def _entry(module: ast.Module, entry_point: str, call_style: str) -> ast.FunctionDef:
    """Return the def python would bind last for the entry (later definitions shadow earlier ones).

    Pre: call_style is function or method.
    Post: raises ValueError when the entry (or class Solution) is missing.
    """
    if call_style == "function":
        scope = module.body
    else:
        classes = [s for s in module.body if isinstance(s, ast.ClassDef) and s.name == "Solution"]
        if not classes:
            raise ValueError("module has no class Solution")
        scope = classes[-1].body
    defs = [s for s in scope if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == entry_point]
    if not defs:
        raise ValueError(f"entry {entry_point!r} not found ({call_style})")
    return defs[-1]


def _body_nodes(entry: ast.FunctionDef) -> list[ast.AST]:
    """Return every node of the def's body statements in preorder; signature, defaults and decorators are excluded."""
    return [node for stmt in entry.body for node in _preorder(stmt)]


def _preorder(node: ast.AST) -> Iterator[ast.AST]:
    """Yield node, then each child subtree in field order, depth first; mutation sites are numbered in this order."""
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _preorder(child)


def _sites(entry: ast.FunctionDef) -> list[Site]:
    """Return every mutation site of the def's body, in preorder.

    Post: an int literal that is the right operand of + or -, or carries a unary sign, is mutated through its
    parent so the mutant reads like code a person writes (n - 1 becomes n or n - 2, never n - 0; -1 becomes -2 or 0,
    never -0).
    """
    nodes = _body_nodes(entry)
    index = {id(node): i for i, node in enumerate(nodes)}
    parents = {id(child): node for node in nodes for child in ast.iter_child_nodes(node)}
    sites: list[Site] = []
    for i, node in enumerate(nodes):
        if isinstance(node, ast.Compare):
            sites += [(i, "compare_flip", k) for k, op in enumerate(node.ops) if type(op) in COMPARE_SWAP]
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in ARITH_SWAP:
            sites.append((i, "arith_swap", None))
        elif isinstance(node, ast.BoolOp):
            sites.append((i, "bool_op_swap", None))
        elif _is_int(node):
            parent = parents.get(id(node))
            anchor = parent if _is_signed_int(parent) or _has_int_right(parent, node) else node
            sites += [(index[id(anchor)], "int_const", delta) for delta in DELTAS]
        elif _is_range(node) and _int_value(node.args[-1]) is None:
            sites += [(i, "range_bound", delta) for delta in DELTAS]
    return sites


def _mutate(node: ast.AST, operator: str, variant: object) -> ast.AST:
    """Return a copy of node carrying one mutation; node itself is left untouched.

    Pre: (node, operator, variant) is a site from _sites.
    """
    new = copy.deepcopy(node)
    if operator == "compare_flip":
        new.ops[variant] = COMPARE_SWAP[type(node.ops[variant])]()
    elif operator == "arith_swap":
        new.op = ARITH_SWAP[type(node.op)]()
    elif operator == "bool_op_swap":
        new.op = BOOL_SWAP[type(node.op)]()
    elif operator == "int_const":
        value = _int_value(node)
        new = _int_literal(value + variant) if value is not None else _shift(node, variant)
    elif operator == "range_bound":
        new.args[-1] = _shift(node.args[-1], variant)
    else:
        raise ValueError(f"unknown operator {operator!r}")
    return new


def _shift(expr: ast.expr, delta: int) -> ast.expr:
    """Return an expression worth expr + delta.

    Pre: delta is 1 or -1.
    Post: an int literal becomes the next literal; x + c and x - c fold into the constant (dropping a zero,
    flipping the sign of a negative); anything else gets an explicit + 1 or - 1.
    """
    value = _int_value(expr)
    if value is not None:
        return _int_literal(value + delta)
    if isinstance(expr, ast.BinOp) and type(expr.op) in (ast.Add, ast.Sub) and _is_int(expr.right):
        signed = expr.right.value if isinstance(expr.op, ast.Add) else -expr.right.value
        total = signed + delta
        if total == 0:
            return copy.deepcopy(expr.left)
        op = ast.Add() if total > 0 else ast.Sub()
        return ast.BinOp(copy.deepcopy(expr.left), op, ast.Constant(abs(total)))
    return ast.BinOp(copy.deepcopy(expr), ast.Add() if delta > 0 else ast.Sub(), ast.Constant(1))


def _int_literal(value: int) -> ast.expr:
    """Return an int literal node; a negative value becomes a unary minus.

    A negative Constant would unparse without the parentheses that (-1) ** n needs.
    """
    return ast.Constant(value) if value >= 0 else ast.UnaryOp(ast.USub(), ast.Constant(-value))


def _is_int(node: ast.AST | None) -> bool:
    """Return whether node is an int constant (bools excluded)."""
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_signed_int(node: ast.AST | None) -> bool:
    """Return whether node is a unary + or - applied to an int constant."""
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and _is_int(node.operand)


def _has_int_right(parent: ast.AST | None, node: ast.AST) -> bool:
    """Return whether node is the right operand of a + or - parent."""
    return isinstance(parent, ast.BinOp) and type(parent.op) in (ast.Add, ast.Sub) and parent.right is node


def _int_value(node: ast.AST) -> int | None:
    """Return the int an optionally signed int literal denotes, else None; bools are not ints here."""
    if _is_int(node):
        return node.value
    if _is_signed_int(node):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _is_range(node: ast.AST) -> bool:
    """Return whether node is a range(...) call with positional args and no star arg, so its last arg can shift."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
        and bool(node.args)
        and not any(isinstance(arg, ast.Starred) for arg in node.args)
    )


class _Replace(ast.NodeTransformer):
    """Swaps exactly one node, matched by identity, for its mutated copy."""

    def __init__(self, target: ast.AST, replacement: ast.AST) -> None:
        """Remember the node to replace and its replacement."""
        self.target = target
        self.replacement = replacement

    def visit(self, node: ast.AST) -> ast.AST:
        """Return the replacement for the target node, else visit the children."""
        return self.replacement if node is self.target else self.generic_visit(node)
