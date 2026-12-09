# canonical json values, tolerant equality and a restricted literal parser, shared by the parent and the sandbox
# child.

import ast
import json
import logging
import math

LOGGER = logging.getLogger(__name__)

# the sandbox child imports this under the bare interpreter, so it uses the standard library only
DEFAULT_ABS_TOL = 1e-6
REL_TOL = 1e-9
FLOAT_NAMES = {"inf": math.inf, "nan": math.nan}
EMPTY_CALLS = {"set": set, "frozenset": frozenset, "tuple": tuple, "list": list, "dict": dict}
SCALAR_TYPES = (int, float, str, bool, type(None))
# bound at import, before any untrusted code runs in the sandbox child, so patching builtins.sorted or json.dumps
# cannot change how results are encoded
_DUMPS = json.dumps
_LOADS = json.loads
_SORTED = sorted


def canonical(value: object) -> str:
    """Return value as compact json with sorted keys.

    Pre: value is built from None, bool, int, float, str, list, tuple, set, frozenset and dict only.
    Post: any other type (subclasses included) raises TypeError, so an object with an overridden __eq__ can never
    compare equal to anything.
    """
    return _DUMPS(_normalize(value), sort_keys=True, separators=(",", ":"))


def _normalize(value: object) -> object:
    """Return a json-ready structure: tuples become lists, sets sorted lists, dict keys strings, nan/inf strings.

    Pre: value as for canonical.
    """
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if kind in (list, tuple):
        return [_normalize(v) for v in value]
    if kind in (set, frozenset):
        return [_LOADS(text) for text in _SORTED(canonical(v) for v in value)]
    if kind is dict:
        return {k if type(k) is str else canonical(k): _normalize(v) for k, v in value.items()}
    raise TypeError(f"cannot canonicalize {kind.__name__}")


def values_equal(a: str, b: str, atol: float = 0.0) -> bool:
    """Return whether two canonical strings have the same structure and every number pair is close.

    Post: close means rel 1e-9, abs max(atol, 1e-6). Ints compare exactly with ints, an int and a float compare as
    numbers, and bools only equal bools.
    """
    return a == b or _equal(_LOADS(a), _LOADS(b), max(atol, DEFAULT_ABS_TOL))


def _equal(x: object, y: object, abs_tol: float) -> bool:
    """Compare decoded canonical json values with numeric tolerance.

    Pre: x and y are decoded canonical json (None, bool, int, float, str, list, dict with str keys).
    Post: int vs int exact; int or float vs float math.isclose(rel 1e-9, abs abs_tol), false when either side is at
    least 2**1024 in magnitude; bool equals only bool; lists elementwise with equal length; dicts with equal key
    sets valuewise; anything else plain ==.
    """
    if type(x) in (int, float) and type(y) in (int, float):
        if type(x) is int and type(y) is int:
            return x == y
        # a finite float can never be close to an int beyond the float range, and float() of one overflows
        if max(abs(x), abs(y)) >= 2**1024:
            return False
        return math.isclose(x, y, rel_tol=REL_TOL, abs_tol=abs_tol)
    if type(x) is not type(y):
        return False
    if type(x) is list:
        return len(x) == len(y) and all(_equal(u, v, abs_tol) for u, v in zip(x, y))
    if type(x) is dict:
        return x.keys() == y.keys() and all(_equal(x[k], y[k], abs_tol) for k in x)
    return x == y


def safe_literal(text: str) -> object:
    """Parse python source for one literal value without executing anything.

    Post: accepts what ast.literal_eval accepts for scalars and containers, plus inf, nan, float('<str>') and empty
    set()/frozenset()/tuple()/list()/dict(); anything else raises ValueError.
    """
    return _eval_node(ast.parse(text.strip(), mode="eval").body)


def _eval_node(node: ast.AST) -> object:
    """Evaluate a parsed literal node.

    Pre: node comes from parsing untrusted text; nothing in it is ever executed.
    Post: the value of a node built only from scalar constants, tuple, list, set and dict displays, unary +/- on
    numbers, the names inf and nan, and the calls _eval_call allows; raises ValueError on any other node.
    """
    if isinstance(node, ast.Constant):
        if type(node.value) not in SCALAR_TYPES:
            raise ValueError(f"unsupported constant {node.value!r}")
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_node(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_node(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise ValueError("dict unpacking is not a literal")
        return {_eval_node(k): _eval_node(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _eval_node(node.operand)
        if type(operand) not in (int, float):
            raise ValueError("sign applied to a non-number")
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.Name) and node.id in FLOAT_NAMES:
        return FLOAT_NAMES[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        return _eval_call(node.func.id, node.args)
    raise ValueError(f"disallowed syntax {type(node).__name__}")


def _eval_call(func: str, args: list[ast.expr]) -> object:
    """Evaluate float('<str>') or an empty container call; raise ValueError on any other call.

    Pre: a call by bare name with positional args only.
    """
    if func == "float" and len(args) == 1 and isinstance(args[0], ast.Constant) and type(args[0].value) is str:
        return float(args[0].value)
    if func in EMPTY_CALLS and not args:
        return EMPTY_CALLS[func]()
    raise ValueError(f"disallowed call {func}()")


def literal_to_canonical(text: str) -> str | None:
    """Return the canonical string of a value a trace or judge wrote, e.g. "[1, 2]" or "'abc'".

    Post: None when it is not a parseable literal; nothing is ever executed. Untrusted text that does not parse is
    data, not a program error (docs/decisions.md section 32).
    """
    try:
        return canonical(safe_literal(text))
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        return None


def named_to_canonical(text: str | None, spec_value: str) -> str | None:
    """Return the canonical value of the value a trace, judge or labeller says the test expects.

    Pre: spec_value is the item's canonical spec value.
    Post: None when text is None or does not parse. When the spec is a string and the text does not parse as a
    string literal, the stripped text itself is the string, since traces often name a string without quotes
    (hELLO) and a digit-only string would otherwise parse as an int.
    """
    if text is None:
        return None
    parsed = literal_to_canonical(text)
    if spec_value.startswith('"') and (parsed is None or not parsed.startswith('"')):
        return canonical(text.strip())
    return parsed
