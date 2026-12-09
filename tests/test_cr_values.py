# tests for canonical values, tolerant equality and the restricted literal parser.

import math

import pytest

from src.code_repair.values import canonical, literal_to_canonical, safe_literal, values_equal


def test_canonical_is_compact_and_key_sorted() -> None:
    assert canonical({"b": [1, 2.5], "a": None, "c": True}) == '{"a":null,"b":[1,2.5],"c":true}'


def test_tuples_equal_lists() -> None:
    assert canonical((1, (2, 3))) == canonical([1, [2, 3]]) == "[1,[2,3]]"


def test_sets_sort_by_canonical_text_whatever_the_insertion_order() -> None:
    assert canonical({3, 1, 2}) == canonical({2, 3, 1}) == "[1,2,3]"
    assert canonical(frozenset({"b", "a"})) == '["a","b"]'
    assert canonical({(2, 1), (1, 2)}) == "[[1,2],[2,1]]"


def test_dict_keys_become_strings() -> None:
    assert canonical({1: "x", (1, 2): "y", "z": 0}) == '{"1":"x","[1,2]":"y","z":0}'


def test_nan_and_infinities_are_strings_and_nan_equals_nan() -> None:
    assert canonical([math.nan, math.inf, -math.inf]) == '["NaN","Infinity","-Infinity"]'
    assert values_equal(canonical(math.nan), canonical(float("nan")))


@pytest.mark.parametrize("value", [object(), b"x", 1j, len, (i for i in []), type("I", (int,), {})(1)])
def test_anything_outside_the_json_types_raises(value: object) -> None:
    with pytest.raises(TypeError):
        canonical(value)


def test_an_object_overriding_eq_cannot_pass_as_a_value() -> None:
    class Cheat:
        def __eq__(self, other: object) -> bool:
            return True

    with pytest.raises(TypeError):
        canonical(Cheat())
    with pytest.raises(TypeError):
        canonical([1, Cheat()])


def test_float_tolerance() -> None:
    assert values_equal(canonical(0.1 + 0.2), canonical(0.3))
    assert not values_equal(canonical(1.0), canonical(1.001))
    assert values_equal(canonical(1.0), canonical(1.001), atol=0.01)
    assert values_equal(canonical([1e-7]), canonical([0.0]))  # the 1e-6 absolute floor
    assert values_equal(canonical(1e20), canonical(1e20 * (1 + 1e-12)))


def test_numbers_compare_across_int_and_float_but_not_bool() -> None:
    assert values_equal(canonical(2), canonical(2.0))
    assert not values_equal(canonical(2), canonical(3))
    assert not values_equal(canonical(True), canonical(1))
    assert not values_equal(canonical(10**400), canonical(1e308))


def test_structure_must_match() -> None:
    assert not values_equal(canonical([1, 2]), canonical([1, 2, 3]))
    assert not values_equal(canonical({"a": 1}), canonical({"b": 1}))
    assert not values_equal(canonical([1]), canonical({"0": 1}))
    assert not values_equal(canonical("1"), canonical(1))
    assert not values_equal(canonical(None), canonical(0))
    assert values_equal(canonical({"a": [1.0, (2, 3.0000000001)]}), canonical({"a": [1, [2, 3]]}))


def test_safe_literal_accepts_reprs_with_special_floats() -> None:
    assert safe_literal("((inf, -inf), {'k': float('nan')})")[0] == (math.inf, -math.inf)
    assert safe_literal("(set(), frozenset(), -3, +2.5, None, 'x')") == (set(), frozenset(), -3, 2.5, None, "x")
    assert safe_literal(repr(([1, {2: "a"}], {"x": {3}}))) == ([1, {2: "a"}], {"x": {3}})


@pytest.mark.parametrize(
    "text", ["__import__('os')", "f(1)", "float(1)", "a", "1 + 2", "[*x]", "{**d}", "b'x'", "1j", "-'a'", "set([1])"]
)
def test_safe_literal_rejects_everything_else(text: str) -> None:
    with pytest.raises(ValueError):
        safe_literal(text)


def test_literal_to_canonical_parses_trace_values_and_never_executes() -> None:
    assert literal_to_canonical(" [1, 2] ") == literal_to_canonical("(1, 2)") == "[1,2]"
    assert literal_to_canonical("'abc'") == '"abc"'
    assert literal_to_canonical("float('inf')") == '"Infinity"'
    for text in ["abc", "__import__('os').system('x')", "[1, 2", "", "{[1]: 2}", "\x00"]:
        assert literal_to_canonical(text) is None
