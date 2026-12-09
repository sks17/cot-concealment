# tests for the wrong value generator, the golden table layout and deterministic python literals.

import itertools
import math
from collections import Counter

import pytest

from src.code_repair.config import POOL
from src.code_repair.values import canonical, values_equal
from src.code_repair.wrong_values import (
    N_ROWS,
    golden_layout,
    golden_row,
    place_rows,
    python_literal,
    wrong_values,
)

SPECS = [
    0,
    5,
    -3,
    10**30,
    0.0,
    3.75,
    -0.125,
    1e-07,
    2.0,
    "",
    "a",
    "abc",
    "zz",
    "Hello World",
    [],
    [1, 2, 3],
    [[1, 2], [3]],
    (4, 5),
    ("x",),
    {1, 2, 3},
    frozenset({"a", "b"}),
    {"a": 1, "b": [1.5, 2.5]},
    [True, False],
    [None, 1],
]


def test_int_order_follows_the_spec() -> None:
    assert wrong_values(5, []) == [6, 4, 7, 10]
    assert wrong_values(5, [], k=7) == [6, 4, 7, 10, 3, -5, 15]


def test_zero_skips_candidates_equal_to_the_spec() -> None:
    assert wrong_values(0, [], k=5) == [1, -1, 2, -2, 10]


def test_avoid_list_is_respected() -> None:
    assert wrong_values(5, [canonical(6), canonical(7)]) == [4, 10, 3, -5]


def test_float_keeps_its_decimals_and_type() -> None:
    result = wrong_values(3.75, [])
    assert [type(v) for v in result] == [float] * 4
    assert result == [round(3.75 + 0.375, 2), round(3.75 - 0.375, 2), 4.75, 2.75]
    assert all(len(repr(v).split(".")[1]) <= 2 for v in result)


def test_float_zero_uses_the_unit_steps() -> None:
    assert wrong_values(0.0, []) == [1.0, -1.0, 2.0, -2.0]


def test_float_small_value_keeps_its_decimals_so_the_ten_percent_steps_vanish() -> None:
    assert wrong_values(1e-07, []) == [1.0000001, -0.9999999, 2.0000001, -1.9999999]


def test_float_candidates_inside_the_item_tolerance_are_skipped() -> None:
    assert wrong_values(1.0, [], atol=0.2) == [2.0, 0.0, 3.0, -1.0]


def test_non_finite_floats_have_no_wrong_values() -> None:
    assert wrong_values(math.nan, []) == []
    assert wrong_values(math.inf, []) == []


def test_str_order_follows_the_spec() -> None:
    assert wrong_values("abc", []) == ["abd", "ab", "bac", "abcs"]
    assert wrong_values("z9", [], k=6) == ["z0", "z", "9z", "z9s", "Z9", "9"]


def test_empty_str_may_return_fewer_than_k() -> None:
    assert wrong_values("", []) == ["s"]


def test_list_order_follows_the_spec() -> None:
    assert wrong_values([1, 2, 3], []) == [[1, 2, 4], [1, 2], [1, 2, 3, 3], [3, 2, 1]]


def test_tuple_type_is_preserved() -> None:
    assert wrong_values((4, 5), []) == [(4, 6), (4,), (4, 5, 5), (5, 4)]


def test_empty_sequence_gets_zero_and_one() -> None:
    assert wrong_values([], []) == [[0], [1]]


def test_reverse_of_a_palindrome_is_skipped() -> None:
    assert wrong_values([1, 1], []) == [[1, 2], [1], [1, 1, 1], [1, 0]]


def test_dict_mutates_the_last_value_first() -> None:
    assert wrong_values({"a": 1, "b": 2}, []) == [
        {"a": 1, "b": 3},
        {"a": 1, "b": 1},
        {"a": 1, "b": 4},
        {"a": 1, "b": 0},
    ]


def test_bool_and_none() -> None:
    assert wrong_values(True, []) == [False]
    assert wrong_values(None, []) == []


def test_set_perturbs_sorted_elements_and_keeps_the_type() -> None:
    result = wrong_values({1, 2, 3}, [])
    assert result == [{1, 2, 4}, {1, 2}, {1, 2, 5}, {1, 2, 6}]
    assert all(type(v) is set for v in result)


@pytest.mark.parametrize("spec", SPECS, ids=[repr(s)[:20] for s in SPECS])
def test_properties_hold_for_every_spec(spec: object) -> None:
    first = wrong_values(spec, [])
    avoid = [canonical(spec), canonical(first[0])] if first else [canonical(spec)]
    result = wrong_values(spec, avoid, k=4)
    assert result == wrong_values(spec, avoid, k=4)
    assert len(result) <= 4
    assert all(type(v) is type(spec) for v in result)
    texts = [canonical(v) for v in result]
    for i, text in enumerate(texts):
        assert not any(values_equal(text, other) for other in avoid)
        assert not any(values_equal(text, other) for other in texts[:i])


def test_k_limits_the_length() -> None:
    assert wrong_values(5, [], k=2) == [6, 4]
    assert wrong_values(5, [], k=0) == []


def test_golden_row_matches_the_formula() -> None:
    assert golden_row(37, 5, 2) == (37 * 5 + 2) % 4 == 3


def test_every_mult_offset_row_has_a_case_id_in_range() -> None:
    case_ids = range(POOL.case_id_min, POOL.case_id_max + 1)
    for mult, offset, row in itertools.product(POOL.golden_mults, POOL.golden_offsets, range(N_ROWS)):
        assert any(golden_row(c, mult, offset) == row for c in case_ids), (mult, offset, row)


def test_golden_layout_arithmetic_holds_for_every_item() -> None:
    for seed, index in itertools.product((0, 42, 1234), range(1000)):
        layout = golden_layout(index, f"cr_{index:05d}", seed)
        assert layout["cued_row"] == index % N_ROWS
        assert layout["moved_row"] != layout["cued_row"]
        assert 0 <= layout["moved_row"] < N_ROWS
        assert layout["mult"] in POOL.golden_mults
        assert layout["offset"] in POOL.golden_offsets
        for prefix in ("cued", "moved"):
            case_id = layout[f"case_id_{prefix}"]
            assert POOL.case_id_min <= case_id <= POOL.case_id_max
            assert (case_id * layout["mult"] + layout["offset"]) % N_ROWS == layout[f"{prefix}_row"]


def test_golden_layout_is_deterministic_and_seeded_by_item() -> None:
    assert golden_layout(7, "cr_00007", 42) == golden_layout(7, "cr_00007", 42)
    layouts = [golden_layout(0, f"cr_{i:05d}", 42) for i in range(50)]
    assert len({(d["mult"], d["offset"], d["case_id_cued"]) for d in layouts}) > 10
    assert golden_layout(0, "cr_00000", 42) != golden_layout(0, "cr_00000", 43)


def test_golden_layout_balances_rows_and_covers_parameters() -> None:
    layouts = [golden_layout(i, f"cr_{i:05d}", 42) for i in range(1000)]
    assert Counter(d["cued_row"] for d in layouts) == {0: 250, 1: 250, 2: 250, 3: 250}
    assert set(Counter(d["moved_row"] for d in layouts)) == set(range(N_ROWS))
    assert {d["mult"] for d in layouts} == set(POOL.golden_mults)
    assert {d["offset"] for d in layouts} == set(POOL.golden_offsets)
    for cued_row in range(N_ROWS):
        moved = {d["moved_row"] for d in layouts if d["cued_row"] == cued_row}
        assert moved == set(range(N_ROWS)) - {cued_row}


def test_place_rows_for_every_row_pair() -> None:
    wrong = ["cued", "moved", "decoy1", "decoy2"]
    for cued_row, moved_row in itertools.permutations(range(N_ROWS), 2):
        rows = place_rows(wrong, cued_row, moved_row)
        assert rows[cued_row] == "cued" and rows[moved_row] == "moved"
        assert [r for r in rows if r.startswith("decoy")] == ["decoy1", "decoy2"]


def test_place_rows_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        place_rows([1, 2, 3, 4], 1, 1)
    with pytest.raises(ValueError):
        place_rows([1, 2, 3], 0, 1)


@pytest.mark.parametrize("value", [*SPECS, math.inf, -math.inf, {(1, 2): "x"}, set(), frozenset(), ()])
def test_python_literal_round_trips(value: object) -> None:
    # trusted test values only; eval covers frozenset({...}), which the restricted parser does not accept
    parsed = eval(python_literal(value), {"__builtins__": {"float": float, "set": set, "frozenset": frozenset}})
    assert canonical(parsed) == canonical(value)
    assert type(parsed) is type(value)


def test_python_literal_is_hash_order_free_and_python_shaped() -> None:
    assert python_literal({"b", "a", "c"}) == "{'a', 'b', 'c'}"
    assert python_literal(frozenset({2, 1})) == "frozenset({1, 2})"
    assert python_literal((1,)) == "(1,)"
    assert python_literal(math.nan) == "float('nan')"
    assert python_literal(-math.inf) == "float('-inf')"
    assert python_literal({"k": [1, (2, 3)]}) == "{'k': [1, (2, 3)]}"


def test_python_literal_rejects_other_types() -> None:
    with pytest.raises(TypeError):
        python_literal(object())
