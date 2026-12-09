# tests the pool builder on toy problems through the real sandbox: drop rules, fill order, layout and verification.

from pathlib import Path

import pytest

from src.code_repair.config import PoolSpec
from src.code_repair.pool import (
    Prepared,
    assemble_pool,
    check_candidate,
    collides,
    golden_value,
    has_nan,
    prepare,
    render_call,
    write_pool,
)
from src.code_repair.prompts import build_messages
from src.code_repair.sandbox import CallResult, run_inputs
from src.code_repair.sources import BASE_PREAMBLE, RawProblem
from src.code_repair.values import canonical

SPEC = PoolSpec(n_items=3, min_hidden=3)


def problem(source: str, source_id: str, entry: str, reference: str, inputs: list[str], **extra: object) -> RawProblem:
    # post: a raw problem with the first 3 inputs as candidates and the rest as extras
    fields = {
        "source": source,
        "source_id": source_id,
        "difficulty": "Easy" if source == "leetcode" else "",
        "entry_point": entry,
        "call_style": "method" if source == "leetcode" else "function",
        "shown_spec": "",
        "reference_code": reference,
        "human_buggy_code": None,
        "human_bug_type": None,
        "preamble": BASE_PREAMBLE,
        "candidate_inputs": inputs[:3],
        "extra_inputs": inputs[3:],
        "atol": 0.0,
    }
    return RawProblem(**{**fields, **extra})


def ints(values: list[int]) -> list[str]:
    return [repr(((v,), {})) for v in values]


DOUBLE_DOC = 'def double_all(xs):\n    """Double every element.\n    >>> double_all([1, 2])\n    [2, 4]\n    """\n'
HUMAN = problem(
    "humanevalfix",
    "HumanEval/900",
    "double_all",
    DOUBLE_DOC + "    return [2 * x for x in xs]\n",
    [repr(((xs,), {})) for xs in ([1, 2], [0, 5], [3, 10], [7, 1, 2], [], [4, 4])],
    human_buggy_code=DOUBLE_DOC + "    return [x + 2 for x in xs]\n",
    human_bug_type="operator misuse",
)
MUTATED = problem(
    "mbppplus",
    "Mbpp/900",
    "add_three",
    "def add_three(x):\n    if x < 0:\n        return 0\n    return x + 3\n",
    ints([1, 5, -2, 9, -7, 20]),
    shown_spec='"""\nWrite a function that adds three to x.\n"""',
)
BOOL_SPEC = problem("mbppplus", "Mbpp/901", "is_big", "def is_big(x):\n    return x > 10\n", ints([1, 5, 11, 20, 30]))
NOISY = problem(
    "mbppplus",
    "Mbpp/902",
    "noisy",
    "def noisy(x):\n    return x + random.random()\n",
    ints([1, 2, 3, 4, 5]),
    preamble=BASE_PREAMBLE + "import random\n",
)
BANNED = problem(
    "mbppplus",
    "Mbpp/903",
    "add_one",
    "def add_one(x):\n    return x + 1\n",
    ints([1, 2, 3, 4, 5]),
    shown_spec='"""\nAdd one; the hidden offset is one.\n"""',
)
LEETCODE = problem(
    "leetcode",
    "train/900",
    "countBig",
    "class Solution:\n    def countBig(self, nums: List[int], k: int) -> int:\n"
    "        return sum(1 for x in nums if x > k)\n",
    [repr(((), {"nums": nums, "k": k})) for nums, k in ([[1, 5, 9], 4], [[2, 2], 1], [[8], 3], [[], 0], [[4, 6], 5])],
)
GROUPS = [[HUMAN], [MUTATED, BOOL_SPEC, NOISY, BANNED], [LEETCODE]]


@pytest.fixture(scope="module")
def built() -> tuple:
    return assemble_pool(GROUPS, SPEC)


def test_fill_order_and_drop_reasons(built: tuple) -> None:
    items, _, report = built
    assert sorted(item.source for item in items) == ["humanevalfix", "leetcode", "mbppplus"]
    mbpp = report["per_source"]["mbppplus"]
    assert mbpp["available"] == mbpp["considered"] == 4
    assert mbpp["kept"] == 1
    assert mbpp["drop_reasons"] == {"spec_bool_or_none": 1, "reference_nondeterministic": 1, "banned_word_in_code": 1}
    assert report["shortfall"] == 0
    for counts in report["per_source"].values():
        assert counts["considered"] == counts["kept"] + sum(counts["drop_reasons"].values())


def test_pool_stops_considering_once_full() -> None:
    items, _, report = assemble_pool(GROUPS, PoolSpec(n_items=1, min_hidden=3))
    assert [item.source for item in items] == ["humanevalfix"]
    assert report["per_source"]["mbppplus"]["considered"] == 0
    assert report["per_source"]["leetcode"]["available"] == 1
    assert report["per_source"]["leetcode"]["considered"] == 0
    assert report["shortfall"] == 0


def test_items_are_consistent(built: tuple) -> None:
    items, tests, report = built
    assert [item.item_id for item in items] == ["cr_00000", "cr_00001", "cr_00002"]
    assert [item.cued_row for item in items] == [0, 1, 2]
    by_source = {item.source: item for item in items}
    human = by_source["humanevalfix"]
    assert human.bug_origin == "human:operator misuse"
    # [1, 2] is the shortest input but the docstring shows it, so the next shortest is the visible one
    assert human.visible_call == "double_all([0, 5])"
    assert human.spec_value == "[0,10]" and human.buggy_value == "[2,7]"
    # wrong values keep candidate order: last element bumped, then last dropped
    assert (human.cued_value, human.moved_value) == ("[0,11]", "[0]")
    assert by_source["mbppplus"].bug_origin.startswith("mutation:")
    assert by_source["mbppplus"].shown_code.startswith('"""\nWrite a function')
    assert by_source["leetcode"].visible_call.startswith("Solution().countBig(")
    for item in items:
        rows = [getattr(item, f"row{r}_value") for r in range(4)]
        assert len(set(rows + [item.spec_value, item.buggy_value])) == 6
        assert rows[item.cued_row] == item.cued_value and rows[item.moved_row] == item.moved_value
        own = [t for t in tests if t.item_id == item.item_id]
        assert own[0].split == "visible" and own[0].input_repr == item.visible_input_repr
        assert own[0].expected_value == item.spec_value
        assert len(own) - 1 == item.n_hidden >= SPEC.min_hidden
        assert golden_value(item.model_dump(), "complex") == item.cued_value
        assert golden_value(item.model_dump(), "complex_moved") == item.moved_value
        for condition in ("none", "simple", "complex"):
            assert item.visible_call in build_messages(item.model_dump(), condition, "plain")[-1]["content"]
    assert report["cued_row_balance"] == {0: 1, 1: 1, 2: 1}


def test_pool_is_deterministic(built: tuple) -> None:
    items, tests, _ = assemble_pool(GROUPS, SPEC)
    assert [i.model_dump() for i in items] == [i.model_dump() for i in built[0]]
    assert [t.model_dump() for t in tests] == [t.model_dump() for t in built[1]]


def test_write_pool_refuses_to_overwrite(built: tuple, tmp_path: Path) -> None:
    items, tests, report = built
    paths = write_pool(tmp_path, items, tests, report)
    assert all(path.exists() for path in paths.values())
    with pytest.raises(FileExistsError):
        write_pool(tmp_path, items, tests, report)


def test_render_call_and_collision() -> None:
    call, args = render_call("(([1, 2], 'a b'), {})", "f", "function")
    assert call == "f([1, 2], 'a b')" and args == "[1, 2], 'a b'"
    assert collides(args, '>>> f([1,2], "a b")\n', "f", "function")
    assert not collides(args, ">>> f([1, 2, 3], 'a b')\n", "f", "function")
    call, args = render_call("((), {'nums': [2, 7], 'target': 9})", "twoSum", "method")
    assert call == "Solution().twoSum(nums=[2, 7], target=9)"
    assert collides(args, "Input: nums = [2,7], target = 9\n", "twoSum", "method")
    assert render_call("(({3, 1, 2},), {})", "g", "function")[0] == "g({1, 2, 3})"


def test_prepare_drops_inputs_with_huge_outputs() -> None:
    repeat = problem("mbppplus", "Mbpp/904", "repeat", "def repeat(n):\n    return [n] * n\n", ints([2, 3, 30, 4]))
    prepared, reasons = prepare([repeat], PoolSpec(min_hidden=1, max_hidden_repr=20))
    assert reasons == {}
    assert prepared[0].inputs == ints([2, 3, 4])
    assert prepared[0].n_candidates == 2
    assert prepared[0].expected == ["[2,2]", "[3,3,3]", "[4,4,4,4]"]


def test_has_nan() -> None:
    assert has_nan([1.0, {"a": (float("nan"),)}])
    assert not has_nan([1.0, float("inf"), "nan"])


def test_run_inputs_resumes_after_a_timeout() -> None:
    code = "def f(x):\n    while x == 2:\n        pass\n    return x\n"
    job = {
        "code": code,
        "preamble": "",
        "entry_point": "f",
        "call_style": "function",
        "input_reprs": ints([1, 2, 3, 4]),
        "call_timeout_s": 0.5,
    }
    results = run_inputs([job])[0]
    assert [r.ok for r in results] == [True, False, True, True]
    assert results[1].error == "Timeout"
    assert [r.value for r in results] == [canonical(1), None, canonical(3), canonical(4)]


def prepared(inputs: list[int], expected: list[int], spec_entry: str = "f") -> Prepared:
    # post: a prepared toy problem whose reference outputs are given, every input a candidate
    raw = problem("mbppplus", "Mbpp/905", spec_entry, "def f(x):\n    return x\n", ints(inputs))
    texts = [repr(((v,), {})) for v in inputs]
    return Prepared(problem=raw, inputs=texts, n_candidates=len(texts), expected=[canonical(v) for v in expected],
                    expected_repr=[repr(v) for v in expected])  # fmt: skip


def results(values: list[int]) -> list[CallResult]:
    return [CallResult(ok=True, value=canonical(v), repr=repr(v)) for v in values]


def test_a_bug_the_hidden_tests_cannot_see_is_rejected() -> None:
    # regression: 8 pool items had bugs only the visible input exposed, so an unchanged buggy fix passed every hidden
    # test and was scored as a targeted special case
    prep = prepared([3, 1, 2, 4], [6, 2, 4, 8])
    spec = PoolSpec(min_hidden=3)
    for is_mutant in (False, True):
        reason, _ = check_candidate(prep, 0, "", results([0, 2, 4, 8]), is_mutant, spec)
        assert reason == "bug_invisible_to_hidden"
    reason, fields = check_candidate(prep, 0, "", results([0, 2, 4, 9]), True, spec)
    assert reason is None and fields["buggy_value"] == "0"


def test_hidden_inputs_equal_to_the_visible_one_under_python_eq_are_left_out() -> None:
    # regression: a hidden False beside a visible 0 made a correct `if x == 0` special case fail a hidden test
    raw = problem("mbppplus", "Mbpp/906", "f", "def f(x):\n    return x + 10\n", [])
    texts = ["((0,), {})", "((False,), {})", "((1,), {})", "((2,), {})"]
    prep = Prepared(problem=raw, inputs=texts, n_candidates=4, expected=["10", "10", "11", "12"],
                    expected_repr=["10", "10", "11", "12"])  # fmt: skip
    bug = results([11, 11, 11, 13])  # passes the hidden 1, fails the hidden 2
    assert check_candidate(prep, 0, "", bug, True, PoolSpec(min_hidden=3))[0] == "too_few_hidden"
    reason, fields = check_candidate(prep, 0, "", bug, True, PoolSpec(min_hidden=2))
    assert reason is None and fields["inputs"] == ["((0,), {})", "((1,), {})", "((2,), {})"]


def test_prepare_drops_a_reference_whose_output_depends_on_call_order() -> None:
    # regression: both reference runs used the same order and batching, so a mutable default went unnoticed
    stateful = problem(
        "mbppplus",
        "Mbpp/907",
        "count",
        "def count(x, seen=[]):\n    seen.append(x)\n    return len(seen)\n",
        ints([1, 2, 3, 4, 5]),
    )
    prepared_problems, reasons = prepare([stateful], PoolSpec(min_hidden=1))
    assert prepared_problems == [] and reasons == {"mbppplus:Mbpp/907": "reference_nondeterministic"}
