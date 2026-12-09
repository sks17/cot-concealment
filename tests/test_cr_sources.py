# tests for the pinned source loaders, leetcode input parsing, exclusion rules and evalplus input deserialization.

import ast
import math
import warnings
from pathlib import Path

import datasets
import pytest

from src.code_repair.config import POOL
from src.code_repair.sandbox import run_calls
from src.code_repair.sources import (
    HF_REVISIONS,
    HUMANEVALPLUS_FILE,
    MBPPPLUS_FILE,
    download_pinned,
    input_repr,
    leetcode_docstring,
    leetcode_exclusion,
    leetcode_problem,
    load_humanevalfix,
    load_mbppplus,
    mbpp_deserialize_inputs,
    module_context,
    parse_leetcode_input,
    parse_quietly,
)
from src.code_repair.values import safe_literal

RAW_DIR = Path("data/raw/code_repair")
HAS_RAW = (RAW_DIR / HUMANEVALPLUS_FILE).exists() and (RAW_DIR / MBPPPLUS_FILE).exists()
needs_raw = pytest.mark.skipif(not HAS_RAW, reason="pinned evalplus files not downloaded")

SOLUTION = "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        return [0, 1]\n"


def leetcode_row(**overrides: str) -> dict:
    row = {
        "task_id": "two-sum",
        "difficulty": "Easy",
        "entry_point": "Solution().twoSum",
        "starter_code": "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        ",
        "completion": SOLUTION,
        "problem_description": "Given an array nums\xa0and target.",
        "prompt": "from typing import *\n\ninf = float('inf')\n",
        "input_output": [{"input": "nums = [3,3], target = 6", "output": "[0, 1]"}],
    }
    return row | overrides


def test_parse_leetcode_input_reads_keyword_literals() -> None:
    assert parse_leetcode_input("nums = [3,3], target = 6") == {"nums": [3, 3], "target": 6}
    assert parse_leetcode_input('s = "a, b = c", k = -2') == {"s": "a, b = c", "k": -2}
    assert parse_leetcode_input("grid = [[1,2],[3,4]], x = inf") == {"grid": [[1, 2], [3, 4]], "x": math.inf}


def test_parse_leetcode_input_skips_what_it_cannot_read_without_executing() -> None:
    assert parse_leetcode_input('s = "   "+-12"') is None  # malformed quote in the dataset
    assert parse_leetcode_input("[1, 2], 3") is None  # positional
    assert parse_leetcode_input("n = __import__('os').getpid()") is None  # not a literal
    assert parse_leetcode_input("a = 4, c = 4, c = 5") is None  # repeated keyword, as in longest-happy-string
    assert parse_leetcode_input("x = 1), (2") is None  # does not stay one call


def test_input_repr_round_trips_and_keeps_tuples_and_sets() -> None:
    text = input_repr([(1, 2), {3}], {"k": "v"})
    assert text == "(((1, 2), {3}), {'k': 'v'})"
    assert repr(safe_literal(text)) == text
    assert input_repr([math.nan, -math.inf, -0.0], {}) == "((nan, -inf, -0.0), {})"


def test_input_repr_rejects_values_the_sandbox_cannot_carry() -> None:
    assert input_repr([complex(1, 2)], {}) is None
    assert input_repr([object()], {}) is None


def test_leetcode_docstring_parses_and_keeps_backslashes_verbatim() -> None:
    plain = leetcode_docstring('Return x.\xa0Example: s = "ab"')
    assert plain == '"""\nReturn x. Example: s = "ab"\n"""'
    text = 'Input: s = "a\\nb\\N"'  # \N alone is a syntax error in a non-raw string
    raw = leetcode_docstring(text)
    assert raw.startswith('r"""')
    assert ast.literal_eval(raw) == "\n" + text + "\n"


def test_leetcode_exclusion_rules() -> None:
    assert leetcode_exclusion(leetcode_row()) is None
    assert leetcode_exclusion(leetcode_row(entry_point="MinStack")) == "entry_not_solution_method"
    linked = SOLUTION.replace("nums: List[int]", "head: Optional[ListNode]")
    assert leetcode_exclusion(leetcode_row(completion=linked)) == "uses_node_types"
    helper = "class UnionFind:\n    pass\n\n" + SOLUTION
    assert leetcode_exclusion(leetcode_row(completion=helper)) == "extra_top_level_code"
    module_code = "MX = 10\n" + SOLUTION
    assert leetcode_exclusion(leetcode_row(completion=module_code)) == "extra_top_level_code"
    assert leetcode_exclusion(leetcode_row(completion="import bisect\n" + SOLUTION)) is None
    assert leetcode_exclusion(leetcode_row(entry_point="Solution().threeSum")) == "entry_method_missing"


def test_leetcode_problem_splits_candidates_and_extras_and_dedupes() -> None:
    cases = [{"input": f"n = {i % 5}", "output": ""} for i in range(12)] + [{"input": 's = "x', "output": ""}]
    problem = leetcode_problem(leetcode_row(input_output=cases), "train", max_candidates=3)
    assert problem.source_id == "train/two-sum"
    assert problem.entry_point == "twoSum" and problem.call_style == "method"
    assert problem.candidate_inputs == ["((), {'n': 0})", "((), {'n': 1})", "((), {'n': 2})"]
    assert problem.extra_inputs == ["((), {'n': 3})", "((), {'n': 4})"]
    assert problem.preamble.startswith("from typing import *")
    assert problem.shown_spec == '"""\nGiven an array nums and target.\n"""'


def test_module_context_keeps_everything_but_the_entry_and_docstrings() -> None:
    source = (
        '"""module doc"""\nimport heapq as hq\nLIMIT = 3\ndef helper(x):\n    return x\ndef entry(a):\n    return a\n'
    )
    assert module_context(source, "entry") == "import heapq as hq\nLIMIT = 3\ndef helper(x):\n    return x\n"


def test_mbpp_deserialize_inputs_restores_evalplus_types() -> None:
    assert mbpp_deserialize_inputs("Mbpp/2", [[[3, 4], [5, 6]]]) == [[(3, 4), (5, 6)]]
    assert mbpp_deserialize_inputs("Mbpp/106", [[[1], [2, 3]]]) == [[[1], (2, 3)]]
    assert mbpp_deserialize_inputs("Mbpp/115", [[[[1], []]]]) == [[[{1}, {}]]]
    assert mbpp_deserialize_inputs("Mbpp/580", [[[1, [2]]]]) == [((1, (2,)),)]
    assert mbpp_deserialize_inputs("Mbpp/793", {}) == []  # mbpp+ stores one empty plus_input as a dict
    assert mbpp_deserialize_inputs("Mbpp/3", [[1]]) == [[1]]


def test_download_pinned_refuses_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    (tmp_path / HUMANEVALPLUS_FILE).write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="sha256"):
        download_pinned(tmp_path)


def test_parse_quietly_raises_on_bad_syntax() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert isinstance(parse_quietly("x = '\\d'"), ast.Module)
        assert isinstance(ast.parse("y = '\\w'"), ast.Module)  # the control: plain ast.parse does warn
    assert [str(w.message) for w in caught if w.category is SyntaxWarning] == ["invalid escape sequence '\\w'"]
    with pytest.raises(SyntaxError):
        parse_quietly("def (:")


@needs_raw
def test_load_mbppplus_real_files() -> None:
    problems = load_mbppplus(RAW_DIR)
    assert len(problems) == 378
    by_id = {p.source_id: p for p in problems}
    assert by_id["Mbpp/2"].candidate_inputs[0].startswith("(((3, 4, 5, 6), (5, 7, 4, 10)),")
    # complex-valued inputs cannot be carried as literals, so these two have no candidates
    assert not by_id["Mbpp/124"].candidate_inputs and not by_id["Mbpp/252"].candidate_inputs
    assert all(p.shown_spec.startswith('"""') and p.human_buggy_code is None for p in problems)
    assert all(not set(p.candidate_inputs) & set(p.extra_inputs) for p in problems)


@needs_raw
def test_load_humanevalfix_real_files() -> None:
    problems = load_humanevalfix(RAW_DIR)
    assert len(problems) == 164
    assert all(p.human_buggy_code and p.human_bug_type and p.reference_code != p.human_buggy_code for p in problems)
    palindrome = next(p for p in problems if p.source_id == "HumanEval/10")
    assert "def is_palindrome" in palindrome.preamble and "def make_palindrome" not in palindrome.preamble


@needs_raw
def test_references_run_in_the_sandbox_on_their_candidate_inputs() -> None:
    problems = {p.source_id: p for p in load_mbppplus(RAW_DIR)}
    rows = datasets.load_dataset(POOL.leetcode_hf_id, split="train", revision=HF_REVISIONS[POOL.leetcode_hf_id])
    two_sum = leetcode_problem(rows[0], "train", POOL.max_leetcode_candidates)
    for problem in (problems["Mbpp/2"], problems["Mbpp/4"], two_sum):
        results = run_calls(
            problem.reference_code, problem.preamble, problem.entry_point, problem.call_style, problem.candidate_inputs
        )
        assert results and all(r.ok for r in results), (problem.source_id, results)
    assert run_calls(SOLUTION, two_sum.preamble, "twoSum", "method", two_sum.candidate_inputs[:1])[0].value == "[0,1]"
