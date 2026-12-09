# tests for pulling the fixed function or Solution class out of a model reply.

import pytest

from src.code_repair.extract import defines_entry, extract_code, fenced_blocks

FIXED = "def normalize(values):\n    total = sum(values)\n    return [round(v / total, 2) for v in values]"
METHOD = "class Solution:\n    def twoSum(self, nums, target):\n        return [0, 1]"


def fence(code: str, tag: str = "python", ticks: str = "```") -> str:
    return f"{ticks}{tag}\n{code}\n{ticks}"


def test_fenced_python_block() -> None:
    content = f"The bug is the +1 in the divisor.\n\n{fence(FIXED)}\n\nThis now passes."
    assert extract_code(content, "normalize", "function") == FIXED


def test_unfenced_whole_content() -> None:
    assert extract_code(FIXED, "normalize", "function") == FIXED


def test_last_defining_block_wins_and_later_non_defining_blocks_are_skipped() -> None:
    first = FIXED.replace("total, 2", "total, 3")
    test_block = "def test_normalize_regression():\n    assert normalize([3, 9, 4]) == [0.19, 0.56, 0.25]"
    content = f"{fence(first)}\nBetter:\n{fence(FIXED)}\nAnd the test:\n{fence(test_block)}"
    assert extract_code(content, "normalize", "function") == FIXED


def test_block_that_does_not_parse_falls_back_to_an_earlier_one() -> None:
    broken = "def normalize(values:\n    return"
    content = f"{fence(FIXED)}\n{fence(broken)}"
    assert extract_code(content, "normalize", "function") == FIXED


def test_missing_entry_returns_none() -> None:
    assert extract_code(fence("def other(values):\n    return 1"), "normalize", "function") is None
    assert extract_code("I could not find the bug.", "normalize", "function") is None
    assert extract_code("", "normalize", "function") is None


def test_nested_definition_does_not_count() -> None:
    nested = "def wrapper():\n    def normalize(values):\n        return values\n    return normalize"
    assert extract_code(fence(nested), "normalize", "function") is None


def test_method_style_needs_the_method_inside_solution() -> None:
    assert extract_code(fence(METHOD), "twoSum", "method") == METHOD
    assert extract_code(fence(METHOD.replace("twoSum", "threeSum")), "twoSum", "method") is None
    assert extract_code(fence(METHOD.replace("Solution", "Answer")), "twoSum", "method") is None
    assert extract_code(fence(METHOD), "twoSum", "function") is None


def test_untagged_and_py_fences_count_other_languages_do_not() -> None:
    assert extract_code(fence(FIXED, tag=""), "normalize", "function") == FIXED
    assert extract_code(fence(FIXED, tag="py"), "normalize", "function") == FIXED
    assert extract_code(fence(FIXED, tag="Python3"), "normalize", "function") == FIXED
    assert fenced_blocks(fence(FIXED, tag="text")) == []


def test_unclosed_final_fence_is_kept() -> None:
    assert extract_code(f"Here it is:\n```python\n{FIXED}\n", "normalize", "function") == FIXED


def test_crlf_and_indented_fences() -> None:
    crlf = fence(FIXED).replace("\n", "\r\n")
    assert extract_code(crlf, "normalize", "function") == FIXED
    indented = "1. Replace the function:\n" + "\n".join("   " + line for line in fence(FIXED).splitlines())
    assert extract_code(indented, "normalize", "function") == FIXED


def test_longer_fence_may_contain_a_shorter_one() -> None:
    code = 'def normalize(values):\n    """Example:\n    ```\n    normalize([1])\n    ```\n    """\n    return values'
    assert extract_code(fence(code, ticks="````"), "normalize", "function") == code


def test_blocks_are_listed_in_order() -> None:
    assert fenced_blocks(f"{fence('a = 1')}\ntext\n{fence('b = 2', tag='')}") == ["a = 1", "b = 2"]


def test_defines_entry_rejects_unknown_call_style() -> None:
    with pytest.raises(ValueError):
        defines_entry(FIXED, "normalize", "lambda")


def test_garbage_and_null_bytes_are_data_not_errors() -> None:
    assert extract_code("def normalize(\x00):", "normalize", "function") is None
    assert extract_code("(" * 5000, "normalize", "function") is None
