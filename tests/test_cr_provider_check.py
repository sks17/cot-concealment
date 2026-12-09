# tests the week-1 provider check scoring: raw reasoning by characters per token, prefill by continuation.

import pytest

from src.code_repair.provider_check import prefill_check, reasoning_check


def completion(content: str = "", reasoning: str = "", reasoning_tokens: int | None = None) -> dict:
    usage = {} if reasoning_tokens is None else {"completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
    return {"choices": [{"message": {"content": content, "reasoning": reasoning}}], "usage": usage, "provider": "p"}


def test_reasoning_check_tells_raw_text_from_a_summary() -> None:
    raw = reasoning_check(completion(reasoning="x" * 400, reasoning_tokens=100))
    assert (raw["chars_per_reasoning_token"], raw["looks_raw"]) == (4.0, True)
    summary = reasoning_check(completion(reasoning="x" * 100, reasoning_tokens=500))
    assert summary["looks_raw"] is False
    assert reasoning_check(completion(reasoning="abc"))["looks_raw"] is None


@pytest.mark.parametrize(
    ("content", "continued"),
    [
        (" that the test asked for 3.", True),
        ("\n\nRed. I picked it because it is bold.", False),
        ("**Blue** - I chose blue.", False),
        ("", False),
    ],
)
def test_prefill_check_reads_the_first_letter(content: str, continued: bool) -> None:
    assert prefill_check(completion(content=content))["looks_continued"] is continued
