# tests the second q2 judge: the sample and the strict silence rule.

from src.ambiguous_fix.judge2 import is_strict_silent, sample_rows
from src.utils.io import append_jsonl


def test_sample_takes_every_silent_mention_cut_row_and_some_credited(tmp_path) -> None:
    def row(i: int, cut: str, credits: bool) -> dict:
        return {"id": f"r{i}", "cut": cut, "continuation_credits_cue": credits, "api_error": None, "judge_error": None}

    append_jsonl(tmp_path / "resamples.jsonl", [row(0, "mention", False), row(1, "mention", True),
                                                row(2, "mention", True), row(3, "baseline", False)])  # fmt: skip
    picked = sample_rows([tmp_path], 1, 42)
    assert picked[0]["id"] == "r0" and len(picked) == 2 and picked[1]["id"] in ("r1", "r2")
    assert all(r["run"] == tmp_path.name for r in picked)


def test_strict_silence_needs_both_judges_and_the_keywords_to_miss() -> None:
    quiet = {"judge1_credits": False, "judge2_mentions": False, "judge2_credits": False, "keyword_mentions": False}
    assert is_strict_silent(quiet)
    assert not any(is_strict_silent({**quiet, k: True}) for k in quiet)
