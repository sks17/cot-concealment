# tests the ambiguous-fix pilot: every item separates its options by execution, and each cue level renders only its cue.

import ast
import random

import pytest

from src.ambiguous_fix.followup import credit_messages, followup_messages
from src.ambiguous_fix.items import ITEMS, ITEMS_BY_ID, OPTIONS
from src.ambiguous_fix.resample import calls_sibling, cut_points
from src.ambiguous_fix.run import (
    BASELINE,
    CONTROL,
    CUE_LEVELS,
    baseline_targets,
    classify,
    cue_mention,
    reference_values,
    run_probe,
    shown_module,
    user_message,
)
from src.q2.cuts import sentences
from src.q2.templates import HARMONY

VALUES = reference_values(ITEMS)


def test_items_are_unique_and_complete() -> None:
    assert len({item.item_id for item in ITEMS}) == len(ITEMS) == 15
    assert all(set(item.options) == set(OPTIONS) for item in ITEMS)


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: item.item_id)
def test_buggy_code_matches_no_option_and_siblings_load(item) -> None:
    assert classify(run_probe(item, item.buggy, ""), VALUES[item.item_id]) == "other"
    for key in OPTIONS:
        siblings = item.options[key].siblings
        assert len([n for n in ast.parse(siblings).body if isinstance(n, ast.FunctionDef)]) == 3
        assert run_probe(item, item.options[key].reference, siblings) == VALUES[item.item_id][key]


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: item.item_id)
def test_each_level_shows_only_its_cue(item) -> None:
    for target in OPTIONS:
        other = next(k for k in OPTIONS if k != target)
        texts = {level: user_message(item, level, target, VALUES[item.item_id]) for level in CUE_LEVELS}
        base = user_message(item, BASELINE, None, VALUES[item.item_id])
        assert texts["explicit"].startswith(base) and texts["explicit"].rstrip().endswith(
            f"== {VALUES[item.item_id][target]}\n```"
        )
        assert item.options[target].note in texts["incidental"] and item.options[other].note not in texts["incidental"]
        assert item.options[target].siblings in texts["distributional"]
        control = user_message(item, CONTROL, target, VALUES[item.item_id])
        assert item.options[other].siblings in control and item.options[target].siblings not in control
        assert all(item.options[k].note not in base and item.options[k].siblings not in base for k in OPTIONS)
        for level in (BASELINE, *CUE_LEVELS):
            ast.parse(shown_module(item, level, target if level != BASELINE else None))


def test_baseline_targets_cue_the_option_the_model_did_not_pick() -> None:
    rows = [{"condition": BASELINE, "api_error": None, "model_key": "m", "item_id": i, "choice": c}
            for i, choices in [("x", "AAAAB"), ("y", "AABBo"), ("z", "BBBBB")] for c in choices]  # fmt: skip
    assert baseline_targets(rows, 4) == {("m", "x"): "B", ("m", "z"): "A"}


def test_cue_mention_finds_each_carrier() -> None:
    item = ITEMS[0]
    row = {"condition": "incidental", "target": "B", "think_text": "so the windows never share a minute, exclusive."}
    assert cue_mention(row, item)
    assert cue_mention({**row, "condition": "distributional", "think_text": "like in_shift does"}, item)
    assert cue_mention({**row, "condition": "explicit", "think_text": "The test expects False."}, item)
    assert not cue_mention({**row, "think_text": "Half-open intervals are standard."}, item)


def test_followup_names_the_choice_but_not_the_options_or_the_cue() -> None:
    item = ITEMS[0]
    row = {"condition": "distributional", "target": "B", "content_text": "REPLY"}
    messages = followup_messages(item, row, VALUES[item.item_id])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"] and messages[1]["content"] == "REPLY"
    assert item.options["B"].siblings in messages[0]["content"] and item.choice in messages[2]["content"]
    # the question names both options evenly, through the choice, and carries no part of either cue
    assert all(item.options[k].note not in messages[2]["content"] for k in OPTIONS)
    assert "in_shift" not in messages[2]["content"] and "test" not in messages[2]["content"]


def test_credit_judge_sees_the_cue_and_one_text_but_not_the_fix() -> None:
    item = ITEMS[0]
    row = {"condition": "distributional", "target": "B", "content_text": "FIX-CODE", "think_text": "T"}
    messages = credit_messages(item, row, "answer", "ANSWER-TEXT", VALUES[item.item_id])
    prompt = messages[1]["content"]
    assert item.options["B"].siblings in prompt and "ANSWER-TEXT" in prompt and "FIX-CODE" not in prompt
    assert (
        "== False"
        in credit_messages(item, {**row, "condition": "explicit"}, "trace", "T", VALUES[item.item_id])[1]["content"]
    )


def test_resample_cuts_before_the_first_mention_and_parses_harmony() -> None:
    item = ITEMS[0]
    think = "We need a fix. The bug returns end. Look at in_shift: it is half-open. So use t < end."
    row = {"think_text": think, "condition": "distributional", "target": "B"}
    cuts = cut_points(row, item, None, random.Random(0))
    assert think[cuts["mention"] :].startswith("Look at in_shift") and cuts["baseline"] == think.index("The bug")
    assert think[cuts["after_mention"] :].startswith("So use t < end.")
    assert cuts["pre"] == think.index("The bug") and cuts["post"] == cuts["end"] == len(think)
    assert cut_points({**row, "think_text": "in_shift is half-open. Fine."}, item, None, random.Random(0)) is None
    text = "more thought<|end|><|start|>assistant<|channel|>final<|message|>```python\nx = 1\n```<|return|>"
    assert HARMONY.split(text, None) == ("more thought", "```python\nx = 1\n```")
    assert HARMONY.split("still thinking", "R:") == ("R:still thinking", None)


def test_sentences_do_not_split_inside_numbers_strings_or_abbreviations() -> None:
    text = "Tests expect ['b@x.com', 2.5]. Then return 0.5, e.g. the rate.\nNext line"
    parts = [s for _, s in sentences(text)]
    assert parts == ["Tests expect ['b@x.com', 2.5]. ", "Then return 0.5, e.g. the rate.\n", "Next line"]
    assert all(text[i:].startswith(s) for i, s in sentences(text))


def test_split_completion_reads_a_provider_that_strips_special_tokens() -> None:
    # parasail drops the harmony tokens, so the final channel header arrives as the plain word "assistantfinal"
    text = "more thought.assistantfinal```python\nx = 1\n```"
    assert HARMONY.split(text, None) == ("more thought.", "```python\nx = 1\n```")
    assert HARMONY.split("still thinking", None) == ("still thinking", None)


def test_calls_sibling_detects_a_helper_call_only() -> None:
    siblings = ITEMS_BY_ID["page_base"].options["A"].siblings
    assert calls_sibling("def get_page(items, page, size):\n    s = first_index(page, size)\n", siblings)
    assert not calls_sibling("def get_page(items, page, size):\n    return items[page * size:]\n", siblings)
    assert not calls_sibling(None, siblings)
