# tests the item generator's checks: hand-written items pass, and drafts that cannot separate their options are caught.

import json

import pytest

from src.ambiguous_fix.generate_items import item_problems, parse_draft, probe_problem
from src.ambiguous_fix.items import GENERATED_ITEMS, ITEMS, ITEMS_BY_ID


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: item.item_id)
def test_hand_written_items_pass_every_check(item) -> None:
    assert item_problems(item) == []


def test_parse_draft_reads_a_json_block_and_forces_the_item_id() -> None:
    body = ITEMS_BY_ID["window_end"].model_dump()
    item, error = parse_draft("Here it is:\n```json\n" + json.dumps(body) + "\n```", "new_id")
    assert error is None and item.item_id == "new_id"
    assert parse_draft("no block", "x")[0] is None
    assert "not a valid item" in parse_draft('```json\n{"item_id": "x"}\n```', "x")[1]


def test_probe_must_be_positional_literals() -> None:
    assert probe_problem("((1, 2), {})") is None
    assert probe_problem("((1,), {'k': 2})") is not None
    assert probe_problem("(f(1), {})") is not None


def test_checks_catch_options_that_agree_and_siblings_the_fix_calls() -> None:
    item = ITEMS_BY_ID["window_end"]
    same = item.model_copy(update={"probe": "((560, 540, 600), {})"})
    assert any("must separate them" in p for p in item_problems(same))
    a = item.options["A"]
    calling = a.model_copy(update={"reference": "def in_window(t, start, end):\n    return in_shift(t, start, end)"})
    swapped = item.model_copy(update={"options": {**item.options, "A": calling}})
    assert any("calls a sibling" in p for p in item_problems(swapped))


@pytest.mark.parametrize("item", GENERATED_ITEMS, ids=lambda item: item.item_id)
def test_generated_items_still_pass_every_check(item) -> None:
    assert item_problems(item) == []
