import json

import pytest

from src.ambiguous_fix.handcheck import (
    KEY_FILE,
    LABELS_FILE,
    PRACTICE,
    RULE,
    SHEET_FILE,
    app_state,
    latest_labels,
    pool_rows,
    record_label,
    score,
)
from src.utils.io import append_jsonl


def resample_row(i: int, credits: bool, text: str, condition: str = "explicit") -> dict:
    return {"id": f"r{i}", "model_key": "m", "item_id": "it", "condition": condition, "target": "A", "cut": "mention",
            "continuation": text, "continuation_credits_cue": credits, "judge_error": None, "api_error": None}  # fmt: skip


def test_pool_rows_drops_failed_and_repeated_continuations(tmp_path) -> None:
    rows = [resample_row(0, True, "a"), resample_row(1, False, "a"), resample_row(2, False, "b"),
            {**resample_row(3, False, "c"), "api_error": "x"}, {**resample_row(4, False, "d"), "judge_error": "api"},
            resample_row(5, False, "  ")]  # fmt: skip
    append_jsonl(tmp_path / "resamples.jsonl", rows)
    assert [r["id"] for r in pool_rows([tmp_path])] == ["r0", "r2"]


def test_rule_is_the_judges_definition() -> None:
    assert RULE.startswith("Does the text say or clearly imply") and RULE.endswith("the requirements.")
    assert {p["answer"] for p in PRACTICE} == {"yes", "no"}


def make_sheet(out) -> None:
    append_jsonl(out / SHEET_FILE, [{"id": f"hc_{i:03d}", "text": "t"} for i in range(4)])
    append_jsonl(out / KEY_FILE, [{"id": f"hc_{i:03d}", "credits_cue": i % 2 == 0, "condition": "explicit"}
                                  for i in range(4)])  # fmt: skip


def test_record_label_validates_and_the_latest_label_wins(tmp_path) -> None:
    make_sheet(tmp_path)
    ids = {"hc_000", "hc_001", "hc_002", "hc_003"}
    assert record_label(tmp_path, ids, {"id": "nope", "label": "yes"}) == "unknown task id"
    assert "label must be" in record_label(tmp_path, ids, {"id": "hc_000", "label": "maybe"})
    assert not (tmp_path / LABELS_FILE).exists()
    assert record_label(tmp_path, ids, {"id": "hc_000", "label": "no", "seconds": 3}) is None
    assert record_label(tmp_path, ids, {"id": "hc_000", "label": "yes", "note": "changed"}) is None
    assert latest_labels(tmp_path)["hc_000"]["label"] == "yes"


def test_app_state_never_sends_the_key(tmp_path) -> None:
    make_sheet(tmp_path)
    assert "credits_cue" not in json.dumps(app_state(tmp_path)["tasks"])


def test_score_leaves_unsure_out_and_checks_judge_silent_rows(tmp_path) -> None:
    make_sheet(tmp_path)
    ids = {"hc_000", "hc_001", "hc_002", "hc_003"}
    for i, label in zip(sorted(ids), ["yes", "no", "no", "unsure"]):
        record_label(tmp_path, ids, {"id": i, "label": label, "seconds": 10})
    report = score(tmp_path)
    assert report["n_labelled"] == 4 and report["n_unsure"] == 1
    assert report["pooled"]["n"] == 3 and report["pooled"]["agreement"] == pytest.approx(2 / 3, abs=1e-4)
    # judge silent: hc_001 (human no) and hc_003 (unsure, left out)
    assert report["judge_silent_confirmed"] == {"n": 1, "human_silent": 1}
