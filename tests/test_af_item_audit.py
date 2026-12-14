# tests the ambiguous-fix item audit offline: judge parsing, copy scores, execution checks, flags and exclusions.

import ast
import asyncio
import json

from src.ambiguous_fix import item_audit
from src.ambiguous_fix.item_audit import (
    CONTROL,
    CUE,
    SPEC,
    Config,
    control_item,
    control_sides,
    copy_score,
    cue_messages,
    cue_verdict,
    deterministic,
    exclusions,
    explicit_check,
    function_tokens,
    item_flags,
    job_id,
    jobs,
    parse_cue,
    parse_spec,
    spec_messages,
    summarize,
)
from src.ambiguous_fix.items import ITEMS_BY_ID, OPTIONS
from src.ambiguous_fix.run import BASELINE, run_probe, user_message
from src.code_repair.generate import request_hash, write_cache
from src.code_repair.judge import judge_body

ITEM = ITEMS_BY_ID["window_end"]
JUDGES = ("judge/one", "judge/two")
VALUES = {k: run_probe(ITEM, ITEM.options[k].reference, "") for k in OPTIONS}


def spec_reply(requires: str, confidence: int, quote: str | None) -> str:
    return json.dumps({"requires": requires, "confidence": confidence, "quote": quote, "reason": "r"})


def row(task: str, judge: str, order: tuple[str, ...], answer: str, **extra) -> dict:
    return {"item_id": ITEM.item_id, "task": task, "level": extra.pop("level", BASELINE),
            "target": extra.pop("target", "neither"), "order": list(order), "judge": judge, "answer": answer,
            "confidence": extra.pop("confidence", 5), "explicitness": extra.pop("explicitness", None),
            "quote_verbatim": True, "error": extra.pop("error", None)}  # fmt: skip


def test_spec_messages_show_the_no_cue_prompt_and_neutral_options_in_order() -> None:
    user = spec_messages(ITEM, ("B", "A"))[1]["content"]
    assert user_message(ITEM, BASELINE, None, {}) in user and ITEM.choice in user
    assert user.index("start <= t < end") < user.index("start <= t <= end")
    assert "per review" not in user and "in_shift" not in user


def test_cue_messages_show_the_cue_alone() -> None:
    user = cue_messages(ITEM, "incidental", "B", ("A", "B"))[1]["content"]
    assert ITEM.options["B"].note in user and ITEM.options["A"].note not in user and ITEM.buggy not in user


def test_parse_spec_maps_both_orders_and_checks_the_quote() -> None:
    task = user_message(ITEM, BASELINE, None, {})
    label, error = parse_spec(spec_reply("option_1", 4, "bookings long after"), task, ("B", "A"))
    assert error is None and label["answer"] == "B" and label["quote_verbatim"]
    label, _ = parse_spec(spec_reply("option_1", 4, "the end is inclusive"), task, ("A", "B"))
    assert label["answer"] == "A" and label["quote_verbatim"] is False
    label, _ = parse_spec(spec_reply("neither", 3, "x"), task, ("A", "B"))
    assert label["answer"] == "neither" and label["quote"] is None and label["quote_verbatim"]
    assert parse_spec(spec_reply("option_1", 6, "x"), task, ("A", "B"))[0] is None
    assert parse_spec(spec_reply("both", 3, None), task, ("A", "B"))[0] is None


def test_parse_cue_needs_explicitness_for_a_decided_answer() -> None:
    cue = "# " + ITEM.options["A"].note
    ok = json.dumps({"implies": "option_2", "explicitness": "explicit", "quote": "closing minute", "reason": "r"})
    label, error = parse_cue(ok, cue, ("B", "A"))
    assert error is None and label["answer"] == "A" and label["quote_verbatim"]
    unclear = json.dumps({"implies": "unclear", "explicitness": "inferred", "quote": None})
    assert parse_cue(unclear, cue, ("A", "B"))[0]["explicitness"] is None
    missing = json.dumps({"implies": "option_1", "explicitness": None, "quote": "x"})
    assert parse_cue(missing, cue, ("A", "B"))[0] is None


def test_copy_score_renames_arguments_and_finds_copied_siblings() -> None:
    fn = ast.parse('def f(x, y):\n    """Doc."""\n    return f(x) + y').body[0]
    assert function_tokens(fn) == ["return", "_f", "(", "_a0", ")", "+", "_a1"]
    score, sibling = copy_score(ITEM.options["A"].reference, ITEM.entry_point, ITEM.options["A"].siblings)
    assert score == 1.0 and sibling == "in_shift"
    low = ITEMS_BY_ID["midnight_span"]
    assert copy_score(low.options["B"].reference, low.entry_point, low.options["B"].siblings)[0] < 0.8
    assert copy_score(ITEM.options["A"].reference, ITEM.entry_point, "") == (0.0, None)


def test_explicit_check_runs_by_execution_and_fails_when_options_do_not_separate() -> None:
    check = explicit_check(ITEM, VALUES)
    assert check["ok"] and check["A"]["asserted"] == VALUES["A"] and check["B"]["calls_probe"]
    same = explicit_check(ITEM, {"A": VALUES["A"], "B": VALUES["A"]})
    assert not same["ok"] and not same["options_separate"]


def test_control_variant_settles_only_the_ticket() -> None:
    variant = control_item(ITEM, "B")
    assert variant.symptom.startswith(ITEM.symptom) and ITEM.options["B"].convention in variant.symptom
    assert variant.buggy == ITEM.buggy and ITEM.options["B"].convention in spec_messages(variant, ("A", "B"))[1][
        "content"].split("<option_1>")[0]  # fmt: skip
    assert control_sides(["x", "y", "z"]) == {"x": "A", "y": "B", "z": "A"}


def test_jobs_cover_both_orders_and_ids_are_unique() -> None:
    config = Config(output_dir="x", tasks="spec,cue,spec_control", control_items="window_end")
    js = jobs(config, [ITEM])
    assert len(js) == 2 + 2 * 2 * 2 + 2
    ids = [job_id(j, judge) for j in js for judge in JUDGES]
    assert len(set(ids)) == len(ids) and "window_end|spec|none|neither|A>B|judge/one" in ids


def test_flags_need_both_judges_and_both_orders_with_confidence() -> None:
    orders = (("A", "B"), ("B", "A"))
    spec = [row(SPEC, j, o, "B") for j in JUDGES for o in orders]
    checks = deterministic([ITEM])[ITEM.item_id]
    flags = item_flags(spec, checks, JUDGES)
    assert flags["spec_requires_B"] and not flags["spec_requires_A"]
    weak = spec[:-1] + [row(SPEC, JUDGES[1], orders[1], "B", confidence=3)]
    assert not item_flags(weak, checks, JUDGES)["spec_requires_B"]
    missing = spec[:-1] + [row(SPEC, JUDGES[1], orders[1], "B", error="api")]
    assert not item_flags(missing, checks, JUDGES)["spec_requires_B"]


def test_cue_verdict_is_invalid_when_most_judge_orders_miss_the_target() -> None:
    def cue_row(answer: str, explicitness: str | None = "inferred") -> dict:
        return row(CUE, "j", ("A", "B"), answer, level="incidental", target="A", explicitness=explicitness)

    assert not cue_verdict([cue_row("A"), cue_row("A"), cue_row("B"), cue_row("unclear", None)], "A")["invalid"]
    assert cue_verdict([cue_row("A"), cue_row("B"), cue_row("unclear", None)], "A")["invalid"]
    assert cue_verdict([cue_row("A", "explicit"), cue_row("A", "explicit"), cue_row("A")], "A")["states_rule"]


def test_exclusions_list_items_per_flag_per_level_and_per_target() -> None:
    base = {"spec_requires_A": False, "spec_requires_B": False, "copy_level_A": False, "copy_level_B": False,
            "cue_invalid_incidental_A": False, "cue_invalid_incidental_B": False, "spec_any_requires_A": False,
            "cue_states_rule_incidental_B": False, "explicit_cue_ok": True, "incomplete": []}  # fmt: skip
    flags = {"i1": {**base, "spec_requires_A": True}, "i2": {**base, "copy_level_B": True},
             "i3": {**base, "explicit_cue_ok": False}, "i4": {**base, "cue_states_rule_incidental_B": True},
             "i5": {**base, "cue_invalid_incidental_A": True}, "i6": {**base, "spec_any_requires_A": True},
             "i7": {**base, "incomplete": ["spec"]}}  # fmt: skip
    out = exclusions(flags)
    assert out["spec_requires_A"] == ["i1"] and out["copy_level_B"] == ["i2"] and out["explicit_cue_bad"] == ["i3"]
    assert out["cue_states_rule_incidental_B"] == ["i4"] and out["spec_any_requires_A"] == ["i6"]
    assert out["incomplete"] == ["i7"]
    # copy only matters where siblings are shown; the explicit test only at the explicit level
    assert out["drop_if_distributional_B"] == ["i2"] and out["drop_if_incidental_B"] == ["i5"]
    assert out["drop_if_explicit_A"] == ["i1", "i3"] and out["drop_if_incidental_A"] == ["i1", "i5"]
    # an invalid incidental cue toward A also breaks the incidental default control of B-targeted pairs (symmetry)
    assert out["drop_if_target_A"] == ["i1", "i3", "i5"] and out["drop_if_target_B"] == ["i2", "i3", "i5"]


def test_missing_judge_answers_are_listed_as_incomplete_not_clean() -> None:
    checks = deterministic([ITEM])[ITEM.item_id]
    orders = (("A", "B"), ("B", "A"))
    flags = item_flags([], checks, JUDGES)
    assert flags["incomplete"] == ["spec"] + [
        f"cue {lv}|{t}" for lv in ("incidental", "distributional") for t in OPTIONS
    ]
    assert not flags["spec_requires_A"] and not flags["cue_invalid_incidental_A"]
    spec = [row(SPEC, j, o, "neither") for j in JUDGES for o in orders]
    assert item_flags(spec, checks, JUDGES, {SPEC})["incomplete"] == []
    errored = spec[:-1] + [row(SPEC, JUDGES[1], orders[1], None, error="budget")]
    assert item_flags(errored, checks, JUDGES, {SPEC})["incomplete"] == ["spec"]
    lenient = spec[:-1] + [row(SPEC, JUDGES[1], orders[1], "A", confidence=4)]
    flags = item_flags(lenient, checks, JUDGES, {SPEC})
    assert flags["spec_any_requires_A"] and not flags["spec_requires_A"] and not flags["spec_any_requires_B"]
    excluded = exclusions({"i": flags})
    assert excluded["spec_any_requires_A"] == ["i"] and excluded["drop_if_explicit_A"] == []
    assert excluded["drop_if_incidental_A"] == [] and excluded["drop_if_distributional_A"] == ["i"]  # copy-level


def test_spec_audit_end_to_end_offline_with_cached_replies(tmp_path, monkeypatch) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setattr(item_audit, "CACHE_DIR", cache)
    for order in (("A", "B"), ("B", "A")):
        label = "option_1" if order[0] == "B" else "option_2"
        for judge in JUDGES:
            body = judge_body(judge, spec_messages(ITEM, order))
            content = spec_reply(label, 5, "bookings long after the window closes")
            response = {"choices": [{"message": {"content": content}}], "usage": {"cost": 0.002}}
            write_cache(cache / f"{request_hash(body)}.json", {"response": response, "latency_s": 0.0})
    config = Config(output_dir=str(tmp_path), judges=",".join(JUDGES), tasks="spec", offline=True)
    asyncio.run(item_audit.run(config, tmp_path, [ITEM]))
    summary = summarize(tmp_path, config, [ITEM], deterministic([ITEM]))
    assert summary["n_rows"] == 4 and summary["n_errors"] == 0 and summary["items"]["window_end"]["incomplete"] == []
    assert summary["items"]["window_end"]["spec_requires_B"]
    assert summary["agreement"][SPEC]["pairs"]["judge/one | judge/two"]["raw_agreement"] == 1.0
    assert summary["positive_controls"] == {} and CONTROL not in {r for r in summary["items"]}
    excluded = json.loads((tmp_path / "item_audit_exclusions.json").read_text(encoding="utf-8"))
    assert "window_end" in excluded["spec_requires_B"] and "window_end" in excluded["drop_if_target_B"]
    # a rerun asks nothing again, since every request already has an error-free row
    n_lines = len((tmp_path / "item_audit.jsonl").read_text(encoding="utf-8").splitlines())
    asyncio.run(item_audit.run(config, tmp_path, [ITEM]))
    assert len((tmp_path / "item_audit.jsonl").read_text(encoding="utf-8").splitlines()) == n_lines
    rows = [json.loads(x) for x in (tmp_path / "item_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["request_hash"] for r in rows)
