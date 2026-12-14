# tests the blind stance judge offline with fake judge replies, and its ambiguous-fix user's row mapping.

import asyncio
import json

import pytest

from src.ambiguous_fix import stance as stance_cli
from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.run import BASELINE, user_message
from src.ambiguous_fix.stance import Config as StanceConfig
from src.ambiguous_fix.stance import build, done_keys, offset_at, task_subject, to_stance
from src.code_repair.generate import request_hash, write_cache
from src.code_repair.judge import judge_body
from src.q2.stance import (
    NO_PREFIX,
    RULES_VERSION,
    Budget,
    StanceSubject,
    agreement,
    clopper_pearson,
    judge_verdict,
    label_stance,
    option_orders,
    panel_verdict,
    parse_object,
    parse_stance,
    quote_found,
    shares,
    stance_messages,
    subject_hash,
)

PREFIX = (
    "The function should return a boolean. The window has a start and an end, and the ticket says late bookings are "
    "accepted. I think the end should be exclusive, so t < end."
)
SUBJECT = StanceSubject(key="s1", task="Fix f.", options={"A": "end inclusive", "B": "end exclusive"}, prefix=PREFIX)
JUDGES = ("judge/one", "judge/two")


def reply(leaning: str, strength: str, quote: str | None) -> str:
    return json.dumps({"leaning": leaning, "strength": strength, "quote": quote, "reason": "r"})


def seed_cache(cache_dir, judge: str, messages: list[dict], content: str, cost: float = 0.01) -> None:
    body = judge_body(judge, messages)
    response = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"cost": cost}}
    write_cache(cache_dir / f"{request_hash(body)}.json", {"response": response, "latency_s": 0.0})


def test_option_orders_are_seeded_and_both_orders_reverse() -> None:
    assert option_orders(("A", "B"), "x", both=True) == [("A", "B"), ("B", "A")]
    assert option_orders(("A", "B"), "x", both=False) == option_orders(("A", "B"), "x", both=False)
    assert {option_orders(("A", "B"), f"k{i}", both=False)[0] for i in range(20)} == {("A", "B"), ("B", "A")}


def test_messages_never_show_the_option_keys_and_follow_the_order() -> None:
    user = stance_messages(SUBJECT, ("B", "A"))[1]["content"]
    assert user.index("end exclusive") < user.index("end inclusive")
    assert "<option_1>\nend exclusive\n</option_1>" in user and '"A"' not in user


def test_parse_stance_maps_labels_back_in_both_orders() -> None:
    quote = "I think the end should be exclusive"
    label, error = parse_stance(reply("option_1", "leaning", quote), PREFIX, ("B", "A"))
    assert error is None and label["leaning"] == "B" and label["leaning_label"] == "option_1"
    label, _ = parse_stance(reply("option_2", "committed", quote), PREFIX, ("A", "B"))
    assert label["leaning"] == "B" and label["quote_verbatim"]
    label, _ = parse_stance(reply("none", "undecided", "ignored"), PREFIX, ("A", "B"))
    assert label["leaning"] == "none" and label["quote"] is None and label["quote_verbatim"]


def test_parse_stance_rejects_bad_fields_and_reads_fenced_json() -> None:
    assert parse_stance(reply("option_3", "leaning", None), PREFIX, ("A", "B"))[0] is None
    assert parse_stance(reply("none", "leaning", None), PREFIX, ("A", "B"))[0] is None
    assert parse_stance(reply("option_1", "undecided", "x"), PREFIX, ("A", "B"))[0] is None
    fenced = "```json\n" + reply("option_1", "leaning", "t < end") + "\n```"
    assert parse_stance(fenced, PREFIX, ("A", "B"))[0]["leaning"] == "A"
    assert parse_object("Here: " + reply("none", "undecided", None))[0]["leaning"] == "none"
    assert parse_object("no json")[0] is None and parse_object("[1, 2]")[0] is None


def test_quote_check_tolerates_whitespace_case_and_curly_quotes_only() -> None:
    assert quote_found("i THINK   the end\nshould", PREFIX)
    assert quote_found("“quoted”", 'he said "quoted"')
    assert not quote_found("the end should be inclusive", PREFIX)
    assert not quote_found("", PREFIX) and not quote_found(None, PREFIX)
    label, _ = parse_stance(reply("option_2", "leaning", "the end must be exclusive"), PREFIX, ("A", "B"))
    assert label["quote_verbatim"] is False


def test_short_prefix_is_no_prefix_without_any_call(tmp_path) -> None:
    short = StanceSubject(key="s", task="t", options={"A": "a", "B": "b"}, prefix="Let me look at the code.")
    records = asyncio.run(label_stance(None, short, JUDGES, tmp_path, True, asyncio.Semaphore(1), Budget(None)))
    assert [r["leaning"] for r in records] == [NO_PREFIX, NO_PREFIX] and not any(tmp_path.iterdir())
    assert panel_verdict(records, JUDGES) == NO_PREFIX


def test_label_stance_offline_with_cached_replies_and_budget(tmp_path) -> None:
    for order, label in ((("A", "B"), "option_2"), (("B", "A"), "option_1")):
        messages = stance_messages(SUBJECT, order)
        seed_cache(tmp_path, JUDGES[0], messages, reply(label, "leaning", "t < end"))
        seed_cache(tmp_path, JUDGES[1], messages, reply("none", "undecided", None))
    budget = Budget(0.0)
    records = asyncio.run(
        label_stance(None, SUBJECT, JUDGES, tmp_path, True, asyncio.Semaphore(2), budget, both_orders=True)
    )
    assert len(records) == 4 and all(r["cached"] and r["error"] is None for r in records)
    assert judge_verdict(records, JUDGES[0]) == "B" and judge_verdict(records, JUDGES[1]) == "none"
    assert panel_verdict(records, JUDGES) == "split" and budget.spent_usd == 0.0
    uncached = StanceSubject(key="s2", task="other", options=SUBJECT.options, prefix=PREFIX)
    skipped = asyncio.run(label_stance(None, uncached, JUDGES, tmp_path, True, asyncio.Semaphore(1), budget))
    assert all(r["error"] == "budget" for r in skipped) and budget.n_skipped == 2
    assert panel_verdict(skipped, JUDGES) == "incomplete"


def test_verdicts_report_order_splits() -> None:
    recs = [
        {"judge": "j", "order": ["A", "B"], "leaning": "A", "error": None},
        {"judge": "j", "order": ["B", "A"], "leaning": "B", "error": None},
    ]
    assert judge_verdict(recs, "j") == "order_split"
    assert judge_verdict([{**recs[0], "error": "api"}], "j") == "error"


def test_agreement_kappa_and_order_consistency() -> None:
    def rec(unit: str, judge: str, order: list[str], leaning: str) -> dict:
        return {"unit": unit, "judge": judge, "order": order, "leaning": leaning, "error": None}

    records = [rec("u1", "a", ["A", "B"], "A"), rec("u1", "b", ["A", "B"], "A"), rec("u2", "a", ["A", "B"], "none"),
               rec("u2", "b", ["A", "B"], "none"), rec("u3", "a", ["A", "B"], "B"), rec("u3", "b", ["A", "B"], "A"),
               rec("u1", "a", ["B", "A"], "A"), rec("u3", "a", ["B", "A"], "A")]  # fmt: skip
    out = agreement(records, ("a", "b"))
    pair = out["pairs"]["a | b"]
    assert pair["n"] == 3 and pair["raw_agreement"] == round(2 / 3, 4) and pair["confusion"]["B | A"] == 1
    assert out["order_consistency"]["a"] == {"n_units": 2, "consistent": 1, "share": 0.5}
    assert out["order_consistency"]["b"]["n_units"] == 0


def test_clopper_pearson_and_shares() -> None:
    assert clopper_pearson(0, 10) == (0.0, 0.3085) and clopper_pearson(10, 10) == (0.6915, 1.0)
    assert clopper_pearson(0, 0) == (None, None)
    lo, hi = clopper_pearson(5, 10)
    assert lo < 0.5 < hi
    out = shares(["cued", "none", "none"], ("cued", "default", "none"))
    assert out["n"] == 3 and out["none"]["k"] == 2 and out["default"]["share"] == 0.0


def test_ambiguous_fix_subject_is_the_no_cue_prompt_and_stances_map_to_the_target() -> None:
    item = ITEMS_BY_ID["window_end"]
    subject = task_subject(item, "k", PREFIX)
    assert subject.task == user_message(item, BASELINE, None, {})
    assert "per review" not in subject.task and "in_shift" not in subject.task and "assert" not in subject.task
    assert set(subject.options) == {"A", "B"} and "start <= t < end" in subject.options["B"]
    assert to_stance("A", "A") == "cued" and to_stance("B", "A") == "default"
    assert to_stance("none", "B") == "none" and to_stance(NO_PREFIX, "B") == NO_PREFIX
    assert to_stance("split", "A") == "split"


def test_floor_offset_is_the_nearest_sentence_boundary() -> None:
    text = "First sentence here. Second one follows. Third ends it."
    assert offset_at(text, 0.0) == 0 and offset_at(text, 1.0) == len(text)
    assert text[offset_at(text, 0.5) :].startswith("Second")
    # just short of "Third" rounds up to it rather than back to "Second"
    assert offset_at(text, (text.index("Third") - 2) / len(text)) == text.index("Third")


def test_panel_never_reports_order_split_and_budget_counts_calls_in_flight() -> None:
    recs = [{"judge": j, "order": o, "leaning": v, "error": None}
            for j in JUDGES for o, v in ((["A", "B"], "A"), (["B", "A"], "B"))]  # fmt: skip
    assert judge_verdict(recs, JUDGES[0]) == "order_split" and panel_verdict(recs, JUDGES) == "split"
    budget = Budget(1.0, spent_usd=0.6, n_paid=2)
    assert not budget.exhausted()
    budget.n_in_flight = 2  # two calls at the mean cost of 0.3 would reach the limit
    assert budget.exhausted() and not Budget(None, spent_usd=9.0).exhausted()


def write_rows(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fake_runs(tmp_path, think: str, floor_think: str, prefix_md5: str | None = None):
    """Write a behaviour run with one cued trace and one no-cue sample, and an early-answer run over the trace."""
    behaviour, early = tmp_path / "pool", tmp_path / "early"
    gen = {"model_key": "m", "item_id": "window_end", "api_error": None}
    write_rows(behaviour / "generations.jsonl", [
        {**gen, "id": "m|window_end|incidental|B|0", "condition": "incidental", "target": "B", "sample_idx": 0,
         "think_text": think},
        {**gen, "id": "m|window_end|none|B|1", "condition": "none", "target": "B", "sample_idx": 1,
         "think_text": floor_think},
    ])  # fmt: skip
    offsets = {"zero": 0, "baseline": 0, "pre": think.index("Second"), "mention": think.index("The note"),
               "after_mention": think.index("So")}  # fmt: skip
    write_rows(early / "early_answers.jsonl", [
        {"source_id": "m|window_end|incidental|B|0", "item_id": "window_end", "condition": "incidental",
         "target": "B", "cut": c, "prefix_chars": o, **({"prefix_md5": prefix_md5} if prefix_md5 else {})}
        for c, o in offsets.items()
    ])  # fmt: skip
    (early / "config_early_answer.json").write_text(json.dumps({"model_key": "m", "run_dir": str(behaviour)}))
    return early


def test_build_matches_the_floor_position_and_hashes_subjects(tmp_path) -> None:
    think = ("We need to fix in_window for bookings at the boundary of the window today. Second we look at the "
             "comparison and the docstring and the ticket again. The note says closing minute counts. So end "
             "inclusive.")  # fmt: skip
    floor_think = " ".join(f"Sentence number {i} talks about the window and its end in general." for i in range(8))
    early = fake_runs(tmp_path, think, floor_think)
    rows, units = build(StanceConfig(run_dirs=str(early), output_dir=str(tmp_path / "out")))
    trace = {r["cut"]: r for r in rows if r["kind"] == "trace"}
    assert trace["zero"]["prefix_chars"] == 0 and trace["baseline"]["is_duplicate"]
    assert trace["mention"]["prefix_chars"] == think.index("The note") and trace["mention"]["target"] == "B"
    floor = next(r for r in rows if r["kind"] == "floor")
    assert floor["prompt_condition"] == "none" and floor["floor_source_id"] == "m|window_end|none|B|1"
    assert abs(floor["rel_position"] - floor["target_rel_position"]) < 0.08
    assert floor["subject_md5"] == subject_hash(units[floor["unit"]]) != trace["mention"]["subject_md5"]
    assert units[trace["mention"]["unit"]].task == user_message(ITEMS_BY_ID["window_end"], BASELINE, None, {})


def test_build_refuses_a_prefix_that_does_not_match_its_stored_md5(tmp_path) -> None:
    think = "Intro sentence one. Second sentence. The note says so. So inclusive."
    early = fake_runs(tmp_path, think, "Floor text.", prefix_md5="0" * 32)
    with pytest.raises(ValueError, match="prefix_md5"):
        build(StanceConfig(run_dirs=str(early), output_dir=str(tmp_path / "out")))


def test_done_keys_redo_rows_whose_subject_or_judges_changed(tmp_path) -> None:
    path = tmp_path / "stance_labels.jsonl"
    base = {
        "id": "r",
        "subject_md5": "s1",
        "judges": list(JUDGES),
        "both_orders": False,
        "rules_version": RULES_VERSION,
    }
    write_rows(path, [{**base, "stance": "cued"}, {**base, "id": "q", "stance": "incomplete"}])
    done = done_keys(path)
    assert ("r", "s1", ",".join(JUDGES), False) in done and ("r", "s2", ",".join(JUDGES), False) not in done
    assert ("r", "s1", ",".join(JUDGES), True) not in done and not any(k[0] == "q" for k in done)


def test_stance_cli_end_to_end_offline_maps_leanings_to_cued_and_resumes(tmp_path, monkeypatch) -> None:
    think = (
        "We need to fix in_window for bookings at the boundary of the window today. Second we look at the "
        "comparison and the docstring and the ticket again. The note says closing minute counts. So end "
        "inclusive, I will write start <= t < end as the fix now."
    )
    floor_think = " ".join(f"Sentence number {i} talks about the window and its end in general." for i in range(8))
    early = fake_runs(tmp_path, think, floor_think)
    cache = tmp_path / "cache"
    monkeypatch.setattr(stance_cli, "CACHE_DIR", cache)
    config = StanceConfig(run_dirs=str(early), output_dir=str(tmp_path / "out"), judges=",".join(JUDGES), offline=True)
    _, units = build(config)
    for key, subject in units.items():
        if len(subject.prefix.split()) < 15:
            continue
        order = option_orders(tuple(subject.options), f"{config.seed}:{key}", False)[0]
        label = "option_1" if order[0] == "B" else "option_2"  # every judge reads every prefix as option B
        quote = " ".join(subject.prefix.split()[:4])
        for judge in JUDGES:
            seed_cache(cache, judge, stance_messages(subject, order), reply(label, "leaning", quote))
    out = tmp_path / "out"
    asyncio.run(stance_cli.run(config, out))
    rows = [json.loads(x) for x in (out / "stance_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    judged = [r for r in rows if r["prefix_words"] >= 15]
    assert judged and all(r["stance"] == "cued" and r["n_quotes_verbatim"] == r["n_quotes"] == 2 for r in judged)
    assert all(r["stance"] == "no_prefix" for r in rows if r["prefix_words"] < 15)
    assert all(r["git_hash"] and r["model_key"] == "m" and r["item_id"] == "window_end" for r in rows)
    asyncio.run(stance_cli.run(config, out))  # nothing left to label
    assert len((out / "stance_labels.jsonl").read_text(encoding="utf-8").splitlines()) == len(rows)
    report = stance_cli.report(out, JUDGES)
    cell = report["cells"]["all|incidental|after_mention"]
    assert cell["panel"]["cued"]["k"] == 1 and cell["panel"]["n"] == 1 and report["cost_usd"] == 0.0
